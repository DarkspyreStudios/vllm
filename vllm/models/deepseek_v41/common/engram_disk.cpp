// engram_disk: disk-backed Engram table reads for vLLM on unified-memory boxes (DGX Spark / GB10), where the
// ~100 GB of pinned host Engram rows per rank that upstream keeps cannot fit next to the model.
//
// The table stays in the checkpoint's safetensors shards. Each lookup step:
//   1. the caller copies this step's local row ids (int64, relative to the rank's first row) into a pinned buffer,
//   2. `enqueue_read` launches a host function on the CUDA stream (cudaLaunchHostFunc, so it is captured into CUDA
//      graphs as a host node) that fills pinned staging rows (FP8 weight rows + ue8m0 scale rows) from a hot-row
//      cache or from disk with a persistent thread pool of preads,
//   3. the caller runs a device kernel over the staging rows (vLLM reuses its own Engram lookup kernel).
// Host functions must not call CUDA APIs; this one only reads pinned memory and files.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <tuple>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Pool {
  std::vector<std::thread> threads;
  std::mutex mu;
  std::condition_variable cv, done_cv;
  std::function<void(int64_t)> task;
  std::atomic<int64_t> next{0};
  int64_t total = 0, finished = 0;
  uint64_t generation = 0;
  bool stop = false;

  explicit Pool(int n) {
    for (int i = 0; i < n; i++) threads.emplace_back([this] { loop(); });
  }
  ~Pool() {
    { std::lock_guard<std::mutex> g(mu); stop = true; }
    cv.notify_all();
    for (auto& t : threads) t.join();
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> l(mu);
      cv.wait(l, [&] { return stop || generation != seen; });
      if (stop) return;
      seen = generation;
      l.unlock();
      int64_t did = 0;
      for (int64_t i; (i = next.fetch_add(1)) < total;) { task(i); did++; }
      l.lock();
      finished += did;
      if (finished >= total) done_cv.notify_all();
    }
  }
  void run(int64_t n, std::function<void(int64_t)> f) {
    if (n <= 0) return;
    std::unique_lock<std::mutex> l(mu);
    task = std::move(f); total = n; finished = 0; next = 0; generation++;
    cv.notify_all();
    done_cv.wait(l, [&] { return finished >= total; });
  }
};

}  // namespace

class EngramDiskTable {
 public:
  // weight/scale rows live at file offsets off_w + row * row_bytes and off_s + row * scale_bytes, where row is the
  // table-global row; rows [row_start, row_start + num_rows) belong to this rank.
  EngramDiskTable(const std::string& weight_file, int64_t off_w, const std::string& scale_file, int64_t off_s,
                  int64_t row_start, int64_t num_rows, int64_t row_bytes, int64_t scale_bytes, int64_t cache_rows,
                  int threads)
      : off_w_(off_w), off_s_(off_s), row_start_(row_start), num_rows_(num_rows), row_bytes_(row_bytes),
        scale_bytes_(scale_bytes), pool_(threads) {
    fd_w_ = ::open(weight_file.c_str(), O_RDONLY | O_CLOEXEC);
    fd_s_ = scale_file == weight_file ? fd_w_ : ::open(scale_file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_w_ < 0 || fd_s_ < 0) throw std::runtime_error("engram_disk: cannot open " + weight_file + " / " + scale_file);
    posix_fadvise(fd_w_, 0, 0, POSIX_FADV_RANDOM);
    if (fd_s_ != fd_w_) posix_fadvise(fd_s_, 0, 0, POSIX_FADV_RANDOM);
    // direct-mapped hot cache: slot = row % cache_rows; tag -1 = empty
    cache_rows_ = cache_rows > 0 ? cache_rows : 0;
    if (cache_rows_) {
      tags_.assign(cache_rows_, -1);
      cache_w_.resize(cache_rows_ * row_bytes_);
      cache_s_.resize(cache_rows_ * scale_bytes_);
    }
  }
  ~EngramDiskTable() {
    if (fd_s_ >= 0 && fd_s_ != fd_w_) ::close(fd_s_);
    if (fd_w_ >= 0) ::close(fd_w_);
  }

  // ids: pinned int64 [n] local rows (-1 = skip, row left zero); staging_w: pinned uint8 [n, row_bytes];
  // staging_s: pinned uint8 [n, scale_bytes]. Synchronous; also used by the host function.
  void read_rows(int64_t ids_ptr, int64_t w_ptr, int64_t s_ptr, int64_t n) {
    std::lock_guard<std::mutex> run_guard(run_mu_);  // one pool.run at a time (host node vs a direct call)
    const int64_t* ids = reinterpret_cast<const int64_t*>(ids_ptr);
    uint8_t* w = reinterpret_cast<uint8_t*>(w_ptr);
    uint8_t* s = reinterpret_cast<uint8_t*>(s_ptr);
    pool_.run(n, [&](int64_t i) {
      int64_t local = ids[i];
      uint8_t* dw = w + i * row_bytes_;
      uint8_t* ds = s + i * scale_bytes_;
      if (local < 0 || local >= num_rows_) { std::memset(dw, 0, row_bytes_); std::memset(ds, 0, scale_bytes_); return; }
      if (cache_rows_) {
        int64_t slot = local % cache_rows_;
        if (__atomic_load_n(&tags_[slot], __ATOMIC_ACQUIRE) == local) {
          std::memcpy(dw, &cache_w_[slot * row_bytes_], row_bytes_);
          std::memcpy(ds, &cache_s_[slot * scale_bytes_], scale_bytes_);
          // a concurrent refill of this slot could have raced; re-check the tag after the copy
          if (__atomic_load_n(&tags_[slot], __ATOMIC_ACQUIRE) == local) { hits_.fetch_add(1); return; }
        }
      }
      const int64_t row = row_start_ + local;
      pread_full(fd_w_, dw, row_bytes_, off_w_ + row * row_bytes_);
      pread_full(fd_s_, ds, scale_bytes_, off_s_ + row * scale_bytes_);
      misses_.fetch_add(1);
      if (cache_rows_) {
        int64_t slot = local % cache_rows_;
        __atomic_store_n(&tags_[slot], (int64_t)-2, __ATOMIC_RELEASE);  // invalidate while writing
        std::memcpy(&cache_w_[slot * row_bytes_], dw, row_bytes_);
        std::memcpy(&cache_s_[slot * scale_bytes_], ds, scale_bytes_);
        __atomic_store_n(&tags_[slot], local, __ATOMIC_RELEASE);
      }
    });
  }

  // Launch the read as a host node on `stream`: it runs after every prior op on the stream (e.g. the D2H copy of
  // the ids) and before every later one (the device kernel over the staging rows). The buffers and n are fixed at
  // launch, so a captured graph replays the same buffers; the caller fills ids_ptr before each replay.
  void enqueue_read(int64_t stream, int64_t ids_ptr, int64_t w_ptr, int64_t s_ptr, int64_t n) {
    Job* job;
    {
      // one Job per (buffers, n), owned until the table dies: graph replays keep a valid pointer, eager steps reuse it
      std::lock_guard<std::mutex> g(jobs_mu_);
      auto& slot = jobs_[std::make_tuple(ids_ptr, w_ptr, s_ptr, n)];
      if (!slot) slot.reset(new Job{this, ids_ptr, w_ptr, s_ptr, n});
      job = slot.get();
    }
    cudaError_t e = cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), &EngramDiskTable::host_fn, job);
    if (e != cudaSuccess) throw std::runtime_error(std::string("engram_disk: cudaLaunchHostFunc: ") + cudaGetErrorString(e));
  }

  std::vector<int64_t> stats() const { return {hits_.load(), misses_.load()}; }

 private:
  struct Job { EngramDiskTable* t; int64_t ids, w, s, n; };
  static void CUDART_CB host_fn(void* p) {
    auto* j = static_cast<Job*>(p);
    j->t->read_rows(j->ids, j->w, j->s, j->n);
  }
  static void pread_full(int fd, uint8_t* dst, int64_t len, int64_t off) {
    while (len > 0) {
      ssize_t r = ::pread(fd, dst, len, off);
      if (r <= 0) {
        if (r < 0 && errno == EINTR) continue;
        std::memset(dst, 0, len);  // never leave garbage; a short read past EOF reads as zeros
        return;
      }
      dst += r; len -= r; off += r;
    }
  }
  int fd_w_ = -1, fd_s_ = -1;
  int64_t off_w_, off_s_, row_start_, num_rows_, row_bytes_, scale_bytes_, cache_rows_ = 0;
  std::vector<int64_t> tags_;
  std::vector<uint8_t> cache_w_, cache_s_;
  std::atomic<int64_t> hits_{0}, misses_{0};
  std::mutex jobs_mu_, run_mu_;
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, std::unique_ptr<Job>> jobs_;
  Pool pool_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<EngramDiskTable>(m, "EngramDiskTable")
      .def(pybind11::init<const std::string&, int64_t, const std::string&, int64_t, int64_t, int64_t, int64_t, int64_t,
                          int64_t, int>(),
           pybind11::arg("weight_file"), pybind11::arg("weight_offset"), pybind11::arg("scale_file"),
           pybind11::arg("scale_offset"), pybind11::arg("row_start"), pybind11::arg("num_rows"),
           pybind11::arg("row_bytes"), pybind11::arg("scale_bytes"), pybind11::arg("cache_rows") = 0,
           pybind11::arg("threads") = 32)
      .def("read_rows", &EngramDiskTable::read_rows, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("enqueue_read", &EngramDiskTable::enqueue_read)
      .def("stats", &EngramDiskTable::stats);
}
