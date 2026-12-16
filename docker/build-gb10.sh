#!/usr/bin/env bash
# Builds the vLLM OpenAI server image for one target only: NVIDIA DGX Spark (GB10 Grace-Blackwell, aarch64,
# CUDA 13, sm_121). Upstream docker/Dockerfile builds every supported GPU architecture on an x86 builder; this
# script builds linux/arm64 and the sm_12x kernels only.
#
# Usage: docker/build-gb10.sh [image tag]
# Run it on an arm64 host: the DGX Spark itself, or an Apple Silicon Mac with about 40 GB of memory given to Docker.
# The build compiles the CUDA and Rust sources and takes one to two hours.
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

case "$(uname -m)" in
  aarch64 | arm64) ;;
  *) echo "Run this on an arm64 host: on $(uname -m) Docker emulates arm64 and the build takes many hours." >&2; exit 1 ;;
esac

tag="${1:-darkspyre/vllm-gb10:$(git describe --tags --always)}"
describe="$(git describe --tags --long --abbrev=10 --match 'v[0-9]*')"
version="${describe%-*}"
revision="${describe##*-}"
distance="${version##*-}"
version="${version%-*}"
version="${version#v}"
if [ "$distance" != 0 ]; then
    version="${version}.dev${distance}"
fi
version="${version}+darkspyre.${revision#g}"
echo "Building vLLM version $version"

# GB10 reports compute capability 12.1. CUDA builds sm_120 code for the 12.x family, and it runs on GB10;
# the DoctorX image of 2026-12-04 used the same list.
arch_list="12.0"
# The aarch64 build of the PyTorch manylinux builder at the commit upstream pins for its x86 builder.
builder="pytorch/manylinuxaarch64-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e@sha256:a890b72b9e8a77383b72502aff69a1101ebf85479225b19d81b0927c0d6b48ec"
jobs="${MAX_JOBS:-8}"

DOCKER_BUILDKIT=1 docker build \
  --platform linux/arm64 \
  --target vllm-openai \
  --file docker/Dockerfile \
  --build-arg BUILD_BASE_IMAGE="$builder" \
  --build-arg CUDA_VERSION=13.2.1 \
  --build-arg VLLM_BUILD_VERSION="$version" \
  --build-arg torch_cuda_arch_list="$arch_list" \
  --build-arg max_jobs="$jobs" \
  --build-arg nvcc_threads=2 \
  --tag "$tag" \
  .
echo "Built $tag for linux/arm64, CUDA arch $arch_list"
