#!/usr/bin/env bash
# Builds the DeepSeek-V4.1 EXL3 serving image for DGX Spark (GB10): the vLLM image from docker/build-gb10.sh, then
# docker/Dockerfile.exl3 on top of it (exllamav3 v1.6.0 for sm_121 and the plugins/exl3_moe plugin).
#
# Usage: docker/build-gb10-exl3.sh [image tag]
# The vLLM image is tagged darkspyre/vllm-gb10:<commit> and the result darkspyre/vllm-gb10:exl3-<commit> unless a tag
# is given. SKIP_BASE=1 reuses an existing vLLM image: darkspyre/vllm-gb10:<commit>, or the one BASE names, such as one
# built at an earlier commit whose vLLM source is the same.
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

commit="$(git rev-parse --short=10 HEAD)"
base="${BASE:-darkspyre/vllm-gb10:${commit}}"
tag="${1:-darkspyre/vllm-gb10:exl3-${commit}}"

if [ "${SKIP_BASE:-0}" != 1 ]; then
    docker/build-gb10.sh "$base"
fi

DOCKER_BUILDKIT=1 docker build \
  --platform linux/arm64 \
  --file docker/Dockerfile.exl3 \
  --build-arg BASE="$base" \
  --build-arg max_jobs="${MAX_JOBS:-8}" \
  --tag "$tag" \
  .
echo "Built $tag from $base"
