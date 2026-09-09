#!/usr/bin/env bash
set -euo pipefail

# Usage: bash docker/build-agentspark-qwen38.sh [--dry-run] [image-tag]
# Builds and loads one local amd64 image. Publishing is a separate user action.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dry_run=0
if [[ ${1:-} == --dry-run ]]; then
  dry_run=1
  shift
fi
image_tag=${1:-agentspark-miles:qwen38-main-m0}
if (( $# > 1 )) || [[ $image_tag == -* ]]; then
  echo 'Usage: bash docker/build-agentspark-qwen38.sh [--dry-run] [image-tag]' >&2
  exit 2
fi

proxy_url=${MILES_BUILD_PROXY:-${HTTPS_PROXY:-${https_proxy:-}}}
cmd=(docker buildx build --platform linux/amd64 --progress plain --load
  -f docker/Dockerfile.agentspark-qwen38
  --build-arg "HTTP_PROXY=$proxy_url"
  --build-arg "HTTPS_PROXY=$proxy_url"
  --build-arg "http_proxy=$proxy_url"
  --build-arg "https_proxy=$proxy_url"
  --build-arg 'NO_PROXY=localhost,127.0.0.1,::1'
  --build-arg 'no_proxy=localhost,127.0.0.1,::1'
  -t "$image_tag" .)
cd "$repo_root"
printf '%q ' "${cmd[@]}"
printf '\n'
if (( ! dry_run )); then
  mkdir -p wheels
  "${cmd[@]}"
fi
