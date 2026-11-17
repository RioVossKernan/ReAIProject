#!/bin/bash
# Build the team Dockerfile for Oscar (linux/amd64), export it as a tarball,
# and copy it to your Oscar scratch. Run on your laptop from anywhere:
#
#   oscar/build_image.sh [ssh-host]      # default host alias: oscar
#
# Builds the Dockerfile's `gpu` stage (JAX + CUDA for World_Model/) by default;
# REAI_DOCKER_TARGET=cpu builds the small CPU-only image instead.
# REAI_DOCKER_TARGET=vlm builds the VLM image (vLLM + CUDA PyTorch, VLM_Model/).
#
# Then on Oscar: oscar/build_sif.sh <printed tar path>
set -euo pipefail

host=${1:-oscar}
target=${REAI_DOCKER_TARGET:-gpu}
repo=$(cd "$(dirname "$0")/.." && pwd)

tag=$(git -C "$repo" rev-parse --short HEAD)
git -C "$repo" diff --quiet HEAD -- Dockerfile requirements.txt World_Model/requirements.txt requirements-gpu.txt requirements-vlm.txt .dockerignore \
  && [[ -z $(git -C "$repo" ls-files --others --exclude-standard -- requirements-gpu.txt requirements-vlm.txt) ]] \
  || tag="$tag-dirty"
[[ $target == gpu ]] || tag="$tag-$target"
image="reai-dev:oscar-$tag"

if [[ -f "$repo/.env" ]] && ! grep -qx '.env' "$repo/.dockerignore"; then
  echo "error: .env exists but is not in .dockerignore; it would be baked into the image" >&2
  exit 1
fi

# Oscar compute nodes are x86_64; Apple Silicon builds arm64 by default.
docker buildx build --platform linux/amd64 --target "$target" -t "$image" --load "$repo"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar_name="reai-dev-$tag.tar"
docker save "$image" -o "$tmp/$tar_name"
{
  echo "image=$image"
  echo "target=$target"
  echo "image_id=$(docker image inspect --format '{{.Id}}' "$image")"
  echo "git_commit=$(git -C "$repo" rev-parse HEAD)"
  echo "built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "built_by=$(git -C "$repo" config user.name || whoami)"
} > "$tmp/reai-dev-$tag.manifest"

remote_user=$(ssh "$host" 'echo $USER')
dest="/oscar/scratch/$remote_user/reai/images"
ssh "$host" "mkdir -p '$dest'"
scp "$tmp/$tar_name" "$tmp/reai-dev-$tag.manifest" "$host:$dest/"

echo
echo "Copied to $host:$dest/$tar_name"
echo "Next, on Oscar:  oscar/build_sif.sh $dest/$tar_name"
