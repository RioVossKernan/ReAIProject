#!/bin/bash
# Convert a tarball from oscar/build_image.sh into an Apptainer image, inside a
# short CPU job (containers must not be built or run on login nodes).
# Run on an Oscar login node:
#
#   oscar/build_sif.sh /oscar/scratch/$USER/reai/images/reai-dev-<tag>.tar [link-name]
#
# Produces $REAI_IMAGE_DIR/reai-dev-<tag>.sif and points a symlink at it:
# reai-vlm.sif for images built from the `vlm` target (tag ends in -vlm),
# reai-dev.sif otherwise, or the given link-name.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

tar=$(realpath "${1:?usage: oscar/build_sif.sh <reai-dev-TAG.tar>}")
name=$(basename "$tar" .tar)
sif="$REAI_IMAGE_DIR/$name.sif"
case $name in
  *-vlm) default_link=reai-vlm.sif ;;
  *) default_link=reai-dev.sif ;;
esac
link=${2:-$default_link}
manifest="${tar%.tar}.manifest"
mkdir -p "$REAI_IMAGE_DIR" "$REAI_LOG_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

echo "Building $sif (waits for the job to finish; log in $REAI_LOG_DIR)"
sbatch --wait --job-name=reai-build-sif --partition=batch \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:45:00 \
  --output="$REAI_LOG_DIR/build_sif-%j.out" --export=ALL \
  --wrap="set -e
hostname; apptainer --version
apptainer build --force '$sif' 'docker-archive://$tar'
if [ -f '$manifest' ]; then cp '$manifest' '$REAI_IMAGE_DIR/'; fi
sha256sum '$sif' > '$sif.sha256'
ln -sfn '$name.sif' '$REAI_IMAGE_DIR/$link'
ls -l '$REAI_IMAGE_DIR'"

ls -l "$REAI_IMAGE_DIR/$link"
