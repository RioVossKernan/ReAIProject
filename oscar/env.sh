# Per-user Oscar paths, sourced by the other oscar/ scripts.
# Override any value by exporting it, or by putting it in ~/.reai_oscar.env.
# Everything defaults to the current user's own directories, so teammates
# never write into each other's runs.

[[ -f "$HOME/.reai_oscar.env" ]] && source "$HOME/.reai_oscar.env"

REAI_REPO=${REAI_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}

# Scratch: fast, large, but files untouched for 30 days may be purged.
REAI_SCRATCH=${REAI_SCRATCH:-/oscar/scratch/$USER/reai}
REAI_RUNS_ROOT=${REAI_RUNS_ROOT:-$REAI_SCRATCH/runs}
REAI_LOG_DIR=${REAI_LOG_DIR:-$REAI_SCRATCH/logs}

# Container images: kept in home (small, not purged). reai-dev.sif is a
# symlink to the most recently built image.
REAI_IMAGE_DIR=${REAI_IMAGE_DIR:-$HOME/reai/images}
REAI_SIF=${REAI_SIF:-$REAI_IMAGE_DIR/reai-dev.sif}
# The VLM image (Dockerfile `vlm` target) has its own symlink.
REAI_VLM_SIF=${REAI_VLM_SIF:-$REAI_IMAGE_DIR/reai-vlm.sif}

# Hugging Face / vLLM caches for VLM weights (~16 GB per 7B model). On scratch,
# so re-run oscar/vlm_download.sh if weights are purged after 30 days idle.
REAI_HF_HOME=${REAI_HF_HOME:-$REAI_SCRATCH/hf}

# Per-user Slurm defaults: a lab priority/condo account and the partition used
# for GPU jobs. Empty account = Oscar's "default" account.
REAI_ACCOUNT=${REAI_ACCOUNT:-}
REAI_GPU_PARTITION=${REAI_GPU_PARTITION:-gpu}

# Extra host paths to bind into the container (comma-separated), e.g. a data dir.
REAI_BINDS=${REAI_BINDS:-}

# Optional KEY=VALUE file passed into the container (chmod 600; keep it outside
# the repo), e.g. personal S3 credentials. Unset by default.
REAI_ENV_FILE=${REAI_ENV_FILE:-}

# Keep Apptainer's layer cache and build scratch out of $HOME.
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$REAI_SCRATCH/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$REAI_SCRATCH/apptainer/tmp}
