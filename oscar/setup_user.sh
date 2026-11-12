#!/bin/bash
# One-time per-user setup and account check. Run on an Oscar login node from
# your own checkout:  oscar/setup_user.sh
# Creates your personal reai/ directories and prints the limits your account
# actually has, so resource requests can be sized to them.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

mkdir -p "$REAI_RUNS_ROOT" "$REAI_LOG_DIR" "$REAI_IMAGE_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
# The default per-user scratch is private; a shared REAI_SCRATCH keeps its group permissions.
[[ $REAI_SCRATCH == "/oscar/scratch/$USER/reai" ]] && chmod 700 "$REAI_SCRATCH"

section() { printf '\n== %s ==\n' "$1"; }

section "user / groups"
id
section "repo"
echo "$REAI_REPO @ $(git -C "$REAI_REPO" rev-parse --short HEAD) ($(git -C "$REAI_REPO" branch --show-current))"
section "paths"
printf '%-16s %s\n' runs "$REAI_RUNS_ROOT" logs "$REAI_LOG_DIR" images "$REAI_IMAGE_DIR" \
  container "$REAI_SIF$( [[ -e $REAI_SIF ]] && echo ' (present)' || echo ' (missing: build it, see oscar/README.md)')"
section "apptainer"
apptainer --version 2>/dev/null || echo "apptainer not on PATH"
section "account limits (myaccount)"
myaccount 2>/dev/null || echo "myaccount unavailable"
section "your partitions -> QOS"
sacctmgr -n -P list assoc user="$USER" format=partition,qos 2>/dev/null | sort | column -t -s'|'
section "QOS limits: max walltime | per-user resources | per-user running TRES-minutes"
qos=$(sacctmgr -n -P list assoc user="$USER" format=qos 2>/dev/null | sort -u | paste -sd, -)
sacctmgr -n -P show qos "$qos" format=name,maxwall,maxtrespu,maxtresrunminspu 2>/dev/null | column -t -s'|'
section "storage (checkquota)"
checkquota 2>/dev/null || echo "checkquota unavailable"
