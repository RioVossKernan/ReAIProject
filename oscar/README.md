# Train DreamerV3 on Crafter on OSCAR

This trains the bundled official DreamerV3 world model **and policy**, from
scratch unless the run directory already contains a checkpoint. It does not
train VLM skills or a hierarchy. The `crafter` preset uses the game's native
reward. Achievement labels are not supplied to a VLM by these scripts.

## 1. Copy this checkout

From your Mac, replacing `YOUR_BROWN_USERNAME`:

```bash
rsync -av --exclude='.venv*' --exclude='__pycache__' \
  --exclude='World_Model/logdir/' --exclude='checkpoints/' \
  ./ YOUR_BROWN_USERNAME@ssh.ccv.brown.edu:~/ReAIProject/
ssh YOUR_BROWN_USERNAME@ssh.ccv.brown.edu
cd ~/ReAIProject
```

The copy includes uncommitted preparation changes and `.git`, needed to record
the revision. Do not copy old logs as an assumed working checkpoint.

## 2. Install inside a GPU allocation

```bash
interact -q gpu -g 1 -f ampere -m 32g -n 4
cd ~/ReAIProject
nvidia-smi
command -v python3.11
bash oscar/setup.sh
```

Use a Python 3.11 executable available on your account; if necessary inspect
`module avail` and load an appropriate Python module. Set `REAI_PYTHON` to its
path and load that same module before future batch submissions. The installer
uses pip-provided CUDA 12 libraries, so avoid mixing in unrelated CUDA/cuDNN
modules. If JAX reports library conflicts, inspect your loaded modules and
`LD_LIBRARY_PATH` following Brown's JAX guidance.

`setup.sh` creates `~/.venvs/reai-dreamer`, installs the local Crafter source,
checks dependencies, records `requirements-resolved.txt` inside the environment,
and tests imports, GPU execution, and Crafter stepping. Override `REAI_VENV`
consistently in setup and submission if you prefer another location.

The requirements pin the core stack to a baseline for the bundled code, including
its JAX 0.4.33 version. **This baseline has not yet been installed or GPU-tested on
OSCAR.** A successful setup and pilot are required before production. If setup
fails, preserve the error and fix the environment rather than upgrading JAX
independently of Dreamer's other dependencies.

## 3. Submit the pilot

Exit the interactive allocation, then submit from the repository root:

```bash
exit
cd ~/ReAIProject
sbatch oscar/train.sbatch pilot
squeue -u "$USER"
```

The pilot requests one GPU, four CPUs, 32 GB RAM, and two hours. It uses the
`size12m` model preset, 3,000 environment steps, and a reduced training ratio of
32 for pipeline validation. These are starting resource requests, not measured
requirements. Adjust partition, account, GPU constraint, or time using `sbatch`
options as required by your allocation. No specific GPU constraint is hardcoded.

Watch `reai-JOBID.out`. Run output defaults to
`~/scratch/reai/crafter-pilot-seed0/`. Check `metrics.jsonl` for finite
`train/loss/...` values and nonzero training throughput; environment scores alone
do not prove model updates occurred. Check that `ckpt/` contains checkpoint data
and `replay/` contains saved gameplay. Each job records its software environment,
GPU, Git revision, status, and tracked working-tree patch under the run directory.

## 4. Verify restart before production

After the pilot completes, extend the same run:

```bash
sbatch oscar/train.sbatch pilot --run.steps=4000
```

Confirm the log reports checkpoint restoration and the step counter continues
from the saved pilot, rather than starting again at zero. `run.steps` is the total
target, not additional steps. Preserve the model size, seed, batch dimensions,
and other training settings when resuming. The same run directory restores the
agent, counter, and replay through Dreamer's existing checkpoint mechanism;
environment episodes may restart. Concurrent writers to one directory are blocked.

Check GPU memory, RAM, storage, and elapsed time with the job output and
`sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,AllocTRES`. Training ratio 512
costs more than the pilot's 32, so do not extrapolate pilot speed directly.

## 5. Start the main run

```bash
sbatch --time=12:00:00 oscar/train.sbatch train
```

This starts a separate run at `~/scratch/reai/crafter-train-seed0/`, with the same
model size, 1.1 million total environment steps, training ratio 512, and a replay
capacity of 100,000 transitions. Confirm the runtime is allowed for your account
and adjust it based on measurements. Submit the same command to resume after a
wall-time limit. Periodic saves occur every 300 seconds; a hard termination can
lose progress since the last completed save. Normal completion saves once more.

To name another run or seed:

```bash
export REAI_RUN_DIR="$HOME/scratch/reai/crafter-size12m-seed1"
export REAI_SEED=1
sbatch --time=12:00:00 oscar/train.sbatch train
```

The 100,000-transition replay limits memory use; it is a rolling training store,
not an archive of every transition. Plan a separate dataset export if the VLM
experiment needs complete gameplay history. Back up useful checkpoints, replay,
configuration, and metadata to your group's persistent data storage. OSCAR scratch
files not accessed for 30 days may be purged. Check quotas with `checkquota`.

## References

- [Brown GPU job submission](https://docs.ccv.brown.edu/oscar/gpu-computing/submit-gpu)
- [Brown JAX setup](https://docs.ccv.brown.edu/oscar/gpu-computing/installing-frameworks-pytorch-tensorflow-jax/installing-jax)
- [Brown filesystem and scratch policy](https://docs.ccv.brown.edu/oscar/managing-files/filesystem)

Local validation covers shell/Python syntax and launcher argument handling. Actual
dependency compatibility, model updates, memory requirements, and checkpoint
recovery must be verified with the OSCAR pilot. No cluster job has been submitted.
