# Running ReAIProject on Brown's Oscar cluster

This directory runs the **team Docker image** (`../Dockerfile`) on Oscar through
Apptainer, with Slurm job scripts. Every person uses their own Oscar account,
their own checkout, and their own run directories.

It does **not** contain training code. It runs whatever is in the repo, such as
the DreamerV3 world model in `World_Model/` (see
[Training the world model](#training-the-world-model-dreamerv3)) or
`run_random.py`, the Crafter random-agent smoke test. See [Status](#status).

## Layout per user

| What | Where (default) | Notes |
|---|---|---|
| Repo checkout | `~/ReAIProject` | Any path works; it is mounted at `/app` in the container |
| Container image | `~/reai/images/reai-dev.sif` → `reai-dev-<commit>.sif` | Built from the Dockerfile's `gpu` target (~3.3 GB: JAX + CUDA 12, CPU PyTorch) |
| Runs | `/oscar/scratch/$USER/reai/runs/<name>_<timestamp>_<rand>/` | Slurm log, `run_info.txt`, `gpu_usage_<job>.csv` |
| Logs for image builds | `/oscar/scratch/$USER/reai/logs/` | |
| Apptainer cache/tmp | `/oscar/scratch/$USER/reai/apptainer/` | Keeps `$HOME` quota free |

`/oscar/scratch/$USER/reai` is created private (`700`). Scratch files untouched
for 30 days may be purged, so copy results you want to keep (or back them up via
the team S3 setup once it lands).

## Per-user settings (`~/.reai_oscar.env`)

Every script reads this file if it exists. Leave it out to use the defaults
above. Everything personal goes here, not in the repo:

```bash
REAI_ACCOUNT=<slurm-account>          # if you have lab priority/condo access
REAI_GPU_PARTITION=<partition>        # default partition for GPU jobs (default: gpu)
REAI_ENV_FILE=$HOME/.reai.env         # private credentials passed into jobs (see Secrets)
REAI_BINDS=/oscar/data/<group>        # extra host paths visible in the container
REAI_RUNS_ROOT=...                    # move runs, e.g. to shared storage
REAI_IMAGE_DIR=...                    # move images, e.g. to shared storage
```

See `env.sh` for the full list.

## Account limits

Limits depend on each person's account, so size requests from what
`oscar/setup_user.sh` prints for you. For reference, this is what a **free
exploratory account** had on 2026-11-10 (from `myaccount` and `sacctmgr`):

| Partition | QOS | Per-user limit | Walltime |
|---|---|---|---|
| `gpu` | `norm-gpu` | 2 GPUs, 12 CPUs, 192 GB RAM | Budget of running jobs: 5760 GPU-min and 34560 CPU-min, e.g. 1 GPU + ≤6 CPUs for up to 96 h, or 2 GPUs for 48 h |
| `gpu-debug` | `gpu-debug` | 4 GPUs, 8 CPUs, 96 GB | 1 h max |
| `batch` | `normal` | 64 CPUs, 492 GB | Budget 220000 CPU-min |
| `debug` | `debug` | — | 1 h max |

The `gpu` and `gpu-debug` partitions have mixed GPU models: Quadro RTX 6000
(24 GB), RTX 3090, RTX A5000/A5500, A40, RTX A6000, L40S, and (`gpu-debug`) H100.
You get whichever is free unless you pass `--gpu-type` (list the names with
`sinfo -p gpu -o %G`). The Quadro RTX 6000 has no native bfloat16, which
DreamerV3 uses, so prefer the Ampere or newer cards for training.
High-end partitions (`gpu-he`, H100/B200) are not available to exploratory
accounts. If you have priority or condo access, set `REAI_ACCOUNT` and
`REAI_GPU_PARTITION` (see above) or pass `-A`/`-p` per job.

## One-time setup (each teammate)

**1. SSH alias (laptop).** `ssh.ccv.brown.edu` asks for your Brown password and
Duo. Connection sharing makes later `ssh`/`scp`/`rsync` reuse one login. Add
this to `~/.ssh/config`:

```
Host oscar
  HostName ssh.ccv.brown.edu
  User <your-brown-username>
  ControlMaster auto
  ControlPath ~/.ssh/cm-%C
  ControlPersist 8h
  ServerAliveInterval 15
```

Then run `ssh oscar` once in a terminal and finish the login yourself.

**2. Get the repo onto Oscar.** The GitHub repo is private, so Oscar needs your
own GitHub access. Pick one:
- `ssh -A oscar`, then `git clone git@github.com:RioVossKernan/ReAIProject.git ~/ReAIProject`.
  This forwards your laptop's GitHub SSH key, so no key is stored on Oscar.
  If a shared connection is already open, run `ssh -O exit oscar` first so the
  new login carries the forwarding.
- Use a fine-grained personal access token with `git clone https://...`, keeping
  the token in your own Oscar credential store.
- From the laptop: `rsync -a --exclude .env ./ oscar:ReAIProject/`

**3. Check your account (Oscar login node).**

```bash
cd ~/ReAIProject
oscar/setup_user.sh      # creates your dirs; prints limits, partitions, quota
```

**4. Build the container.** This needs a laptop with Docker (OrbStack or Docker Desktop):

```bash
oscar/build_image.sh            # builds the gpu target for linux/amd64, copies the tarball to your Oscar scratch
```

The first build takes ~15 min on an Apple Silicon Mac, and the ~3.3 GB upload
took ~3 min. `REAI_DOCKER_TARGET=cpu oscar/build_image.sh` builds the small
CPU-only image instead. Then on Oscar (this runs as a CPU job, ~20 min for the
GPU image, and waits for it):

```bash
oscar/build_sif.sh /oscar/scratch/$USER/reai/images/reai-dev-<tag>.tar
```

Rebuild whenever `Dockerfile`, `requirements.txt`, `World_Model/requirements.txt`
or `requirements-gpu.txt` changes. The image is tagged with the git commit, plus
`-dirty` if those files had uncommitted changes.

## Running jobs

```bash
oscar/submit.sh [options] -- <command...>      # oscar/submit.sh --help for all options
```

| Option | Default | |
|---|---|---|
| `-n/--name` | `job` | run name → job name `reai-<name>` and run dir |
| `-p/--partition` | `$REAI_GPU_PARTITION` (`gpu`) if GPUs > 0 else `batch` | use `gpu-debug` for quick GPU tests |
| `-A/--account` | `$REAI_ACCOUNT`, else Oscar's default | Slurm account |
| `-g/--gpus` | `1` | `0` for CPU-only jobs |
| `--gpu-type` | any | GPU model, e.g. `nvidia_rtx_a5000`, `l40s` |
| `-c/--cpus` | `4` | CPU cores (`--cpus-per-task`) |
| `-m/--mem` | `16G` | system RAM |
| `-t/--time` | `01:00:00` | walltime |
| `--run-dir` | new dir | submit into an existing run dir (to continue a run) |
| `--sif` | `~/reai/images/reai-dev.sif` | pin a specific image |
| `--sbatch-arg` | — | pass any extra sbatch flag (repeatable) |
| `--dry-run` | — | print the sbatch command only |

Inside the container:
- The repo is at `/app`. This is your live checkout, not the copy baked into the image.
- `$REAI_RUN_DIR` is the run directory, and it's writable.
- The host environment is cleared (`--cleanenv`), and `~/.local` Python packages are ignored.
- Only these host variables pass through: `CUDA_VISIBLE_DEVICES`, `PYTHONHASHSEED`, and anything in `REAI_ENV_FILE`.

```bash
# CPU smoke test (Crafter random agent)
oscar/submit.sh -n crafter-smoke -g 0 -c 1 -m 4G -t 00:10:00 -- python run_random.py

# Check the container can see an allocated GPU
oscar/submit.sh -n gpu-check -p gpu-debug -g 1 -c 1 -m 4G -t 00:05:00 -- nvidia-smi

# Reproducible Crafter episodes need a fixed hash seed (see Known issues)
PYTHONHASHSEED=0 oscar/submit.sh -n crafter-smoke -g 0 -c 1 -m 4G -t 00:10:00 -- python run_random.py
```

**Secrets** (for example personal S3 keys) go in a private file, outside the repo:

```bash
umask 077; printf 'KEY=value\n' > ~/.reai.env
REAI_ENV_FILE=~/.reai.env oscar/submit.sh ...
```

For the clip store (`World_Model/clipstore`), the file needs `DATABASE_URL`,
`S3_BUCKET`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Put the database
URL in single quotes (`DATABASE_URL='postgresql://...&...'`): Apptainer parses
the file like a shell script, and the `&` in the URL would otherwise break it.

Never put secrets on the command line, because the command is logged to
`run_info.txt`. `.env` is excluded from the Docker build (`.dockerignore`), so
credentials can't end up inside a shared image.

**Continuing a run:** `oscar/submit.sh --run-dir <existing run dir> ... -- <cmd>`.
The new job writes its own `slurm-<jobid>.out` and appends to `run_info.txt`.
Training resumes only if the training code reloads its checkpoint from
`$REAI_RUN_DIR`. DreamerV3 does (below); the PyTorch scripts in `World_Model/`
don't yet.

### Training the world model (DreamerV3)

`World_Model/finetune_dreamerv3_crafter.py` (the official DreamerV3 on JAX) runs
on the GPU image. By default it writes logs and checkpoints into the repo, so
point `--logdir` at the run dir. `bash -c` with single quotes makes
`$REAI_RUN_DIR` expand inside the job:

```bash
oscar/submit.sh -n dreamer -p gpu --gpu-type nvidia_rtx_a5000 -g 1 -c 2 -m 32G -t 24:00:00 -- \
  bash -c 'python World_Model/finetune_dreamerv3_crafter.py --logdir="$REAI_RUN_DIR/logdir" --run.steps=100000'
```

- **Resume:** DreamerV3 saves `logdir/ckpt/` every `--run.save_every` seconds
  (default 300 s) and loads the latest one at startup. To continue after a
  walltime limit, resubmit with `--run-dir <that run dir>` and the same command.
- **Every job spends ~5 min compiling** before training starts.
- **Measured on an RTX A5000** (default config: batch 16×64, train ratio 512,
  1 env; only ~1.5 min of training, so rough): ~3.3 env steps/s, ~1,700 replayed
  steps/s trained, 8.5 GB GPU memory, 11 GB RAM, ~1 CPU core busy. At that rate
  100k env steps take ~8 h and 1M ~3.5 days, so long runs need several
  `--run-dir` resubmissions or a lower `--run.train_ratio`.
- RAM grows with the in-memory replay buffer (each 64×64 RGB frame is ~12 KB),
  so raise `-m` for runs beyond a few hundred thousand env steps and check `seff`.
- **Monitor:** `logdir/metrics.jsonl` and `logdir/scores.jsonl`, plus the Slurm
  log every `--run.log_every` seconds.
- The PyTorch scripts (`run_training.py`, `train_crafter_lite.py`) run on CPU only
  in this image: PyTorch is the CPU build.

### Running the VLM (rulebook from gameplay clips)

The VLM has its own image (vLLM + CUDA PyTorch), so it never disturbs the JAX
image. A job starts a vLLM server for the model, waits until it is healthy, runs a
client against it, and stops it. Details and local testing:
[`VLM_Model/README.md`](../VLM_Model/README.md).

**The vLLM build must target CUDA 12.x.** Oscar's GPU driver supports CUDA 12.9
at most. vLLM 0.33's default build is CUDA 13 and fails at startup with
`The NVIDIA driver on your system is too old (found version 12090)`. Tested on an
L40S on 2026-11-26: the official image `vllm/vllm-openai:v0.32.0-x86_64-cu129`.
The Dockerfile's `vlm` target (`REAI_DOCKER_TARGET=vlm oscar/build_image.sh`, then
`oscar/build_sif.sh`) has not been run on Oscar; if you use it, check that
`torch.version.cuda` is 12.x.

```bash
source oscar/env.sh
# One-time: pull the official image in a CPU job (~1 h, ~11 GB SIF). Without the
# mksquashfs limits it uses every core on the node and runs out of memory.
sbatch -J vllm-pull -p batch -c 8 --mem 48G -t 02:00:00 --export=ALL --wrap \
  "apptainer build --mksquashfs-args '-processors 8 -mem 4G' \
   $REAI_IMAGE_DIR/vllm-openai-v0.32.0-cu129.sif docker://vllm/vllm-openai:v0.32.0-x86_64-cu129"
ln -sf vllm-openai-v0.32.0-cu129.sif $REAI_IMAGE_DIR/reai-vlm.sif   # the $REAI_VLM_SIF default
# One-time: that image ships a torchcodec built for CUDA 13 (libnvrtc.so.13 missing),
# and vLLM only skips it on ImportError, so `vllm serve` crashes. Shadow it with a
# stub (only audio/video decoding uses torchcodec; the clients send frames).
mkdir -p ~/reai/stubs/torchcodec
echo 'raise ImportError("torchcodec disabled: CUDA 13 build in a CUDA 12.9 image")' \
  > ~/reai/stubs/torchcodec/__init__.py
# Pass this to VLM jobs only (the path is the image's site-packages)
vlm_binds=$HOME/reai/stubs/torchcodec:/usr/local/lib/python3.12/dist-packages/torchcodec

# Download weights (~15 GB) into $REAI_HF_HOME on scratch, in a CPU job (~3 min)
oscar/vlm_download.sh
# Clips: 3 PPO rollouts into VLM_Model/clips (CPU job, team image)
oscar/submit.sh -n vlm-clips -g 0 -c 4 -m 8G -t 00:15:00 -- \
  python VLM_Model/record_crafter_clips.py --policy ppo --num_clips 3
# Smoke test on gpu-debug (~5 min): 2 clips, rulebook "smoke"
REAI_BINDS=$vlm_binds oscar/submit.sh -n vlm-smoke -p gpu-debug -g 1 --gpu-type l40s \
  -c 8 -m 64G -t 01:00:00 --sif ~/reai/images/reai-vlm.sif -- bash oscar/vlm_job.sh
# Full run: writes SCALAR/rulebooks/vlm_onevision.md in your checkout
REAI_BINDS=$vlm_binds oscar/submit.sh -n vlm-rulebook -g 1 --gpu-type l40s -c 8 -m 64G \
  -t 02:00:00 --sif ~/reai/images/reai-vlm.sif -- bash oscar/vlm_job.sh \
  python3 VLM_Model/write_rulebook.py --clips VLM_Model/clips --name onevision
```

- `job.sbatch` binds `$REAI_HF_HOME` (default `/oscar/scratch/$USER/reai/hf`) and
  sets `HF_HOME` inside the container once that directory exists. Jobs run with
  `HF_HUB_OFFLINE=1`, so missing weights fail fast instead of downloading on a
  GPU; re-run `oscar/vlm_download.sh` after a scratch purge.
- GPU: a 7B model in bf16 is ~16 GB of weights. 48 GB cards (L40S, A40, A6000)
  fit the default 32k context; on 24 GB cards (A5000, 3090) set
  `VLM_MAX_MODEL_LEN=16384` and fewer `--num_frames`. Avoid the Quadro RTX 6000
  (no bf16).
- `vllm.log` and `pip-freeze.txt` are saved in the run directory.
- `vlm_job.sh`, `vlm_download.sh` and the clients run in both the official image
  and the `vlm` target: they use `python3`, check health with Python instead of
  curl, and `read_clip` falls back to OpenCV when imageio isn't installed.

### Captioning every clip in the clip store

Full guide: [`VLM_Model/CAPTIONING.md`](../VLM_Model/CAPTIONING.md).
`oscar/caption_clips.sh` captions every clip in S3 that has no caption yet, with
the best setup from `.claude/skills/caption-clips` (Qwen3-VL-32B-FP8,
`sprites-vote`), and saves one caption per clip in Neon (`clip_captions`, see
`World_Model/README.md`). Run it on a login node; it waits a few minutes for the
first step, then submits the rest and returns:

1. **prepare** (CPU job): lists clips with no caption, splits them into shards,
   downloads each shard's videos to `<run dir>/shards/NNN/`.
2. **caption** (one GPU job per shard): `vlm_job.sh` + `describe_clips.py`,
   writing `shards/NNN.notes.json`.
3. **store** (CPU job, after every caption job ends): saves the notes and prints
   captioned / pending clips per source.

```bash
# One-time, besides the VLM image and torchcodec stub above:
oscar/vlm_download.sh Qwen/Qwen3-VL-32B-Instruct-FP8      # ~35 GB, CPU job
# Clip store credentials in a private file (see "Storing clips"), default ~/.reai.env
oscar/caption_clips.sh --limit 40                         # pilot: one shard of 40 clips
oscar/caption_clips.sh                                    # everything still uncaptioned
python -m World_Model.clipstore caption-status            # progress (inside the dev image)
```

Re-run the script to caption new uploads or a shard that failed or ran out of
time: captioned clips are skipped, and every VLM answer is cached in
`$CAPTION_CACHE` (default `$REAI_SCRATCH/captions/cache`), so a redone shard
only asks for what is missing. Don't start a second run before the first one's
store job has finished, or both will caption the same clips.

Settings are environment variables (`oscar/caption_clips.sh --help`). The
defaults fit `gpu-debug`: H100s, 1-hour jobs, 4 at once, each with 2 CPUs and
24 GB (the partition's per-user limit is 8 CPUs and 96 GB). Size
`CAPTION_SHARD` from the pilot so a job ends well within the hour. On `gpu`
instead (2 GPUs at once, long jobs), use e.g. `CAPTION_PARTITION=gpu
CAPTION_GPU_TYPE=l40s CAPTION_TIME=08:00:00 CAPTION_SHARD=400`; the model's FP8
weights need a 48 GB or larger card.

## Monitoring

```bash
myq                                         # your jobs (CCV helper)
tail -f /oscar/scratch/$USER/reai/runs/<run>/slurm-<jobid>.out
column -s, -t < /oscar/scratch/$USER/reai/runs/<run>/gpu_usage_<jobid>.csv | tail
srun --jobid=<jobid> --overlap nvidia-smi   # live GPU view inside a running job
seff <jobid>                                # CPU/RAM usage after it ends
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqMem,AllocTRES%40
scancel <jobid>
```

GPU jobs sample utilisation, memory, and power every 30 s into
`gpu_usage_<jobid>.csv` (set `REAI_GPU_LOG_INTERVAL` to change the interval). Each job's
footer reports peak RAM.

## Sharing with teammates

- **The team has no shared Oscar storage yet** (as of 2026-11-10). Check yours
  with `checkquota` and `groups`. If `~/data` points at a course directory from
  another class, don't put project data there.
- So the default setup is **per-user**. Everyone uses the same scripts and the
  same Dockerfile, but has their own image, runs, and credentials. Your default
  scratch root is private, so nobody can read anyone else's runs.
- **Once a group directory exists:** a PI or faculty sponsor has to request it,
  along with a Unix group, from CCV (support@ccv.brown.edu). Then each person
  sets this in `~/.reai_oscar.env`:
  ```bash
  REAI_IMAGE_DIR=/oscar/data/<group>/reai/images          # one SIF for everyone
  REAI_RUNS_ROOT=/oscar/data/<group>/reai/runs/$USER      # runs stay separate per person
  ```
  New run dirs follow your `umask`. Use `umask 027` so the group can read your
  runs but not change them. Credentials stay in each person's own `REAI_ENV_FILE`.
- **Teammates without Docker:** if the Docker owners publish the image to a
  registry, anyone can build the SIF on Oscar with
  `apptainer build reai-dev.sif docker://<registry>/<image>:<tag>` (in an
  `interact` session or job). That's their call; nothing here publishes images.

## Status

Validated on an exploratory account with Apptainer 1.4.x: the CPU image
(`b8e2285` plus the `.dockerignore` fix) on 2026-11-10, and the GPU image (`gpu`
target at `f6b1f32`) on 2026-11-12.

| Check | Result |
|---|---|
| amd64 image builds from the team Dockerfile on an Apple Silicon Mac; imports Crafter; contains no `.env` | ✅ |
| Tarball → SIF on a compute node (`build_sif.sh`) | ✅ ~3 min, 110 MB, sha256 recorded |
| Crafter episode inside the container on a CPU node (`batch`) | ✅ 113 MB peak RAM |
| GPU passthrough (`--nv`) on `gpu-debug` | ✅ Quadro RTX 6000 (24 GB, CUDA 12.9) visible in container; Crafter ran; GPU CSV written |
| Run dirs unique when submitted in the same second | ✅ |
| `--run-dir` reuse: new log, appended `run_info.txt`, container can write to run dir | ✅ |
| `REAI_ENV_FILE` reaches the container (dummy value only) | ✅ |
| GPU image: JAX 0.4.33 sees the GPU via `--nv` | ✅ `CudaDevice(id=0)` on an RTX A5000 |
| DreamerV3 trains on `gpu-debug` (7 min job) | ✅ compiles in ~5 min, losses fall, metrics, scores and checkpoints written to `$REAI_RUN_DIR/logdir` |
| DreamerV3 resume in a second job | Not run yet: it reported "Did not find any checkpoint" on a fresh dir, so it does check at startup |

**Not integrated yet:**
1. **PyTorch on GPU.** The `gpu` image's PyTorch is the CPU build. The official
   vLLM image (CUDA 12.9 PyTorch, no JAX) runs the VLM on Oscar (2026-11-26, L40S:
   `write_rulebook.py`, `skill_reward_proposer.py` and
   `train_hierarchical_rl.py --mode propose_skills` end to end). The Dockerfile's
   `vlm` target has not been run on Oscar. Training the PyTorch world models on
   Oscar would use a similar image.
2. **Resume across jobs.** DreamerV3 supports it (above) but it hasn't been
   exercised across two jobs yet.
3. **S3 backup (S3 owner).** Back up the run directories. Credentials go in each
   person's `REAI_ENV_FILE`.
4. **Training dashboards and viewers.** DreamerV3 writes `metrics.jsonl`,
   `scores.jsonl` and `scope/` into its logdir; no viewer is set up.

## Known issues

- **Crafter episodes aren't reproducible across processes by default.**
  `run_random.py` with `seed=0` gave different episodes across runs: locally
  154/140/154 steps, and on Oscar 154 then 139. With `PYTHONHASHSEED=0` it was
  repeatable locally (193/193), but two Oscar jobs on different nodes
  still differed (142 vs 185 steps). The cause is not identified. Before comparing
  real vs. predicted rollouts, the evaluation code should verify determinism, or
  log full trajectories instead of relying on seeds.
- Apptainer prints `warn xattr ... ENOTSUP` while building SIFs on scratch.
  This is harmless.
- Building the GPU SIF takes ~20 min, mostly unpacking 3.5 GB onto scratch (a
  network filesystem).
- DreamerV3 logs `Can't import tensorflow.python.profiler.trace` when its JAX
  profiler starts. This is harmless; training continues.
- A job stopped by `timeout` shows as `FAILED` with exit code 124 in `sacct`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `container not found` | Build it (setup step 4) or pass `--sif` |
| `exec format error` / illegal instruction | Image was built for arm64; use `oscar/build_image.sh` (forces `linux/amd64`) |
| Pending with `(QOSMax…)` / `(AssocGrp…RunMinutes…)` | Request exceeds your limits or remaining budget; check `oscar/setup_user.sh` and shrink `-g/-c/-m/-t` |
| Pending with `(Resources)` / `(Priority)` | Normal queueing; `gpu-debug` is faster for jobs under 1 h |
| `git clone` asks for a username | Repo is private; see setup step 2 |
| Python picks up wrong packages | Don't remove `--cleanenv`/`PYTHONNOUSERSITE`; rebuild the image after dependency changes |
| Disk quota errors in `$HOME` | `env.sh` sends the Apptainer cache to scratch; clear `~/.apptainer` if it was created earlier |
| `ssh oscar` asks for Duo every time | Check `ControlMaster`/`ControlPath`; `ssh -O check oscar` |
