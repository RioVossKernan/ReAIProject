# VLM: gameplay clips → rulebook

Part of the pipeline `world model → gameplay clips → VLM → text rulebook → SCALAR`.
A video VLM watches Crafter clips and writes the rulebook SCALAR reads
(`SCALAR/rulebooks/vlm_<name>.md`).

## How it runs

The model is served by **vLLM** as an OpenAI-compatible server; the scripts here
are HTTP clients (`vlm_client.py`). On Oscar, `oscar/vlm_job.sh` starts the
server inside the job, waits for it, runs a client, and stops it. See
[Running the VLM](../oscar/README.md#running-the-vlm-rulebook-from-gameplay-clips)
for the commands.

| Setting | Default |
|---|---|
| Model | `llava-hf/llava-onevision-qwen2-7b-ov-hf` (`$VLM_MODEL`) |
| Server | `http://localhost:8000/v1` (`$VLM_BASE_URL`) |
| Frames per clip | 16, evenly spaced over the whole clip, sent as an image sequence |
| Frame size | 256×256 (nearest-neighbour, keeps the pixel art sharp) |
| Image | Dockerfile `vlm` target, deps in `../requirements-vlm.txt` (linux/amd64 + CUDA) |

The original target, `lmms-lab/LLaVA-Video-7B-Qwen2`, is in LLaVA-NeXT's own
format, which plain transformers and vLLM do not load. LLaVA-OneVision is the
same Qwen2-7B LLaVA family in Hugging Face format. `Qwen/Qwen2.5-VL-7B-Instruct`
is the main alternative; switch with `VLM_MODEL=... bash oscar/vlm_job.sh ...`
(download it first with `oscar/vlm_download.sh Qwen/Qwen2.5-VL-7B-Instruct`).

## Scripts

| Script | What it does |
|---|---|
| `record_crafter_clips.py` | Records real Crafter episodes to `clips/*.mp4` (PPO or random policy), with a `.json` sidecar of actions and achievements (ground truth, never shown to the VLM). Stand-in until the world model renders rollouts. |
| `write_rulebook.py` | Clips → per-clip observations → merged rulebook at `SCALAR/rulebooks/vlm_<name>.md`, plus `.notes.json` with each clip's notes. |
| `vlm_client.py` | Server client (retries, disk cache, temperature 0) and the even frame sampler. Raises `VLMError` instead of falling back. |
| `skill_reward_proposer.py` | Skill proposals for `hierarchical_rl.py`; now uses the server via `--base_url`/`--vlm_model`. Template skills only with `--mock`. |
| `train_hierarchical_rl.py` | Older end-to-end pipeline. `--mode propose_skills` needs `--vlm_base_url`, `--llava_checkpoint`, or `--mock_vlm`. |
| `llava_video_finetune.py`, `llava_video_dataset.py` | LoRA finetuning, **not working with a real model yet** (the training step passes `video_frames=` to the model and never gives the processor the video). Out of scope until zero-shot rulebooks prove too weak. |

`README_VIDEO_GENERATION.md` describes the older world-model video path; the
`generate_world_model_videos.py` script and `crafter_lite` checkpoint it names are
not in the repo.

## Workflow

```bash
# 1. Clips (laptop or Oscar; needs crafter + torch, e.g. the cpu image: make shell)
python VLM_Model/record_crafter_clips.py --num_clips 20 --policy ppo   # -> VLM_Model/clips/
# 2. Rulebook (Oscar GPU job; see oscar/README.md)
oscar/submit.sh -n vlm-rulebook -g 1 --gpu-type l40s -c 8 -m 64G -t 02:00:00 \
  --sif ~/reai/images/reai-vlm.sif -- bash oscar/vlm_job.sh \
  python VLM_Model/write_rulebook.py --clips VLM_Model/clips --name onevision
# 3. SCALAR with it
#    run.rulebook=rulebooks/vlm_onevision.md
```

Check a rulebook against the clips' `.json` sidecars and SCALAR's oracle recipes
before using it: does it say what tables, pickaxes and furnaces need?

## Tests

No GPU needed; they run against a stub OpenAI server:

```bash
python -m pytest -q VLM_Model/tests   # needs numpy, imageio[ffmpeg], pillow, openai, pytest (torch for one test)
```

## Pinning

`requirements-vlm.txt` has lower bounds only, because vLLM pins torch and
transformers itself. After the first image works on Oscar, freeze it and commit
the lock file:

```bash
docker run --rm --platform linux/amd64 reai-dev:oscar-<tag>-vlm pip freeze > requirements-vlm.lock.txt
```
