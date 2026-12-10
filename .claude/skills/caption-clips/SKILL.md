---
name: caption-clips
description: Caption Crafter gameplay clips with the VLM setup that scored 84-90% clean on held-out clips (Qwen3-VL-32B, 576 px, sprite sheet, 3-sample vote), score the notes against ground truth, and turn them into clip_summaries.json for the SCALAR rulebook generator. Use when asked to caption or describe clips, reproduce the VLM results, or make rulebook summaries.
---

# Caption Crafter clips (best VLM setup)

This setup scored 84% clean clips (0.17 wrong names per clip) on held-out seed 1, and 90% (0.10) on
seed 2. Every piece below matters: leaving one out drops the score a lot. Details and the
results of other setups: `VLM_Model/eval/README.md`.

| Piece | Why |
|---|---|
| Clips rendered at **576 px** (`--render_size=576 --scale=1`) | At 64 px each tile is 7 px, smaller than the 16 px sprites, so the model can't tell items apart (same clips: 57% clean at 64 px vs 86% at 576 px). Upscaling a 64 px clip does not help. |
| **Qwen/Qwen3-VL-32B-Instruct-FP8** on one H100 | Smaller models we tried (Qwen3-VL-8B, Qwen3-VL-30B-A3B, InternVL3.5-8B, MiniCPM-V-4.5) scored much worse. |
| `repetition_penalty` 1.1 | Without it the model loops. |
| `--frame_size 0`, 30 frames | Send frames at their recorded size. |
| `sprites-vote` variant | Legend + strict prompt, the labeled `sprite_sheet.png` shown before the frames, 3 samples at temperature 0.7 merged by an agreement call. |
| Hedged lines dropped | "possibly a torch", "resembles a skeleton" lines are mostly wrong. |

Captions from this setup are stored per clip in Neon (`clip_captions`, captioner
`qwen3-vl-32b-fp8/sprites-vote`); `python -m World_Model.clipstore caption-status` shows how
many clips of each source have one. To caption clips already in the clip store, use
`oscar/caption_clips.sh` (it skips captioned clips; `oscar/README.md`, "Captioning every
clip") and get rulebook summaries with `python -m World_Model.clipstore caption-export --out
clip_summaries.json --source policy_rollout --source sampled_state_rollout`. The steps below
are for new eval clips that need ground truth for scoring. The first 500 captions are also in
`VLM_Model/eval/captions/`.

Before running anything on OSCAR, show the user the exact command and wait for their OK.

## 1. Record clips at 576 px

Locally or on OSCAR, from the repo root, with a Python that has `crafter`:

```bash
python VLM_Model/eval/record_eval_clips.py --out=eval_clips_576_s1 --clips=100 --seed=1 \
    --render_size=576 --scale=1
```

This writes `eval_clips_576_s1/clips/*.mp4` (what the VLM sees) and `eval_clips_576_s1/private/`
(ground truth, never shown to the VLM). Seed 1 is the held-out set behind the 84%; use a new
seed for new clips.

The same clips are also in the clip store (S3 `reai-videos`, batch
`5ec736f5-1dc8-4f4b-b313-9d946991fb2f`); the batch IDs of the other sets are in
`VLM_Model/eval/README.md`. Re-recording is simpler when you also need `private/` for scoring.

## 2. Caption on OSCAR

Copy the clip folder to OSCAR scratch, then (setup of the vLLM image and torchcodec stub:
`oscar/README.md`, "Running the VLM"; download the model first with
`oscar/vlm_download.sh Qwen/Qwen3-VL-32B-Instruct-FP8`):

```bash
source oscar/env.sh
C=$REAI_SCRATCH/eval_clips_576_s1     # the copied clip folder
export REAI_BINDS=$HOME/reai/stubs/torchcodec:/usr/local/lib/python3.12/dist-packages/torchcodec,$C
RP='--override-generation-config {"repetition_penalty":1.1}'
oscar/submit.sh -n vlm-caption -p gpu-debug -g 1 --gpu-type h100 -c 8 -m 64G -t 1:00:00 \
  --sif ~/reai/images/reai-vlm.sif -- \
  env VLM_MODEL=Qwen/Qwen3-VL-32B-Instruct-FP8 VARIANTS=sprites-vote VLM_SERVE_ARGS="$RP" \
  bash oscar/vlm_job.sh bash VLM_Model/eval/run_variants.sh qwen3-32b-s1 $C/clips --frame_size 0
```

Set the `VLM_*` variables after `--` with `env` as shown: the container starts with
`--cleanenv`. 100 clips fit in the 1-hour `gpu-debug` limit. The notes land in the run directory as
`qwen3-32b-s1_sprites-vote.notes.json`.

## 3. Score against ground truth

```bash
python VLM_Model/eval/score_vlm.py --gt eval_clips_576_s1 --no_hedged \
    qwen3-32b-s1_sprites-vote.notes.json
```

Read the `+nohedge` row: "clean" is the share of clips with no wrong names. Expect about 84% on
seed 1. If it is far lower, check the clips are 576 px (`ffprobe` one) and the model name.

## 4. Make rulebook summaries

```bash
python -m VLM_Model.notes_to_summaries --out clip_summaries.json *_sprites-vote.notes.json
```

This drops hedged lines and writes `[{"id", "summary"}]`, the input of
`SCALAR_Rulebook_Generation/generate_scalar_rulebook.py --summaries`. The generator puts every
summary in one prompt, at about 175 tokens per clip: 150 clips fit its default 32k context;
more need a larger `VLM_MAX_MODEL_LEN`.

Use real-game clips at 576 px: agent play and sampled states. Leave out world-model dreams
(38% clean; they invent events the rulebook would turn into false rules) and 64 px clips.
