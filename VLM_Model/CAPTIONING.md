# Captioning every clip in the clip store

A VLM watches each clip in the clip store and writes short notes about what
happens in it (a caption). The notes are saved in Neon, one per clip, and
exported as the text summaries the rulebook writer reads
(`SCALAR_Rulebook_Generation/generate_scalar_rulebook.py`).

One command on Oscar captions every clip that doesn't have a caption yet:

```bash
oscar/caption_clips.sh
```

Run it again whenever new clips are uploaded: clips that already have a caption
are skipped.

## The pipeline

```
 Neon (clips, clip_captions)   S3 reai-videos (MP4s)
        │  which clips have no caption?   │
        ▼                                 ▼
 1. prepare  (CPU job, dev image) ── downloads them in shards of 100 ──► <run dir>/shards/000/<clip_id>.mp4
        │                                                                 <run dir>/shards/001/...
        ▼
 2. caption  (one GPU job per shard, vLLM image)
        vLLM serves Qwen3-VL-32B-FP8; describe_clips.py writes ──────► <run dir>/shards/000.notes.json
        │   (VLM answers cached in $CAPTION_CACHE)
        ▼
 3. store    (CPU job, starts when every caption job has ended)
        checks each notes file was made with the right setup, saves one row per clip ──► Neon clip_captions
```

`oscar/caption_clips.sh` runs on a login node. It submits step 1 and waits for
it (a few minutes), then submits all the step 2 jobs and the step 3 job and
returns. Slurm runs the rest: up to 4 caption jobs at once on `gpu-debug`, the
others queue, and the store job starts after the last one ends, whether it
succeeded or not.

| Step | Code | Runs in |
|---|---|---|
| prepare | `python -m World_Model.clipstore caption-prepare` → `World_Model/clipstore/captions.py:prepare` | `reai-dev.sif` (has the database and S3 clients) |
| caption | `oscar/vlm_job.sh` + `VLM_Model/eval/describe_clips.py` | `reai-vlm.sif` (vLLM) |
| store | `python -m World_Model.clipstore caption-store` → `captions.py:store` | `reai-dev.sif` |

## Where everything is

| What | Where |
|---|---|
| Videos | S3 `reai-videos`, `clips/v1/<source>/<batch>/<clip_id>.mp4` (unchanged) |
| Clip index | Neon `clips` (unchanged) |
| Captions | Neon `clip_captions`: one row per clip and captioning setup |
| A run's shards, notes and logs | `/oscar/scratch/$USER/reai/runs/caption-prepare_<time>_<id>/` (the prepare job's run dir) |
| Each caption job's `slurm-*.out` and `vllm.log` | `/oscar/scratch/$USER/reai/runs/caption-NNN_<time>_<id>/` |
| VLM answer cache | `$CAPTION_CACHE`, default `/oscar/scratch/$USER/reai/captions/cache` |
| Rulebook summaries | wherever `caption-export --out` writes them |

Scratch files are deleted after 30 days without access. Nothing there needs to
be kept once the store job has run: the captions are in Neon.

`clip_captions` columns: `clip_id` (the clip, same ID as in `clips` and S3),
`captioner` (the setup's name), `notes` (the VLM's notes), `samples` (the three
drafts the vote merged), `settings` (model, frames and prompt flags from the
notes file), `source_run` (the notes file), `created_at`. The primary key is
`(clip_id, captioner)`.

## The captioning setup

Every clip is captioned the same way, the setup that scored best on held-out
clips (84–90% of clips with no wrong names; see `.claude/skills/caption-clips`):

| Piece | Value |
|---|---|
| Model | `Qwen/Qwen3-VL-32B-Instruct-FP8`, served by vLLM on one H100 |
| Frames | all 30 frames of the clip, at their recorded size (576 px) |
| Prompt | object legend + "strict" instruction (only what is clearly visible) |
| Sprite sheet | `VLM_Model/eval/sprite_sheet.png`, labeled pictures of every object, shown before the frames |
| Vote | 3 drafts at temperature 0.7, then a call that keeps what at least 2 agree on |
| Repetition penalty | 1.1 |

In the database this setup is the captioner `qwen3-vl-32b-fp8/sprites-vote`.
It is defined in two places that must agree: `CAPTIONER` and `SETUP` in
`World_Model/clipstore/captions.py`, and the `describe_clips.py` flags in
`oscar/caption_clips.sh`. `caption-store` checks every notes file against
`SETUP` and refuses one made any other way, so a mismatch fails loudly instead
of mixing setups.

Every source gets the same setup, including dreams and probes. Their captions
are less reliable: real 64 px clips scored 57% and dreams 38% in the team's
eval. Choose which sources go into a rulebook at export time (below).

## How skipping works

- **A clip needs a caption** if `clip_captions` has no row for it with this
  captioner. `caption-prepare` downloads only those clips.
- **A clip keeps its first caption.** Rows are inserted with `on conflict do
  nothing`, so storing the same notes again changes nothing.
- **Don't start a second run before the first one's store job has finished.**
  Until then its clips still count as uncaptioned, and the second run would
  caption them again (no harm to the data, but GPU time wasted).
- **Changing the setup** (another model or prompt) means a new `CAPTIONER`
  name. Clips are then uncaptioned for the new name and get captioned again;
  the old captions stay under the old name.

## Failures and reruns

| What happens | Result | What to do |
|---|---|---|
| A clip can't be read or its VLM call fails | `--keep_going`: that clip is left out of the notes, the rest are kept, the job exits 1 | Rerun the driver; the clip is still uncaptioned |
| A caption job runs out of time | No notes file for that shard; answers already received are in the cache | Rerun the driver; the shard's clips come back, and cached answers cost no GPU time |
| vLLM fails to start | The job fails; see `vllm.log` in its run dir | Fix the cause (weights, image, GPU), rerun |
| The prepare job fails | The driver stops, nothing else is submitted | See the prepare run dir's `slurm-*.out` |
| The store job fails | Captions not saved; notes files are still in the shards | `caption-store <prepare run dir>/shards` from the dev image |

The cache key is the exact request (model, prompt, frames, settings), so a
cached answer is only reused for the same clip and setup.

## Running it

One-time setup on Oscar (see `oscar/README.md`, "Running the VLM"): the vLLM
image at `~/reai/images/reai-vlm.sif`, the torchcodec stub in
`~/reai/stubs/torchcodec`, the model weights (`oscar/vlm_download.sh
Qwen/Qwen3-VL-32B-Instruct-FP8`, ~35 GB), and the clip store credentials in
`~/.reai.env` (or `$REAI_ENV_FILE`). Then, from the repo checkout on a login node:

```bash
oscar/caption_clips.sh --limit 40                       # pilot: one shard of 40 clips
oscar/caption_clips.sh                                  # every clip still uncaptioned
oscar/caption_clips.sh --source policy_rollout          # only some sources (repeatable)
squeue -u $USER                                         # the jobs
```

Before the full run, use the pilot to size the shards: read the time per clip
from a caption job's `slurm-*.out` and set `CAPTION_SHARD` so a job ends well
within `CAPTION_TIME` (1 hour on `gpu-debug`). Other settings
(`oscar/caption_clips.sh --help`): `CAPTION_PARTITION`, `CAPTION_GPU_TYPE`,
`CAPTION_CPUS`, `CAPTION_MEM`, `CAPTION_CACHE`. The defaults fit `gpu-debug`'s
per-user limit of 4 GPUs, 8 CPUs and 96 GB with 4 jobs at once.

Check progress from any machine with the credentials (your laptop with the
repo's `.env`, or the dev image on Oscar):

```bash
python -m World_Model.clipstore caption-status
#   policy_rollout     100 / 1488   captioned, 1388 pending
#   ...
```

The store job's log ends with the same table.

## Using the captions

```bash
# Summaries of the real 576 px clips, the rulebook input
python -m World_Model.clipstore caption-export --out clip_summaries.json \
    --source policy_rollout --source sampled_state_rollout
python SCALAR_Rulebook_Generation/generate_scalar_rulebook.py --summaries clip_summaries.json
```

`caption-export` writes `[{"id": <clip_id>, "summary": <notes>}]`, dropping
lines where the VLM hedges ("possibly a torch", "looks like a skeleton"), which
are mostly wrong (`VLM_Model/notes_to_summaries.py:drop_hedged`). Clips whose
notes are empty after that are left out.

The rulebook writer puts every summary in one prompt. Its default model
(`Qwen/Qwen3-14B-AWQ`, 32k context) fits about 130 summaries; pass a subset of
the file, or a model with a longer context.

## Captions made before the clip store

`VLM_Model/eval/captions/*.notes.json` (500 clips, same setup) name clips by
recording name instead of `clip_id`. They were stored with the batch they were
ingested as, which maps each name to its `clip_id`:

```bash
python -m World_Model.clipstore caption-store VLM_Model/eval/captions/seed1_states.notes.json \
    --batch 5ec736f5-1dc8-4f4b-b313-9d946991fb2f
```

The batch IDs are in `VLM_Model/eval/captions/README.md`.

## Tests

```bash
python -m pytest -q World_Model/tests/test_clipstore.py   # S3 mocked; caption tests use a fake database
CLIPSTORE_TEST_DB=1 python -m pytest -q World_Model/tests/test_clipstore.py -k neon
```

The second command also runs the caption queries against Neon. It writes test
batches to the real tables and deletes them afterwards.

## Status (2026-12-09)

- The 500 captions above are imported: 500 of 4,063 clips are captioned.
- Tested locally: unit tests, the live Neon test, and `describe_clips.py
  --keep_going` against a stub server. Exporting the 500 imported captions
  reproduces `VLM_Model/eval/captions/clip_summaries.json` exactly.
- Not yet run on Oscar: the pilot and the full run are next.
