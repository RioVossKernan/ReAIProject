# VLM eval

Scores the VLM's per-clip notes against Crafter ground truth: wrong names (an entity that was not
on screen), non-Crafter words ("bottle", "dog"), and recall of salient things and inventory changes.

| Script | Does |
|---|---|
| `record_eval_clips.py` | records state-sampled clips; `private/` ground truth also lists what is on screen per frame |
| `describe_clips.py` | writes notes per clip (legend, strict prompt, sprite sheet, vote, verify) |
| `score_vlm.py` | scores notes files against a clip folder's `private/` |
| `run_variants.sh` | runs several prompt variants in one vLLM job on OSCAR |
| `make_sprite_sheet.py` | draws the labeled sprite sheets shown before the frames |

`../notes_to_summaries.py` turns notes into the clip summaries `generate_scalar_rulebook.py` reads.

## Clip sets in the clip store

100 clips each, stored with `python -m World_Model.clipstore ingest` (S3 + Neon). Export one with
`python -m World_Model.clipstore export --where "c.batch_id = '<batch_id>'" --out set.jsonl`.

| Set | Render | Batch ID | Used for |
|---|---|---|---|
| seed 0 | 64 px, scale 4 | `9b24382a-ec3b-40f8-a1e1-8b28c976da33` | first runs |
| seed 0 | 576 px | `c5f7cd26-0aa4-48c0-a7c1-d8a048433503` | tuning |
| seed 1 | 576 px | `5ec736f5-1dc8-4f4b-b313-9d946991fb2f` | held-out check (84% clean) |
| seed 2 | 576 px | `17f1efc2-ddf2-4034-a046-1158ed04061e` | held-out check (90% clean) |

These are evaluation clips: the store's split puts them in `train` (the split is per Crafter world,
and each set reuses a few worlds), so leave these batches out of any VLM fine-tuning data.

## Results

Best setup: Qwen3-VL-32B-FP8, 576 px clips, 30 frames, legend + strict prompt, the labeled sprite sheet
before the frames, 3 sampled notes merged by agreement, hedged lines dropped
(`run_variants.sh` variant `sprites-vote`, then `notes_to_summaries.py`).

| Clips | Clean | Wrong names / clip | Salient recall | Inventory changes mentioned |
|---|---|---|---|---|
| seed 1 (held out) | 84% | 0.17 | 70% | 89% |
| seed 2 (held out) | 90% | 0.10 | 59% | 87% |

Tried and dropped: a verify pass and voting without the sprite sheet (the errors were systematic, so
samples agreed on them); listing the inventory's fixed slot order in the prompt and on the sheet, and a
2x close-up of the inventory rows (both made the model recite slot names and invent items: seed 2
went from 0.10 to 0.23 and 0.45 wrong names per clip). Remaining errors: stone or wood tools read as
iron, zombies and skeletons swapped, path read as sand.
