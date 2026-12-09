# VLM eval

Scores the VLM's per-clip notes against Crafter ground truth: wrong names (an entity that was not
on screen), non-Crafter words ("bottle", "dog"), and recall of salient things and inventory changes.

| Script | Does |
|---|---|
| `record_eval_clips.py` | records state-sampled clips; `private/` ground truth also lists what is on screen per frame |
| `record_agent_clips.py` | DreamerV3 agent episodes from reset, and with `--dreams` the same windows at 64 px plus the world model's dreams, with the same ground truth |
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
| seed 3, DreamerV3 acting | 576 px | `00190ce8-2668-4857-b45e-4723fd42d5d3` | sampled states, agent policy (88% clean) |
| seed 4, agent episodes | 576 px | `0d6be23e-54e8-484c-9d54-b8e63801159c` | agent play from reset (86% clean) |
| seed 4, same windows | 64 px, paired | `c5fa270c-eb8c-4876-b116-cffe077477ec` | real 64 px (57%) and the world model's dreams (38%), linked as pairs |
| seed 4, V2 agent episodes | 576 px | `168685c7-b3fc-4982-bd19-f5200559e830` | agent play from reset, world model V2 (trained at 144 px) acting |
| seed 4, V2 same windows | 144 px, paired | `402552ac-0fcb-4c67-8f30-6a1e6da246d7` | real 144 px (82%) and V2's dreams (43%), linked as pairs |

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

By clip type (100 clips each, same setup): sampled states with the agent acting 88% clean (0.19 wrong
names per clip); agent episodes at 576 px 86% (0.19; 92% of inventory changes mentioned); the same windows
at 64 px 57% (1.00); dreams of them 38% (1.13; 46% of inventory changes, and dreams invent some, e.g.
saplings appearing). In agent play, the dark speckled screen at night or while asleep gets called "an
underground area with coal".

World model V2 (DreamerV3 trained at 144 px, the size where every 16 px sprite survives; same game
score as V1) changes the 64 px rows above. Same seed, but V2's agent plays different windows:

| 100 clips each | V1, 64 px | V2, 144 px |
|---|---|---|
| real clips: clean / wrong names per clip / salient recall | 57% / 1.00 / 62% | 82% / 0.30 / 81% |
| dreams: clean / wrong names per clip / salient recall | 38% / 1.13 / 31% | 43% / 0.80 / 47% |
| dreams: inventory changes mentioned | 46% | 56% |

Real clips at 144 px come close to 576 px renders (86%). Dreams stay unreliable: their remaining
errors (skeletons and cows the real game doesn't have) are the world model drifting from the real
game, not the VLM misreading, so leave dreams out of rulebook input.
