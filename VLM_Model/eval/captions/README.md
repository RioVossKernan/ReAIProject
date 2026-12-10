# Captions from the best VLM setup

Notes from Qwen3-VL-32B-FP8 with the `sprites-vote` setup (see `.claude/skills/caption-clips/SKILL.md`)
on 500 real-game clips at 576 px. The videos are in the clip store (S3 `reai-videos`); a note's
clip id is the clip's `local_name` (`clips/<id>`) in its batch.

| File | Clips | Clip store batch | Clean |
|---|---|---|---|
| `seed0_states.notes.json` | sampled states, random actions (tuning set) | `c5f7cd26-0aa4-48c0-a7c1-d8a048433503` | 94% |
| `seed1_states.notes.json` | sampled states, random actions | `5ec736f5-1dc8-4f4b-b313-9d946991fb2f` | 84% |
| `seed2_states.notes.json` | sampled states, random actions | `17f1efc2-ddf2-4034-a046-1158ed04061e` | 90% |
| `seed3_states_dreamer.notes.json` | sampled states, DreamerV3 acting | `00190ce8-2668-4857-b45e-4723fd42d5d3` | 88% |
| `seed4_agent.notes.json` | DreamerV3 agent episodes from reset | `0d6be23e-54e8-484c-9d54-b8e63801159c` | 86% |

"Clean" is the share of clips with no wrong names, after hedged lines are dropped (`score_vlm.py --no_hedged`).

`clip_summaries.json` is all 500, hedged lines dropped, made with
`python -m VLM_Model.notes_to_summaries --out clip_summaries.json *.notes.json`. It is the
`--summaries` input of `SCALAR_Rulebook_Generation/generate_scalar_rulebook.py`. All 500 are about
87k tokens, more than the generator's default 32k context: use a subset (about 150 clips fit) or
a larger `VLM_MAX_MODEL_LEN`.

Known errors left in: stone or wood tools read as iron, zombies and skeletons swapped, path read as
sand, and in agent play the dark screen at night or asleep called "an underground area with coal".

These 500 captions are also in the clip store's `clip_captions` table (stored with
`python -m World_Model.clipstore caption-store <file> --batch <batch id>`), along with captions
of every other clip made by `oscar/caption_clips.sh`. For summaries of any set of stored clips:
`python -m World_Model.clipstore caption-export --out clip_summaries.json [--source ...]`.
