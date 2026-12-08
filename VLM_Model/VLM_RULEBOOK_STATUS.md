# VLM rulebook: status (2026-12-08)

## Bottom line

**Need better clips -> better captions -> better rulebook.**

The rulebook generated from the current captions is not usable in SCALAR. It has no
furnace, iron, or diamond steps, so the planner has no route to a diamond. It also
invents game content (axe, armor, healing items) and gets crafting wrong.

## What is done

| Stage | Result |
|---|---|
| Clip recording | 52 policy clips, 114 dream clips, 200 older compressed clips, 4 lossless 576px clips. All in the S3/Neon clip store. 400 state-sampled clips (random policy, 256px) exist on Oscar only, not yet in S3. |
| State-sampled coverage | 400 clips: 47 start at the diamond stage, 42 at iron tools, 72 at furnace. Policy clips never reach these stages. |
| Captioning | LLaVA-OneVision-7B on 200 state clips, 16 frames at 256px. All 200 captioned, no skips. |
| Caption scoring | Scored on 85 clips only (see caveats). 22% clean, 1.46 errors per clip, 1.04 invented non-Crafter words per clip, 8% salient recall, 17% event recall. |
| Rulebook (20 clips) | Qwen3-14B-AWQ over a 20-clip subset (10 iron/diamond-stage clips, 10 spread across the rest). 22 rules (14 observed, 8 inferred), 4 open questions. Quality is poor (see Bottom line). |
| Qwen3.8-27B-FP8 | Weights downloaded. Captioning run not yet completed. |

## Earlier rulebooks (all on Oscar, not pushed)

- 1.7B, 20 clips of the 52 policy clips: 26 rules, weak.
- 14B, 20 clips of the 52 policy clips: 21 rules, better wording, still no iron/diamond steps.

## Caveats

- **Scoring covers 85 of 200 clips.** The eval recorder (`record_eval_clips.py`) with the same seed reproduced only 85 of the 200 clips (the other 115 had different actions), so only those 85 have valid ground truth. The 85 may not be a random sample.
- **Baseline is one model and one setting.** LLaVA-OneVision-7B at 256px with 16 frames. Your coworker's table (Qwen3-32B at 576px with sprite sheet and vote) is not directly comparable.
- **Rulebook sample size.** 20 clips is a small subset, chosen partly for iron/diamond stages. Chosen with ground-truth stage labels, which the rulebook step itself never sees.

## Next steps

1. **Better clips.** Upload the 400 state-sampled clips to the clip store. Re-record with the 576px renderer (`clip-resolution` branch, not yet pushed) so sprites are legible.
2. **Better captions.** Re-run captioning with Qwen3.8-27B-FP8 (needs `VLM_SERVE_ARGS="--max-num-seqs 64"`, since its hybrid architecture caps concurrent sequences). Score on the same clips.
3. **Better rulebook.** Caption all clips, convert with `notes_to_summaries.py`, and generate the rulebook. The full set won't fit the 32k context in one prompt, so a grouped-merge step is needed (not written yet).
4. Only then run SCALAR on the new rulebook, using the five-seed protocol in `SCALAR/docs/rulebook_runs.md`.

## Code not yet pushed

- `World_Model/clip_io.py`: lossless `libx264rgb` writer and 576px rendering (`clip-resolution` branch).
- `VLM_Model/write_rulebook.py`: save notes before the merge; `--no_merge` flag.
- `VLM_Model/eval/describe_clips.py`: skip clips that fail and keep the run going.
