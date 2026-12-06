# Running SCALAR on a new rulebook (5 runs on OSCAR)

This guide launches 5 SCALAR runs with a new rulebook (for example one written by
`SCALAR_Rulebook_Generation/generate_scalar_rulebook.py`), archives them, and compares them
with the 5 control runs on the stand-in rulebook `rulebooks/crafter_paper.md`.

Each run is the full SCALAR loop with Claude Sonnet 5.5: it reads the rulebook, defines skills,
trains them with PPO up to `collect_diamond`, and then evaluates the agent on 256 episodes.

| | Per run | 5 runs |
|---|---|---|
| GPU time | about 1 h (1 GPU) | about 5 h if they run one at a time |
| Claude API | about 85 calls, about $1.10 | about $5.50 |

## 1. One-time setup on OSCAR

Skip this section if you have run SCALAR before.

1. Do the team setup in [`oscar/README.md`](../../oscar/README.md): SSH alias, repo checkout at `~/ReAIProject`, `oscar/setup_user.sh`.
2. On a login node, put your Anthropic API key in your private env file. Never put the key in the repo.
   ```bash
   echo 'export ANTHROPIC_API_KEY=<your key>' >> ~/.reai_oscar.env && chmod 600 ~/.reai_oscar.env
   ```
3. Create SCALAR's Python environment (JAX and the Anthropic SDK; no model weights needed):
   ```bash
   cd ~/ReAIProject && SCALAR/slurm/setup_oscar.sh --no-model
   ```

## 2. Add the rulebook to the repo

1. Write the rulebook to `SCALAR/rulebooks/vlm_<name>.md`. The generator does this by default.
2. **Give every rulebook its own file name, and never edit a rulebook after a run has used it.**
   Each run records the SHA-256 of the rulebook's text. When the run is archived, the rulebook is copied
   into the archive only if the file still has that hash. If you need a new version, save it under a new name,
   for example `vlm_clips_v2.md`.
3. Commit the rulebook (and the generator's `.json` next to it, which records how it was made) and push:
   ```bash
   git add SCALAR/rulebooks/vlm_<name>.* && git commit -m "SCALAR: add rulebook vlm_<name>" && git push
   ```
4. Add a row for it to the table in [`rulebooks/README.md`](../rulebooks/README.md): the file and where it came from.

## 3. Check that the code matches the control runs

The control runs used commit `1508de0`. A fair comparison needs the same SCALAR code, so on OSCAR:

```bash
cd ~/ReAIProject && git checkout main && git pull
git diff --stat 1508de0 HEAD -- SCALAR/scalar SCALAR/configs ':!SCALAR/scalar/tools'
```

- **No output:** the training and evaluation code is the same as the controls. Continue.
- **Any files listed:** the code has changed since the controls. Results are only comparable if the 5 control
  runs are redone on the current code (step 4 with `RB=rulebooks/crafter_paper.md`). Ask before launching.

## 4. Launch the 5 runs

On a login node, from the repo checkout. Set `TAG` to a short name for this rulebook (letters, digits, `_`, `-`);
it becomes part of the run folder and archive names.

```bash
cd ~/ReAIProject
TAG=vlmA                              # short name for this rulebook
RB=rulebooks/vlm_<name>.md            # path relative to SCALAR/
ls SCALAR/$RB                         # must exist, or every run fails at the start

for s in 0 1 2 3 4; do
  SCALAR/slurm/submit.sh api -n m6_${TAG}_s$s -t 24:00:00 -- \
    run.goal_key=diamond training.goal_extra_frames=3e8 run.seed=$s run.rulebook=$RB
done
squeue -u $USER
```

Keep these settings exactly as they are: they are the same as the control runs, apart from `run.rulebook`.
`api` mode uses Claude Sonnet 5.5 (`configs/anthropic.yaml`).

What happens next, without anything more from you:
- Each run gets its own folder, `/oscar/scratch/$USER/reai/runs/scalar/m6_<TAG>_s<seed>_<date>_<random>/`.
- When training finishes, the job submits an `eval` job (256 episodes) that writes `eval_seed123.json` into the run folder.
- If a job nears its time limit, it saves a checkpoint and resubmits itself.

The jobs may run one after another rather than together, depending on how many GPUs are free.

## 5. Check on the runs

```bash
squeue -u $USER                                               # queued (PD) or running (R)
tail -f /oscar/scratch/$USER/reai/runs/scalar/m6_${TAG}_s0_*/slurm-*.out   # progress of one run
```

A run is finished when `squeue` no longer lists its jobs and the run folder has an `eval_seed123.json`.
To see how every run ended:

```bash
for d in /oscar/scratch/$USER/reai/runs/scalar/m6_${TAG}_s*; do
  echo "$d"; ls $d/eval_*.json 2>/dev/null; tail -1 $d/logs/events.jsonl; echo
done
```

The last event is `exit` with `"stage": "done"` for a finished run. Other outcomes:

| Last event or exit code | Meaning | What to do |
|---|---|---|
| `"code": 2`, stage `stuck` | SCALAR could not continue; the reason is in `state.json` (`stuck_reason`) | Archive the run anyway (it is a result for this rulebook) and report the reason |
| `api mode needs ANTHROPIC_API_KEY` in `slurm-*.out` | The key is not in `~/.reai_oscar.env` | Do step 1.2, then resubmit with `SCALAR/slurm/submit.sh api --run-dir <run folder>` |
| `No such file` for the rulebook | Wrong `RB` path, or the rulebook was not pulled | Fix it and launch again (new folders) |
| Done, but no `eval_seed123.json` | The eval job failed | `SCALAR/slurm/submit.sh eval --run-dir <run folder>` |

## 6. Archive the results

Archiving copies each run's small files (configuration, logs, skill library, eval, the rulebook) into
`SCALAR/results/<name>/` on OSCAR and writes a `summary.md` for each. Run it once all 5 runs are finished:

```bash
cd ~/ReAIProject && source SCALAR/slurm/common.sh && scalar_activate && cd SCALAR
for s in 0 1 2 3 4; do
  d=$(ls -d $SCALAR_RUNS_ROOT/m6_${TAG}_s${s}_* | tail -1)
  python -m scalar.tools.archive_run "$d" m6_${TAG}_s$s --note "M6, rulebook $RB, seed $s (Sonnet 5.5)" > /dev/null \
    && echo "archived seed $s from $d"
done
```

- You should see `archived seed N from ...` for each of the 5 seeds.
- `WARNING: ... Not copied` means the rulebook file changed after the run used it (see step 2.2). The results still
  stand, but the archive does not hold the rulebook text.
- `exists; pass --force to replace it` means that seed was already archived (for example, the loop was run twice).
  The existing archive is kept, and nothing is lost.
- Scratch files are deleted after 30 days without use, so archive soon after the runs finish.

## 7. Check the output

One line per run, with diamond success, its 95% interval and deaths:

```bash
cd ~/ReAIProject/SCALAR
for s in 0 1 2 3 4; do
  echo "seed $s: $(grep -E '^\| (goal_success|deaths) ' results/m6_${TAG}_s$s/summary.md | tr -s ' ' | tr '\n' ' ')"
done
```

To read one run's full summary (rulebook and hash, eval table, plan, where episodes ended, death causes, training stages):

```bash
less results/m6_${TAG}_s0/summary.md
```

Check these before pushing:
- The summary's header names your rulebook (`Rulebook: rulebooks/vlm_<name>.md ...`), not `crafter_paper.md`.
- There is an `## Evaluation` section with 256 episodes. If it is missing, the eval did not run (see the table in step 5).
- The last line, `Run ended:`, shows `"event": "done"`. A `stuck` run is still a result, but say so when you report it.

## 8. Push the archives

```bash
cd ~/ReAIProject
git status --short SCALAR/results/                 # should list only the 5 new m6_<TAG>_s* folders
git add SCALAR/results/m6_${TAG}_s*
git commit -m "SCALAR: archive M6 runs on rulebook $TAG"
git push
```

- If `git push` is rejected because main moved on, run `git pull --rebase` and push again.
- If main doesn't accept direct pushes, push a branch and open a pull request:
  `git checkout -b results-${TAG} && git push -u origin results-${TAG}`.
- Check that the push landed: `git log origin/main --oneline -1` shows your commit (or, for a branch, open the
  pull request on GitHub), and the folders appear under `SCALAR/results/` on GitHub.
- Nothing large or secret is pushed: checkpoints, `llm_cache/` and your API key are never copied into archives.

## 9. Compare with the controls

The 5 control runs on `rulebooks/crafter_paper.md` (same code, settings and seeds):

| Seed | Archive | Diamond success (95% CI) |
|---|---|---|
| 0 | `results/m6_run4_diamond` | 80.5% (75.2–84.9) |
| 1 | `results/m6_seed1` | 1.6% (0.6–3.9) |
| 2 | `results/m6_seed2` | 0.8% (0.2–2.8) |
| 3 | `results/m6_seed3` | 71.9% (66.1–77.0) |
| 4 | `results/m6_seed4` | 68.8% (62.8–74.1) |
| | **mean** | **44.7%** (3 of 5 runs succeed) |

For the new rulebook, read `goal_success` and its interval from each `results/m6_<TAG>_s<seed>/summary.md`.
Report every run, the mean, and how many runs succeeded, not only the mean: results vary a lot between runs
(the controls range from 0.8% to 80.5%). Then add the 5 runs to the index in
[`results/README.md`](../results/README.md).

The interval in each row covers the 256 evaluation episodes of that run only. It does not cover the variation
between runs, which is why each rulebook gets 5 runs.

Useful things to compare besides success, all in each `summary.md` or the archived files:
- **The plan** (`Plan:` line): which skills the rulebook led to and in what order. The two failed control runs
  collected stone after iron, and almost no episodes got past that step.
- **Where episodes ended** (the `Plan step | Completed` table and `Deaths by plan step`).
- **What Claude had to correct**: `spec_revised` events in `logs/events.jsonl`, for example missing ingredients
  or wrong amounts. A rulebook that leaves out recipe quantities should cause more corrections.
- **Skills dropped or added**: in `logs/events.jsonl`, `prereqs_failed_dropping_skill` and
  `reward_codegen_failed_dropping_skill` mark skills dropped (often concepts the interface cannot express), and
  `proposal` marks skills Claude had to add because the rulebook didn't cover them.
