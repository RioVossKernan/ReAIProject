# m3_skeleton5

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/skeleton5_20261203-151138`  
Git commit(s): 3de33f8, 1d8d196  
Slurm jobs: api:10021752, eval:10022472  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-03T16:42:56

M3: Claude Sonnet 5.5, Crafter rulebook, goal wood_pickaxe. First full run with the real LLM.

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 84.8% | 79.9% – 88.7% |
| deaths | 15.2% | 11.3% – 20.1% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 46.86 | |
| mean_interrupts | 0.12 | |
| crafter_score | 2.28 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 99.6% |
| 2:collect_wood(1) | 98.0% |
| 3:make_wood_pickaxe(1) | 84.8% |

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0021 | 196608 |
| collect_drink | graduated | 0.3346 | 458752 |
| eat_cow | first_success | 0.001 | 196608 |
| eat_cow | graduated | 0.3344 | 2424832 |
| sleep_until_wake_up | first_success | 0.3741 | 65536 |
| sleep_until_wake_up | graduated | 0.3651 | 65536 |
| collect_wood | first_success | 0.7724 | 65536 |
| collect_wood | graduated | 0.7963 | 131072 |
| place_table | first_success | 0.36 | 65536 |
| place_table | graduated | 0.8681 | 65536 |
| make_wood_pickaxe | first_success | 0.5926 | 65536 |
| make_wood_pickaxe | graduated | 0.9025 | 851968 |

Run ended: `{"t": "2026-12-03T15:28:57", "event": "done", "goal_skill": "make_wood_pickaxe", "total_frames": 4194304}`
