# m6_claude_real_s2

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/real/clips-600/seed-2`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/real/clips-600/scalar_rulebook.md` (SHA-256 `953279ac0372476c636e34a9bd68f30772c3bd4f82be0202d5ae3c5aa3c30689`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:19

M6 native, Claude Sonnet 5.5 rulebook (real, 600 clips), seed 2

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 67.6% | 61.6% – 73.0% |
| deaths | 32.4% | 27.0% – 38.4% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 145.10 | |
| mean_interrupts | 0.81 | |
| crafter_score | 19.30 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 99.6% |
| 7:collect_stone(1) | 98.0% |
| 8:make_stone_pickaxe(1) | 96.9% |
| 9:collect_wood(1) | 93.4% |
| 10:collect_stone(1) | 90.2% |
| 11:collect_coal(1) | 88.7% |
| 12:collect_iron(1) | 84.0% |
| 13:make_iron_pickaxe(1) | 76.6% |
| 14:collect_diamond(1) | 67.6% |

Deaths by cause (share of deaths): lava 0%, zombie 94%, skeleton 0%, starvation 1%, other 5%

Deaths by plan step: 6:collect_wood 1%, 7:collect_stone 5%, 8:make_stone_pickaxe 4%, 9:collect_wood 11%, 10:collect_stone 10%, 11:collect_coal 5%, 12:collect_iron 14%, 13:make_iron_pickaxe 23%, 14:collect_diamond 28%

Died during a survival interrupt: 69%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.004 | 131072 |
| collect_drink | graduated | 0.3611 | 655360 |
| eat_cow | first_success | 0.0004 | 458752 |
| eat_cow | graduated | 0.3435 | 2097152 |
| sleep_and_wake_up | first_success | 0.3866 | 65536 |
| sleep_and_wake_up | graduated | 0.4461 | 131072 |
| collect_wood | first_success | 0.7778 | 65536 |
| collect_wood | graduated | 0.803 | 131072 |
| place_table | first_success | 0.4 | 65536 |
| place_table | graduated | 0.8641 | 131072 |
| make_wood_pickaxe | first_success | 0.6792 | 65536 |
| make_wood_pickaxe | graduated | 0.5482 | 131072 |
| collect_stone | first_success | 0.0465 | 65536 |
| collect_stone | graduated | 0.3675 | 524288 |
| place_furnace | first_success | 0.7593 | 65536 |
| place_furnace | graduated | 0.7594 | 131072 |
| make_stone_pickaxe | first_success | 0.1176 | 65536 |
| make_stone_pickaxe | graduated | 0.341 | 2359296 |
| collect_coal | first_success | 0.011 | 131072 |
| collect_coal | graduated | 0.3235 | 1703936 |
| collect_iron | first_success | 0.0234 | 131072 |
| collect_iron | graduated | 0.3192 | 2490368 |
| make_iron_pickaxe | first_success | 0.0011 | 458752 |
| make_iron_pickaxe | graduated | 0.3437 | 5373952 |
| collect_diamond | first_success | 0.0007 | 524288 |
| collect_diamond | budget | 0.8386 | 330039296 |

Run ended: `{"t": "2026-12-10T21:07:46", "event": "done", "goal_skill": "collect_diamond", "total_frames": 346619904}`
