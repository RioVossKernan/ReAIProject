# m6_claude_real_s0

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/real/clips-600/seed-0`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/real/clips-600/scalar_rulebook.md` (SHA-256 `953279ac0372476c636e34a9bd68f30772c3bd4f82be0202d5ae3c5aa3c30689`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:19

M6 native, Claude Sonnet 5.5 rulebook (real, 600 clips), seed 0

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 68.4% | 62.4% – 73.7% |
| deaths | 32.0% | 26.6% – 38.0% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 148.25 | |
| mean_interrupts | 0.84 | |
| crafter_score | 18.04 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 99.6% |
| 5:place_furnace(1) | 99.2% |
| 6:collect_wood(1) | 97.7% |
| 7:collect_stone(1) | 94.5% |
| 8:make_stone_pickaxe(1) | 93.8% |
| 9:collect_wood(1) | 93.8% |
| 10:collect_stone(1) | 91.8% |
| 11:collect_coal(1) | 87.1% |
| 12:collect_iron(1) | 83.6% |
| 13:make_iron_pickaxe(1) | 78.1% |
| 14:collect_diamond(1) | 68.4% |

Deaths by cause (share of deaths): lava 0%, zombie 96%, skeleton 2%, starvation 0%, other 1%

Deaths by plan step: 4:collect_stone 1%, 5:place_furnace 1%, 6:collect_wood 5%, 7:collect_stone 10%, 8:make_stone_pickaxe 2%, 10:collect_stone 6%, 11:collect_coal 15%, 12:collect_iron 11%, 13:make_iron_pickaxe 17%, 14:collect_diamond 32%

Died during a survival interrupt: 56%

Ended on a step although its achievement was unlocked (share of episodes): 5:place_furnace 0%, 11:collect_coal 0%, 12:collect_iron 1%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3739 | 589824 |
| eat_cow | first_success | 0.0005 | 327680 |
| eat_cow | graduated | 0.3498 | 2490368 |
| sleep_and_wake_up | first_success | 0.3737 | 65536 |
| sleep_and_wake_up | graduated | 0.4158 | 131072 |
| collect_wood | first_success | 0.7746 | 65536 |
| collect_wood | graduated | 0.7981 | 131072 |
| place_table | first_success | 0.3778 | 65536 |
| place_table | graduated | 0.941 | 65536 |
| make_wood_pickaxe | first_success | 0.7857 | 65536 |
| make_wood_pickaxe | graduated | 0.6235 | 131072 |
| collect_stone | first_success | 0.1154 | 65536 |
| collect_stone | graduated | 0.4466 | 458752 |
| place_furnace | first_success | 0.8373 | 65536 |
| place_furnace | graduated | 0.6637 | 131072 |
| make_stone_pickaxe | first_success | 0.0667 | 65536 |
| make_stone_pickaxe | graduated | 0.3058 | 1900544 |
| collect_coal | first_success | 0.0145 | 131072 |
| collect_coal | graduated | 0.3236 | 2031616 |
| collect_iron | first_success | 0.0375 | 131072 |
| collect_iron | graduated | 0.3253 | 2424832 |
| make_iron_pickaxe | first_success | 0.0006 | 589824 |
| make_iron_pickaxe | graduated | 0.3061 | 3211264 |
| collect_diamond | first_success | 0.0007 | 1769472 |
| collect_diamond | budget | 0.8452 | 330039296 |

Run ended: `{"t": "2026-12-10T18:37:18", "event": "done", "goal_skill": "collect_diamond", "total_frames": 344588288}`
