# m6_claude_real_s1

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/real/clips-600/seed-1`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/real/clips-600/scalar_rulebook.md` (SHA-256 `953279ac0372476c636e34a9bd68f30772c3bd4f82be0202d5ae3c5aa3c30689`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:19

M6 native, Claude Sonnet 5.5 rulebook (real, 600 clips), seed 1

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 67.6% | 61.6% – 73.0% |
| deaths | 32.4% | 27.0% – 38.4% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 141.50 | |
| mean_interrupts | 0.71 | |
| crafter_score | 15.95 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 100.0% |
| 7:collect_stone(1) | 98.0% |
| 8:make_stone_pickaxe(1) | 97.3% |
| 9:collect_wood(1) | 96.5% |
| 10:collect_stone(1) | 94.5% |
| 11:collect_coal(1) | 91.4% |
| 12:collect_iron(1) | 88.3% |
| 13:make_iron_pickaxe(1) | 81.6% |
| 14:collect_diamond(1) | 67.6% |

Deaths by cause (share of deaths): lava 0%, zombie 96%, skeleton 1%, starvation 0%, other 2%

Deaths by plan step: 7:collect_stone 6%, 8:make_stone_pickaxe 2%, 9:collect_wood 2%, 10:collect_stone 6%, 11:collect_coal 10%, 12:collect_iron 10%, 13:make_iron_pickaxe 20%, 14:collect_diamond 43%

Died during a survival interrupt: 49%

Ended on a step although its achievement was unlocked (share of episodes): 11:collect_coal 1%, 12:collect_iron 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0042 | 196608 |
| collect_drink | graduated | 0.3556 | 458752 |
| eat_cow | first_success | 0.0004 | 983040 |
| eat_cow | graduated | 0.3125 | 4259840 |
| sleep_and_wake_up | first_success | 0.3553 | 65536 |
| sleep_and_wake_up | graduated | 0.4146 | 131072 |
| collect_wood | first_success | 0.7257 | 65536 |
| collect_wood | graduated | 0.8086 | 131072 |
| place_table | first_success | 0.352 | 65536 |
| place_table | graduated | 0.9379 | 65536 |
| make_wood_pickaxe | first_success | 0.75 | 65536 |
| make_wood_pickaxe | graduated | 0.5304 | 131072 |
| collect_stone | first_success | 0.2727 | 65536 |
| collect_stone | graduated | 0.4283 | 458752 |
| place_furnace | first_success | 0.7941 | 65536 |
| place_furnace | graduated | 0.6935 | 131072 |
| make_stone_pickaxe | first_success | 0.0625 | 131072 |
| make_stone_pickaxe | graduated | 0.3152 | 1245184 |
| collect_coal | first_success | 0.0044 | 196608 |
| collect_coal | graduated | 0.3253 | 2162688 |
| collect_iron | first_success | 0.0086 | 131072 |
| collect_iron | graduated | 0.3061 | 2228224 |
| make_iron_pickaxe | first_success | 0.0013 | 786432 |
| make_iron_pickaxe | graduated | 0.3306 | 4521984 |
| collect_diamond | first_success | 0.0004 | 786432 |
| collect_diamond | budget | 0.8646 | 330039296 |

Run ended: `{"t": "2026-12-10T23:37:41", "event": "done", "goal_skill": "collect_diamond", "total_frames": 347078656}`
