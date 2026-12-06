# m6_run4_diamond

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_20261205-160342`  
Git commit(s): 1508de0  
Slurm jobs: api:10142112, eval:10143697  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-05T18:55:02

M6 run 4 (commit 1508de0), Claude Sonnet 5.5, goal diamond: eval 80.5% (206/256), 19.5% deaths (94% zombie). collect_diamond 88.5% training success, fresh_reach 0.83. First full success after the detour-check fix.

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 80.5% | 75.2% – 84.9% |
| deaths | 19.5% | 15.1% – 24.8% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 127.25 | |
| mean_interrupts | 0.45 | |
| crafter_score | 16.40 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 99.6% |
| 6:collect_wood(1) | 99.6% |
| 7:collect_stone(1) | 98.4% |
| 8:make_stone_pickaxe(1) | 98.0% |
| 9:collect_wood(1) | 98.0% |
| 10:collect_stone(1) | 97.3% |
| 11:collect_coal(1) | 96.5% |
| 12:collect_iron(1) | 94.9% |
| 13:make_iron_pickaxe(1) | 89.8% |
| 14:collect_diamond(1) | 80.5% |

Deaths by cause (share of deaths): lava 0%, zombie 94%, skeleton 2%, starvation 0%, other 4%

Deaths by plan step: 5:place_furnace 2%, 7:collect_stone 6%, 8:make_stone_pickaxe 2%, 10:collect_stone 4%, 11:collect_coal 4%, 12:collect_iron 8%, 13:make_iron_pickaxe 26%, 14:collect_diamond 48%

Died during a survival interrupt: 68%

Ended on a step although its achievement was unlocked (share of episodes): 5:place_furnace 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0019 | 131072 |
| collect_drink | graduated | 0.3157 | 458752 |
| eat_cow | first_success | 0.0004 | 3735552 |
| eat_cow | graduated | 0.3569 | 4784128 |
| sleep_until_wake_up | first_success | 0.375 | 65536 |
| sleep_until_wake_up | graduated | 0.4469 | 65536 |
| collect_wood | first_success | 0.7845 | 65536 |
| collect_wood | graduated | 0.8284 | 131072 |
| place_table | first_success | 0.3604 | 65536 |
| place_table | graduated | 0.8842 | 65536 |
| make_wood_pickaxe | first_success | 0.5926 | 65536 |
| make_wood_pickaxe | graduated | 0.4967 | 131072 |
| collect_stone | first_success | 0.1562 | 65536 |
| collect_stone | graduated | 0.31 | 393216 |
| place_furnace | first_success | 0.7667 | 65536 |
| place_furnace | graduated | 0.7823 | 131072 |
| make_stone_pickaxe | first_success | 0.125 | 65536 |
| make_stone_pickaxe | graduated | 0.3508 | 851968 |
| collect_coal | first_success | 0.0038 | 196608 |
| collect_coal | graduated | 0.3505 | 1966080 |
| collect_iron | first_success | 0.0594 | 131072 |
| collect_iron | graduated | 0.3325 | 1769472 |
| make_iron_pickaxe | first_success | 0.0065 | 196608 |
| make_iron_pickaxe | graduated | 0.308 | 3538944 |
| collect_diamond | first_success | 0.0009 | 851968 |
| collect_diamond | budget | 0.8845 | 330039296 |

Run ended: `{"t": "2026-12-05T17:04:20", "event": "done", "goal_skill": "collect_diamond", "total_frames": 344850432}`
