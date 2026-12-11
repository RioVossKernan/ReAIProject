# m6_claude_world_model_s0

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/world_model/clips-600/seed-0`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/world_model/clips-600/scalar_rulebook.md` (SHA-256 `2b187503cfde39f3cef3fa91f6e1422c417cc363b8f6905329c5cc6958c07c63`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:19

M6 native, Claude Sonnet 5.5 rulebook (world_model, 600 clips), seed 0

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 0.8% | 0.2% – 2.8% |
| deaths | 99.2% | 97.2% – 99.8% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 320.61 | |
| mean_interrupts | 1.32 | |
| crafter_score | 15.50 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> collect_stone(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 99.6% |
| 4:collect_stone(1) | 99.2% |
| 5:place_furnace(1) | 99.2% |
| 6:collect_wood(1) | 96.5% |
| 7:collect_stone(1) | 88.3% |
| 8:make_stone_pickaxe(1) | 86.3% |
| 9:collect_wood(1) | 84.4% |
| 10:collect_coal(1) | 77.3% |
| 11:collect_iron(1) | 74.6% |
| 12:collect_stone(1) | 7.8% |
| 13:make_iron_pickaxe(1) | 1.2% |
| 14:collect_diamond(1) | 0.8% |

Deaths by cause (share of deaths): lava 0%, zombie 49%, skeleton 6%, starvation 44%, other 1%

Deaths by plan step: 3:make_wood_pickaxe 0%, 4:collect_stone 0%, 6:collect_wood 3%, 7:collect_stone 8%, 8:make_stone_pickaxe 2%, 9:collect_wood 2%, 10:collect_coal 7%, 11:collect_iron 3%, 12:collect_stone 67%, 13:make_iron_pickaxe 7%, 14:collect_diamond 0%

Died during a survival interrupt: 75%

Ended on a step although its achievement was unlocked (share of episodes): 4:collect_stone 0%, 10:collect_coal 1%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3075 | 524288 |
| eat_plant | first_success | 0.0005 | 2818048 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_cow | first_success | 0.0004 | 1507328 |
| eat_cow | graduated | 0.3229 | 2818048 |
| sleep_and_wake_up | first_success | 0.3863 | 65536 |
| sleep_and_wake_up | graduated | 0.6061 | 131072 |
| collect_wood | first_success | 0.7654 | 65536 |
| collect_wood | graduated | 0.808 | 131072 |
| place_table | first_success | 0.3361 | 65536 |
| place_table | graduated | 0.8679 | 131072 |
| make_wood_pickaxe | first_success | 0.5 | 65536 |
| make_wood_pickaxe | graduated | 0.4671 | 131072 |
| collect_stone | first_success | 0.2143 | 65536 |
| collect_stone | graduated | 0.3955 | 458752 |
| place_furnace | first_success | 0.82 | 65536 |
| place_furnace | graduated | 0.8529 | 65536 |
| make_stone_pickaxe | first_success | 0.0769 | 65536 |
| make_stone_pickaxe | graduated | 0.3475 | 1048576 |
| collect_coal | first_success | 0.0017 | 196608 |
| collect_coal | graduated | 0.3212 | 1966080 |
| collect_iron | first_success | 0.0127 | 196608 |
| collect_iron | graduated | 0.3085 | 2359296 |
| make_iron_pickaxe | first_success | 0.0033 | 262144 |
| make_iron_pickaxe | graduated | 0.3026 | 5111808 |
| collect_diamond | first_success | 0.0005 | 3276800 |
| collect_diamond | budget | 0.5294 | 330039296 |

Run ended: `{"t": "2026-12-11T02:23:06", "event": "done", "goal_skill": "collect_diamond", "total_frames": 385613824}`
