# m6_claude_world_model_s1

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/world_model/clips-600/seed-1`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/world_model/clips-600/scalar_rulebook.md` (SHA-256 `2b187503cfde39f3cef3fa91f6e1422c417cc363b8f6905329c5cc6958c07c63`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:19

M6 native, Claude Sonnet 5.5 rulebook (world_model, 600 clips), seed 1

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 69.5% | 63.6% – 74.8% |
| deaths | 30.5% | 25.2% – 36.4% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 133.09 | |
| mean_interrupts | 0.58 | |
| crafter_score | 16.57 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 98.0% |
| 7:collect_stone(1) | 95.7% |
| 8:make_stone_pickaxe(1) | 94.1% |
| 9:collect_wood(1) | 91.8% |
| 10:collect_coal(1) | 89.8% |
| 11:collect_iron(1) | 86.7% |
| 12:make_iron_pickaxe(1) | 80.9% |
| 13:collect_diamond(1) | 69.5% |

Deaths by cause (share of deaths): lava 0%, zombie 94%, skeleton 1%, starvation 0%, other 5%

Deaths by plan step: 6:collect_wood 6%, 7:collect_stone 8%, 8:make_stone_pickaxe 5%, 9:collect_wood 8%, 10:collect_coal 6%, 11:collect_iron 10%, 12:make_iron_pickaxe 19%, 13:collect_diamond 37%

Died during a survival interrupt: 59%

Ended on a step although its achievement was unlocked (share of episodes): 10:collect_coal 0%, 11:collect_iron 1%, 13:collect_diamond 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0073 | 196608 |
| collect_drink | graduated | 0.3675 | 393216 |
| eat_cow | first_success | 0.0005 | 1835008 |
| eat_cow | graduated | 0.3548 | 3604480 |
| sleep_and_wake_up | first_success | 0.3564 | 65536 |
| sleep_and_wake_up | graduated | 0.4121 | 131072 |
| collect_wood | first_success | 0.7297 | 65536 |
| collect_wood | graduated | 0.8003 | 131072 |
| place_table | first_success | 0.3365 | 65536 |
| place_table | graduated | 0.924 | 65536 |
| make_wood_pickaxe | first_success | 0.5294 | 65536 |
| make_wood_pickaxe | graduated | 0.5497 | 131072 |
| collect_stone | first_success | 0.1081 | 65536 |
| collect_stone | graduated | 0.4156 | 458752 |
| place_furnace | first_success | 0.7647 | 65536 |
| place_furnace | graduated | 0.8768 | 65536 |
| make_stone_pickaxe | first_success | 0.2 | 65536 |
| make_stone_pickaxe | graduated | 0.3658 | 1507328 |
| collect_coal | first_success | 0.0049 | 196608 |
| collect_coal | graduated | 0.3171 | 1900544 |
| collect_iron | first_success | 0.0875 | 131072 |
| collect_iron | graduated | 0.3078 | 2228224 |
| make_iron_pickaxe | first_success | 0.0008 | 524288 |
| make_iron_pickaxe | graduated | 0.3013 | 7340032 |
| collect_diamond | first_success | 0.0008 | 2031616 |
| collect_diamond | graduated | 0.9018 | 254083072 |

Run ended: `{"t": "2026-12-11T00:39:10", "event": "done", "goal_skill": "collect_diamond", "total_frames": 272302080}`
