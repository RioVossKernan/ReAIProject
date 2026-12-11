# m6_claude_world_model_s2

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/world_model/clips-600/seed-2`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/world_model/clips-600/scalar_rulebook.md` (SHA-256 `2b187503cfde39f3cef3fa91f6e1422c417cc363b8f6905329c5cc6958c07c63`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:20

M6 native, Claude Sonnet 5.5 rulebook (world_model, 600 clips), seed 2

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 74.6% | 68.9% – 79.6% |
| deaths | 25.4% | 20.4% – 31.1% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 134.11 | |
| mean_interrupts | 0.60 | |
| crafter_score | 15.62 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 100.0% |
| 7:collect_stone(1) | 100.0% |
| 8:make_stone_pickaxe(1) | 99.2% |
| 9:collect_wood(1) | 98.4% |
| 10:collect_coal(1) | 95.7% |
| 11:collect_iron(1) | 94.1% |
| 12:make_iron_pickaxe(1) | 86.7% |
| 13:collect_diamond(1) | 74.6% |

Deaths by cause (share of deaths): lava 0%, zombie 88%, skeleton 6%, starvation 0%, other 6%

Deaths by plan step: 8:make_stone_pickaxe 3%, 9:collect_wood 3%, 10:collect_coal 11%, 11:collect_iron 6%, 12:make_iron_pickaxe 29%, 13:collect_diamond 48%

Died during a survival interrupt: 60%

Ended on a step although its achievement was unlocked (share of episodes): 10:collect_coal 0%, 11:collect_iron 1%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3508 | 524288 |
| eat_cow | first_success | 0.0005 | 1179648 |
| eat_cow | graduated | 0.3329 | 2686976 |
| sleep_and_wake_up | first_success | 0.3881 | 65536 |
| sleep_and_wake_up | graduated | 0.4386 | 131072 |
| collect_wood | first_success | 0.779 | 65536 |
| collect_wood | graduated | 0.8043 | 131072 |
| place_table | first_success | 0.2595 | 65536 |
| place_table | graduated | 0.8568 | 131072 |
| make_wood_pickaxe | first_success | 0.6964 | 65536 |
| make_wood_pickaxe | graduated | 0.5163 | 131072 |
| collect_stone | first_success | 0.0588 | 65536 |
| collect_stone | graduated | 0.4709 | 524288 |
| place_furnace | first_success | 0.6644 | 65536 |
| place_furnace | graduated | 0.7224 | 131072 |
| make_stone_pickaxe | first_success | 0.25 | 65536 |
| make_stone_pickaxe | graduated | 0.3222 | 1441792 |
| collect_coal | first_success | 0.0065 | 131072 |
| collect_coal | graduated | 0.3087 | 2031616 |
| collect_iron | first_success | 0.009 | 196608 |
| collect_iron | graduated | 0.3226 | 2359296 |
| make_iron_pickaxe | first_success | 0.0008 | 524288 |
| make_iron_pickaxe | graduated | 0.3342 | 5767168 |
| collect_diamond | first_success | 0.0005 | 786432 |
| collect_diamond | graduated | 0.9001 | 159776768 |

Run ended: `{"t": "2026-12-11T03:30:52", "event": "done", "goal_skill": "collect_diamond", "total_frames": 176029696}`
