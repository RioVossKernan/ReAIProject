# m6_claude_mixed_s2

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/mixed/clips-600/seed-2`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/mixed/clips-600/scalar_rulebook.md` (SHA-256 `fc0235ac5ab514fc8bf1c447817fc889e1c6dfb46e511a8381b7650a8236d2fd`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:20

M6 native, Claude Sonnet 5.5 rulebook (mixed, 600 clips), seed 2

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 74.6% | 68.9% – 79.6% |
| deaths | 25.4% | 20.4% – 31.1% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 137.03 | |
| mean_interrupts | 0.60 | |
| crafter_score | 16.11 | |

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
| 7:collect_stone(1) | 98.8% |
| 8:make_stone_pickaxe(1) | 98.4% |
| 9:collect_wood(1) | 98.0% |
| 10:collect_stone(1) | 98.0% |
| 11:collect_coal(1) | 96.5% |
| 12:collect_iron(1) | 93.8% |
| 13:make_iron_pickaxe(1) | 86.3% |
| 14:collect_diamond(1) | 74.6% |

Deaths by cause (share of deaths): lava 2%, zombie 89%, skeleton 5%, starvation 2%, other 3%

Deaths by plan step: 7:collect_stone 5%, 8:make_stone_pickaxe 2%, 9:collect_wood 2%, 11:collect_coal 6%, 12:collect_iron 11%, 13:make_iron_pickaxe 29%, 14:collect_diamond 46%

Died during a survival interrupt: 62%

Ended on a step although its achievement was unlocked (share of episodes): 11:collect_coal 0%, 14:collect_diamond 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3251 | 524288 |
| eat_cow | first_success | 0.0018 | 1507328 |
| eat_cow | graduated | 0.3245 | 2424832 |
| sleep_and_wake_up | first_success | 0.3881 | 65536 |
| sleep_and_wake_up | graduated | 0.4396 | 131072 |
| collect_wood | first_success | 0.7782 | 65536 |
| collect_wood | graduated | 0.8098 | 131072 |
| place_table | first_success | 0.3534 | 65536 |
| place_table | graduated | 0.9226 | 65536 |
| make_wood_pickaxe | first_success | 0.6087 | 65536 |
| make_wood_pickaxe | graduated | 0.4951 | 131072 |
| collect_stone | first_success | 0.3333 | 65536 |
| collect_stone | graduated | 0.4167 | 524288 |
| place_furnace | first_success | 0.6875 | 65536 |
| place_furnace | graduated | 0.7339 | 131072 |
| make_stone_pickaxe | first_success | 0.1667 | 65536 |
| make_stone_pickaxe | graduated | 0.3302 | 1769472 |
| collect_coal | first_success | 0.0163 | 131072 |
| collect_coal | graduated | 0.3046 | 1507328 |
| collect_iron | first_success | 0.0337 | 131072 |
| collect_iron | graduated | 0.3242 | 2293760 |
| make_iron_pickaxe | first_success | 0.0031 | 262144 |
| make_iron_pickaxe | graduated | 0.3442 | 3276800 |
| collect_diamond | first_success | 0.0007 | 524288 |
| collect_diamond | graduated | 0.9 | 218169344 |

Run ended: `{"t": "2026-12-11T08:15:13", "event": "done", "goal_skill": "collect_diamond", "total_frames": 231604224}`
