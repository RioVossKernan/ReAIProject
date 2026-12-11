# m6_claude_mixed_s1

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/mixed/clips-600/seed-1`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/mixed/clips-600/scalar_rulebook.md` (SHA-256 `fc0235ac5ab514fc8bf1c447817fc889e1c6dfb46e511a8381b7650a8236d2fd`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:20

M6 native, Claude Sonnet 5.5 rulebook (mixed, 600 clips), seed 1

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 2.3% | 1.1% – 5.0% |
| deaths | 97.7% | 95.0% – 98.9% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 309.14 | |
| mean_interrupts | 1.40 | |
| crafter_score | 17.51 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> collect_stone(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 99.6% |
| 4:collect_stone(1) | 99.6% |
| 5:place_furnace(1) | 99.6% |
| 6:collect_wood(1) | 97.3% |
| 7:collect_stone(1) | 91.8% |
| 8:make_stone_pickaxe(1) | 90.6% |
| 9:collect_wood(1) | 87.9% |
| 10:collect_coal(1) | 81.2% |
| 11:collect_iron(1) | 76.2% |
| 12:collect_stone(1) | 9.0% |
| 13:make_iron_pickaxe(1) | 3.9% |
| 14:collect_diamond(1) | 2.3% |

Deaths by cause (share of deaths): lava 0%, zombie 51%, skeleton 6%, starvation 41%, other 1%

Deaths by plan step: 3:make_wood_pickaxe 0%, 6:collect_wood 2%, 7:collect_stone 6%, 8:make_stone_pickaxe 1%, 9:collect_wood 3%, 10:collect_coal 7%, 11:collect_iron 5%, 12:collect_stone 69%, 13:make_iron_pickaxe 5%, 14:collect_diamond 2%

Died during a survival interrupt: 78%

Ended on a step although its achievement was unlocked (share of episodes): 10:collect_coal 2%, 11:collect_iron 1%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0072 | 196608 |
| collect_drink | graduated | 0.3314 | 393216 |
| eat_cow | first_success | 0.0005 | 1769472 |
| eat_cow | graduated | 0.4011 | 3735552 |
| sleep_and_wake_up | first_success | 0.3564 | 65536 |
| sleep_and_wake_up | graduated | 0.4159 | 131072 |
| collect_wood | first_success | 0.7296 | 65536 |
| collect_wood | graduated | 0.7959 | 131072 |
| place_table | first_success | 0.3524 | 65536 |
| place_table | graduated | 0.8836 | 65536 |
| make_wood_pickaxe | first_success | 0.6364 | 65536 |
| make_wood_pickaxe | graduated | 0.5768 | 131072 |
| collect_stone | first_success | 0.0909 | 65536 |
| collect_stone | graduated | 0.3149 | 393216 |
| place_furnace | first_success | 0.8485 | 65536 |
| place_furnace | graduated | 0.818 | 131072 |
| make_stone_pickaxe | first_success | 0.0328 | 131072 |
| make_stone_pickaxe | graduated | 0.3232 | 1179648 |
| collect_coal | first_success | 0.0059 | 196608 |
| collect_coal | graduated | 0.3346 | 1900544 |
| collect_iron | first_success | 0.3333 | 65536 |
| collect_iron | graduated | 0.3239 | 1966080 |
| make_iron_pickaxe | first_success | 0.0017 | 327680 |
| make_iron_pickaxe | graduated | 0.3335 | 5898240 |
| collect_diamond | first_success | 0.0005 | 3407872 |
| collect_diamond | budget | 0.6383 | 330039296 |

Run ended: `{"t": "2026-12-11T06:43:08", "event": "done", "goal_skill": "collect_diamond", "total_frames": 346750976}`
