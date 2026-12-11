# m6_claude_mixed_s0

Source run: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/mixed/clips-600/seed-0`  
Git commit(s): unknown  
Slurm jobs: unknown  
Rulebook: `/oscar/scratch/rvossker/reai/runs/claude-rulebook-benchmark/mixed/clips-600/scalar_rulebook.md` (SHA-256 `fc0235ac5ab514fc8bf1c447817fc889e1c6dfb46e511a8381b7650a8236d2fd`), copied to `rulebook/scalar_rulebook.md`  
Archived: 2026-12-11T09:13:20

M6 native, Claude Sonnet 5.5 rulebook (mixed, 600 clips), seed 0

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 67.6% | 61.6% – 73.0% |
| deaths | 32.4% | 27.0% – 38.4% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 139.03 | |
| mean_interrupts | 0.68 | |
| crafter_score | 14.28 | |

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
| 8:make_stone_pickaxe(1) | 97.7% |
| 9:collect_wood(1) | 97.7% |
| 10:collect_stone(1) | 96.1% |
| 11:collect_coal(1) | 93.8% |
| 12:collect_iron(1) | 91.4% |
| 13:make_iron_pickaxe(1) | 81.2% |
| 14:collect_diamond(1) | 67.6% |

Deaths by cause (share of deaths): lava 0%, zombie 90%, skeleton 4%, starvation 0%, other 6%

Deaths by plan step: 7:collect_stone 4%, 8:make_stone_pickaxe 4%, 10:collect_stone 5%, 11:collect_coal 7%, 12:collect_iron 7%, 13:make_iron_pickaxe 31%, 14:collect_diamond 42%

Died during a survival interrupt: 57%

Ended on a step although its achievement was unlocked (share of episodes): 11:collect_coal 1%, 12:collect_iron 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3768 | 589824 |
| eat_cow | first_success | 0.0005 | 327680 |
| eat_cow | graduated | 0.3327 | 2359296 |
| sleep_and_wake_up | first_success | 0.375 | 65536 |
| sleep_and_wake_up | graduated | 0.433 | 131072 |
| collect_wood | first_success | 0.7746 | 65536 |
| collect_wood | graduated | 0.7984 | 131072 |
| place_table | first_success | 0.4 | 65536 |
| place_table | graduated | 0.9197 | 65536 |
| make_wood_pickaxe | first_success | 0.7667 | 65536 |
| make_wood_pickaxe | graduated | 0.628 | 131072 |
| collect_stone | first_success | 0.2927 | 65536 |
| collect_stone | graduated | 0.4052 | 393216 |
| place_furnace | first_success | 0.7121 | 65536 |
| place_furnace | graduated | 0.8102 | 65536 |
| make_stone_pickaxe | first_success | 0.0223 | 131072 |
| make_stone_pickaxe | graduated | 0.3422 | 2031616 |
| collect_coal | first_success | 0.0064 | 196608 |
| collect_coal | graduated | 0.3041 | 2097152 |
| collect_iron | first_success | 0.0746 | 131072 |
| collect_iron | graduated | 0.3101 | 2031616 |
| make_iron_pickaxe | first_success | 0.0026 | 458752 |
| make_iron_pickaxe | graduated | 0.3929 | 3538944 |
| collect_diamond | first_success | 0.0004 | 1179648 |
| collect_diamond | budget | 0.859 | 330039296 |

Run ended: `{"t": "2026-12-11T05:05:27", "event": "done", "goal_skill": "collect_diamond", "total_frames": 344391680}`
