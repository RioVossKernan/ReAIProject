# m6_vlm_real128_s1

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_vlm_real128_s1_20261208-141249_qUt9`  
Git commit(s): a79a2fb  
Slurm jobs: api:10294536, eval:10312192  
Rulebook: `rulebooks/vlm_real_frames128.md` (SHA-256 `74ba992e496e0970f328e990ddb1d1c35bfba2fe6d081bcb8e6fa25807f4ae92`), copied to `rulebook/vlm_real_frames128.md`  
Archived: 2026-12-08T19:38:25

M6, rulebook rulebooks/vlm_real_frames128.md, seed 1 (Sonnet 5.5)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 71.1% | 65.3% – 76.3% |
| deaths | 28.9% | 23.7% – 34.7% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 160.35 | |
| mean_interrupts | 0.88 | |
| crafter_score | 16.03 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 98.0% |
| 7:collect_stone(1) | 96.1% |
| 8:make_stone_pickaxe(1) | 94.5% |
| 9:collect_wood(1) | 91.4% |
| 10:collect_stone(1) | 90.6% |
| 11:collect_coal(1) | 89.8% |
| 12:collect_iron(1) | 87.9% |
| 13:make_iron_pickaxe(1) | 79.7% |
| 14:collect_diamond(1) | 71.1% |

Deaths by cause (share of deaths): lava 0%, zombie 88%, skeleton 3%, starvation 1%, other 8%

Deaths by plan step: 6:collect_wood 7%, 7:collect_stone 7%, 8:make_stone_pickaxe 5%, 9:collect_wood 11%, 10:collect_stone 3%, 11:collect_coal 3%, 12:collect_iron 7%, 13:make_iron_pickaxe 28%, 14:collect_diamond 30%

Died during a survival interrupt: 55%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0042 | 196608 |
| collect_drink | graduated | 0.3494 | 458752 |
| eat_cow | first_success | 0.0004 | 3211264 |
| eat_cow | graduated | 0.3374 | 4587520 |
| sleep_and_wake_up | first_success | 0.3553 | 65536 |
| sleep_and_wake_up | graduated | 0.4119 | 131072 |
| collect_wood | first_success | 0.7311 | 65536 |
| collect_wood | graduated | 0.7934 | 131072 |
| place_table | first_success | 0.3388 | 65536 |
| place_table | graduated | 0.9383 | 65536 |
| make_wood_pickaxe | first_success | 0.6786 | 65536 |
| make_wood_pickaxe | graduated | 0.5843 | 131072 |
| collect_stone | first_success | 0.1852 | 65536 |
| collect_stone | graduated | 0.3553 | 393216 |
| place_furnace | first_success | 0.6047 | 65536 |
| place_furnace | graduated | 0.6702 | 131072 |
| make_stone_pickaxe | first_success | 0.0471 | 131072 |
| make_stone_pickaxe | graduated | 0.3371 | 851968 |
| collect_coal | first_success | 0.0047 | 131072 |
| collect_coal | graduated | 0.3374 | 2359296 |
| collect_iron | first_success | 0.0102 | 131072 |
| collect_iron | graduated | 0.3121 | 2031616 |
| make_iron_pickaxe | first_success | 0.0006 | 655360 |
| make_iron_pickaxe | graduated | 0.3287 | 3407872 |
| collect_diamond | first_success | 0.003 | 262144 |
| collect_diamond | graduated | 0.902 | 223281152 |

Run ended: `{"t": "2026-12-08T16:38:47", "event": "done", "goal_skill": "collect_diamond", "total_frames": 238944256}`
