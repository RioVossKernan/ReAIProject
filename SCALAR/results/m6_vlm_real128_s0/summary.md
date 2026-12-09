# m6_vlm_real128_s0

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_vlm_real128_s0_20261208-141249_ea50`  
Git commit(s): a79a2fb  
Slurm jobs: api:10294535, eval:10307225  
Rulebook: `rulebooks/vlm_real_frames128.md` (SHA-256 `74ba992e496e0970f328e990ddb1d1c35bfba2fe6d081bcb8e6fa25807f4ae92`), copied to `rulebook/vlm_real_frames128.md`  
Archived: 2026-12-08T19:38:25

M6, rulebook rulebooks/vlm_real_frames128.md, seed 0 (Sonnet 5.5)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 73.0% | 67.3% – 78.1% |
| deaths | 27.3% | 22.2% – 33.1% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 141.50 | |
| mean_interrupts | 0.71 | |
| crafter_score | 15.39 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 99.2% |
| 7:collect_stone(1) | 98.4% |
| 8:make_stone_pickaxe(1) | 97.7% |
| 9:collect_wood(1) | 94.9% |
| 10:collect_stone(1) | 94.1% |
| 11:collect_coal(1) | 92.2% |
| 12:collect_iron(1) | 90.6% |
| 13:make_iron_pickaxe(1) | 85.2% |
| 14:collect_diamond(1) | 73.0% |

Deaths by cause (share of deaths): lava 0%, zombie 97%, skeleton 0%, starvation 0%, other 3%

Deaths by plan step: 6:collect_wood 3%, 7:collect_stone 3%, 8:make_stone_pickaxe 3%, 9:collect_wood 10%, 10:collect_stone 3%, 11:collect_coal 7%, 12:collect_iron 6%, 13:make_iron_pickaxe 20%, 14:collect_diamond 46%

Died during a survival interrupt: 63%

Ended on a step although its achievement was unlocked (share of episodes): 12:collect_iron 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0019 | 131072 |
| collect_drink | graduated | 0.3196 | 458752 |
| eat_cow | first_success | 0.0004 | 3932160 |
| eat_cow | graduated | 0.3087 | 5636096 |
| sleep_and_wake_up | first_success | 0.3737 | 65536 |
| sleep_and_wake_up | graduated | 0.433 | 131072 |
| collect_wood | first_success | 0.774 | 65536 |
| collect_wood | graduated | 0.8027 | 131072 |
| place_table | first_success | 0.3469 | 65536 |
| place_table | graduated | 0.9459 | 65536 |
| make_wood_pickaxe | first_success | 0.8261 | 65536 |
| make_wood_pickaxe | graduated | 0.5238 | 131072 |
| collect_stone | first_success | 0.1304 | 65536 |
| collect_stone | graduated | 0.3308 | 458752 |
| place_furnace | first_success | 0.7812 | 65536 |
| place_furnace | graduated | 0.7991 | 131072 |
| make_stone_pickaxe | first_success | 0.5 | 65536 |
| make_stone_pickaxe | graduated | 0.3599 | 1638400 |
| collect_coal | first_success | 0.005 | 131072 |
| collect_coal | graduated | 0.3076 | 1703936 |
| collect_iron | first_success | 0.0155 | 131072 |
| collect_iron | graduated | 0.3073 | 2097152 |
| make_iron_pickaxe | first_success | 0.0088 | 196608 |
| make_iron_pickaxe | graduated | 0.3377 | 2555904 |
| collect_diamond | first_success | 0.0022 | 327680 |
| collect_diamond | budget | 0.8579 | 330039296 |

Run ended: `{"t": "2026-12-08T15:47:00", "event": "done", "goal_skill": "collect_diamond", "total_frames": 345636864}`
