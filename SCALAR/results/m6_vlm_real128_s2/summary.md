# m6_vlm_real128_s2

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_vlm_real128_s2_20261208-141249_hZ09`  
Git commit(s): a79a2fb  
Slurm jobs: api:10294537, eval:10318969  
Rulebook: `rulebooks/vlm_real_frames128.md` (SHA-256 `74ba992e496e0970f328e990ddb1d1c35bfba2fe6d081bcb8e6fa25807f4ae92`), copied to `rulebook/vlm_real_frames128.md`  
Archived: 2026-12-08T19:38:26

M6, rulebook rulebooks/vlm_real_frames128.md, seed 2 (Sonnet 5.5)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 21.1% | 16.5% – 26.5% |
| deaths | 78.9% | 73.5% – 83.5% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 210.99 | |
| mean_interrupts | 1.79 | |
| crafter_score | 18.75 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> collect_stone(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 99.6% |
| 4:collect_stone(1) | 99.2% |
| 5:place_furnace(1) | 98.8% |
| 6:collect_wood(1) | 98.8% |
| 7:collect_stone(1) | 96.9% |
| 8:make_stone_pickaxe(1) | 91.8% |
| 9:collect_wood(1) | 89.5% |
| 10:collect_coal(1) | 87.9% |
| 11:collect_iron(1) | 83.2% |
| 12:collect_stone(1) | 31.2% |
| 13:make_iron_pickaxe(1) | 25.0% |
| 14:collect_diamond(1) | 21.1% |

Deaths by cause (share of deaths): lava 1%, zombie 88%, skeleton 3%, starvation 5%, other 3%

Deaths by plan step: 3:make_wood_pickaxe 0%, 4:collect_stone 0%, 5:place_furnace 0%, 7:collect_stone 2%, 8:make_stone_pickaxe 6%, 9:collect_wood 3%, 10:collect_coal 2%, 11:collect_iron 6%, 12:collect_stone 66%, 13:make_iron_pickaxe 8%, 14:collect_diamond 5%

Died during a survival interrupt: 7%

Ended on a step although its achievement was unlocked (share of episodes): 10:collect_coal 0%, 11:collect_iron 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3552 | 524288 |
| eat_plant | first_success | 0.0011 | 196608 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_plant | budget | 0.0 | 10027008 |
| eat_cow | first_success | 0.0004 | 458752 |
| eat_cow | graduated | 0.3197 | 2359296 |
| sleep_and_wake_up | budget | 0.0 | 10027008 |
| sleep_and_wake_up | budget | 0.0 | 10027008 |
| sleep_and_wake_up | budget | 0.0 | 10027008 |
| sleep_and_wake_up | budget | 0.0 | 10027008 |
| collect_wood | first_success | 0.7419 | 65536 |
| collect_wood | graduated | 0.837 | 131072 |
| place_table | first_success | 0.3651 | 65536 |
| place_table | graduated | 0.9311 | 65536 |
| make_wood_pickaxe | first_success | 0.75 | 65536 |
| make_wood_pickaxe | graduated | 0.5113 | 131072 |
| collect_stone | first_success | 0.0333 | 65536 |
| collect_stone | graduated | 0.3193 | 458752 |
| place_furnace | first_success | 0.7471 | 65536 |
| place_furnace | graduated | 0.8188 | 131072 |
| make_stone_pickaxe | first_success | 0.0227 | 131072 |
| make_stone_pickaxe | graduated | 0.3124 | 1900544 |
| collect_coal | first_success | 0.0149 | 131072 |
| collect_coal | graduated | 0.3225 | 1769472 |
| collect_iron | first_success | 0.0091 | 262144 |
| collect_iron | graduated | 0.3045 | 2621440 |
| make_iron_pickaxe | first_success | 0.0005 | 589824 |
| make_iron_pickaxe | graduated | 0.3188 | 3407872 |
| collect_diamond | first_success | 0.0005 | 3538944 |
| collect_diamond | graduated | 0.9006 | 82444288 |

Run ended: `{"t": "2026-12-08T17:23:55", "event": "done", "goal_skill": "collect_diamond", "total_frames": 177078272}`
