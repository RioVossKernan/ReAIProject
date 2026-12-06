# m6_seed3

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_s3_20261205-190115_ddRP`  
Git commit(s): 0b7daf7  
Slurm jobs: api:10145699, eval:10150941  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-06T13:24:52

M6 control run, seed 3 (Sonnet 5.5, fresh LLM cache)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 71.9% | 66.1% – 77.0% |
| deaths | 28.1% | 23.0% – 33.9% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 141.20 | |
| mean_interrupts | 0.69 | |
| crafter_score | 15.18 | |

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
| 8:make_stone_pickaxe(1) | 98.0% |
| 9:collect_wood(1) | 97.7% |
| 10:collect_stone(1) | 96.9% |
| 11:collect_coal(1) | 96.5% |
| 12:collect_iron(1) | 92.2% |
| 13:make_iron_pickaxe(1) | 85.2% |
| 14:collect_diamond(1) | 71.9% |

Deaths by cause (share of deaths): lava 0%, zombie 96%, skeleton 1%, starvation 0%, other 3%

Deaths by plan step: 7:collect_stone 4%, 8:make_stone_pickaxe 3%, 9:collect_wood 1%, 10:collect_stone 3%, 11:collect_coal 1%, 12:collect_iron 15%, 13:make_iron_pickaxe 25%, 14:collect_diamond 47%

Died during a survival interrupt: 64%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| drink_water | first_success | 0.0021 | 196608 |
| drink_water | graduated | 0.3265 | 589824 |
| eat_cow | first_success | 0.0004 | 655360 |
| eat_cow | graduated | 0.3652 | 2490368 |
| sleep | first_success | 0.3663 | 65536 |
| sleep | graduated | 0.415 | 131072 |
| collect_wood | first_success | 0.7621 | 65536 |
| collect_wood | graduated | 0.8061 | 131072 |
| place_table | first_success | 0.3212 | 65536 |
| place_table | graduated | 0.8867 | 65536 |
| make_wood_pickaxe | first_success | 0.8929 | 65536 |
| make_wood_pickaxe | graduated | 0.5008 | 131072 |
| collect_stone | first_success | 0.1053 | 65536 |
| collect_stone | graduated | 0.4315 | 524288 |
| place_furnace | first_success | 0.8199 | 65536 |
| place_furnace | graduated | 0.6657 | 131072 |
| make_stone_pickaxe | first_success | 0.1 | 65536 |
| make_stone_pickaxe | graduated | 0.3432 | 1310720 |
| collect_coal | first_success | 0.0041 | 131072 |
| collect_coal | graduated | 0.3165 | 1835008 |
| collect_iron | first_success | 0.019 | 131072 |
| collect_iron | graduated | 0.3101 | 2490368 |
| make_iron_pickaxe | first_success | 0.0014 | 524288 |
| make_iron_pickaxe | graduated | 0.3118 | 3473408 |
| collect_diamond | first_success | 0.0004 | 786432 |
| collect_diamond | budget | 0.8438 | 330039296 |

Run ended: `{"t": "2026-12-05T22:10:36", "event": "done", "goal_skill": "collect_diamond", "total_frames": 344129536}`
