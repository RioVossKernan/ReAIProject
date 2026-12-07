# m6_seed4

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_s4_20261205-190115_TBOS`  
Git commit(s): 0b7daf7  
Slurm jobs: api:10145700, eval:10152365  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-06T13:24:53

M6 control run, seed 4 (Sonnet 5.5, fresh LLM cache)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 68.8% | 62.8% – 74.1% |
| deaths | 31.2% | 25.9% – 37.2% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 139.19 | |
| mean_interrupts | 0.76 | |
| crafter_score | 15.70 | |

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
| 7:collect_stone(1) | 99.2% |
| 8:make_stone_pickaxe(1) | 98.0% |
| 9:collect_wood(1) | 98.0% |
| 10:collect_stone(1) | 97.3% |
| 11:collect_coal(1) | 95.7% |
| 12:collect_iron(1) | 93.8% |
| 13:make_iron_pickaxe(1) | 86.3% |
| 14:collect_diamond(1) | 68.8% |

Deaths by cause (share of deaths): lava 0%, zombie 94%, skeleton 5%, starvation 0%, other 1%

Deaths by plan step: 7:collect_stone 2%, 8:make_stone_pickaxe 4%, 10:collect_stone 2%, 11:collect_coal 5%, 12:collect_iron 6%, 13:make_iron_pickaxe 24%, 14:collect_diamond 56%

Died during a survival interrupt: 76%

Ended on a step although its achievement was unlocked (share of episodes): 11:collect_coal 1%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| drink_water | first_success | 0.0062 | 65536 |
| drink_water | graduated | 0.341 | 524288 |
| eat_cow | first_success | 0.0004 | 851968 |
| eat_cow | graduated | 0.3563 | 2555904 |
| sleep | first_success | 0.4053 | 65536 |
| sleep | graduated | 0.4536 | 65536 |
| collect_wood | first_success | 0.7872 | 65536 |
| collect_wood | graduated | 0.8227 | 131072 |
| place_table | first_success | 0.3889 | 65536 |
| place_table | graduated | 0.92 | 65536 |
| make_wood_pickaxe | first_success | 0.7241 | 65536 |
| make_wood_pickaxe | graduated | 0.4769 | 131072 |
| collect_stone | first_success | 0.0698 | 65536 |
| collect_stone | graduated | 0.3428 | 393216 |
| place_furnace | first_success | 0.75 | 65536 |
| place_furnace | graduated | 0.8114 | 131072 |
| make_stone_pickaxe | first_success | 0.0769 | 65536 |
| make_stone_pickaxe | graduated | 0.3195 | 1441792 |
| collect_coal | first_success | 0.0042 | 196608 |
| collect_coal | graduated | 0.3535 | 2818048 |
| collect_iron | first_success | 0.0192 | 131072 |
| collect_iron | graduated | 0.3234 | 2097152 |
| make_iron_pickaxe | first_success | 0.0004 | 1310720 |
| make_iron_pickaxe | graduated | 0.3386 | 2490368 |
| collect_diamond | first_success | 0.001 | 393216 |
| collect_diamond | budget | 0.8443 | 330039296 |

Run ended: `{"t": "2026-12-05T23:13:04", "event": "done", "goal_skill": "collect_diamond", "total_frames": 344522752}`
