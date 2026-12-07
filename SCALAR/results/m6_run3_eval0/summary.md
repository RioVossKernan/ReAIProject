# m6_run3_eval0

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_20261204-214702`  
Git commit(s): acead32  
Slurm jobs: api:10114032, eval:10117111  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-05T15:37:33

M6 run 3 (commit fb805f1): all skills graduated; collect_diamond 65.8% training success from saved states; eval 0/256 diamonds, every episode died (62% zombie, 31% starvation, 89% during survival interrupts, 65% while place_furnace was the current step).

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 0.0% | 0.0% – 1.5% |
| deaths | 100.0% | 98.5% – 100.0% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 339.11 | |
| mean_interrupts | 1.98 | |
| crafter_score | 9.43 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 35.2% |
| 6:collect_wood(1) | 20.7% |
| 7:collect_stone(1) | 9.4% |
| 8:make_stone_pickaxe(1) | 3.1% |
| 9:collect_wood(1) | 2.3% |
| 10:collect_stone(1) | 0.4% |
| 11:collect_coal(1) | 0.4% |
| 12:collect_iron(1) | 0.4% |
| 13:make_iron_pickaxe(1) | 0.0% |
| 14:collect_diamond(1) | 0.0% |

Deaths by cause (share of deaths): lava 0%, zombie 62%, skeleton 6%, starvation 31%, other 0%

Deaths by plan step: 5:place_furnace 65%, 6:collect_wood 14%, 7:collect_stone 11%, 8:make_stone_pickaxe 6%, 9:collect_wood 1%, 10:collect_stone 2%, 13:make_iron_pickaxe 0%

Died during a survival interrupt: 89%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0019 | 131072 |
| collect_drink | graduated | 0.3134 | 458752 |
| eat_cow | first_success | 0.0004 | 2097152 |
| eat_cow | graduated | 0.3088 | 4390912 |
| sleep_until_wake_up | first_success | 0.3714 | 65536 |
| sleep_until_wake_up | graduated | 0.4562 | 65536 |
| collect_wood | first_success | 0.7827 | 65536 |
| collect_wood | graduated | 0.8309 | 131072 |
| place_table | first_success | 0.4095 | 65536 |
| place_table | graduated | 0.8195 | 65536 |
| make_wood_pickaxe | first_success | 0.7037 | 65536 |
| make_wood_pickaxe | graduated | 0.4487 | 131072 |
| collect_stone | first_success | 0.125 | 65536 |
| collect_stone | graduated | 0.4276 | 458752 |
| place_furnace | first_success | 0.7196 | 65536 |
| place_furnace | graduated | 0.7537 | 131072 |
| make_stone_pickaxe | first_success | 0.0161 | 131072 |
| make_stone_pickaxe | graduated | 0.3463 | 917504 |
| collect_coal | first_success | 0.0032 | 131072 |
| collect_coal | graduated | 0.3357 | 1900544 |
| collect_iron | first_success | 0.0221 | 196608 |
| collect_iron | graduated | 0.3111 | 3342336 |
| make_iron_pickaxe | first_success | 0.0012 | 1572864 |
| make_iron_pickaxe | graduated | 0.3023 | 25100288 |
| collect_diamond | first_success | 0.0005 | 9109504 |
| collect_diamond | budget | 0.6576 | 330039296 |

Run ended: `{"t": "2026-12-04T23:26:47", "event": "done", "goal_skill": "collect_diamond", "total_frames": 369098752}`
