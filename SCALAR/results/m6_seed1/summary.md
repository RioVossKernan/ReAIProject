# m6_seed1

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_s1_20261205-190114_VZYt`  
Git commit(s): 0b7daf7  
Slurm jobs: api:10145697, eval:10147851  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-06T13:24:52

M6 control run, seed 1 (Sonnet 5.5, fresh LLM cache)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 1.6% | 0.6% – 3.9% |
| deaths | 98.4% | 96.1% – 99.4% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 307.95 | |
| mean_interrupts | 1.29 | |
| crafter_score | 15.90 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> collect_stone(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 99.6% |
| 5:place_furnace(1) | 99.6% |
| 6:collect_wood(1) | 96.9% |
| 7:collect_stone(1) | 93.0% |
| 8:make_stone_pickaxe(1) | 90.2% |
| 9:collect_wood(1) | 88.3% |
| 10:collect_coal(1) | 84.0% |
| 11:collect_iron(1) | 80.9% |
| 12:collect_stone(1) | 7.0% |
| 13:make_iron_pickaxe(1) | 2.7% |
| 14:collect_diamond(1) | 1.6% |

Deaths by cause (share of deaths): lava 0%, zombie 52%, skeleton 8%, starvation 40%, other 0%

Deaths by plan step: 4:collect_stone 0%, 6:collect_wood 3%, 7:collect_stone 4%, 8:make_stone_pickaxe 3%, 9:collect_wood 2%, 10:collect_coal 4%, 11:collect_iron 3%, 12:collect_stone 75%, 13:make_iron_pickaxe 4%, 14:collect_diamond 1%

Died during a survival interrupt: 75%

Ended on a step although its achievement was unlocked (share of episodes): 10:collect_coal 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0073 | 196608 |
| collect_drink | graduated | 0.3703 | 393216 |
| eat_cow | first_success | 0.0005 | 1507328 |
| eat_cow | graduated | 0.3915 | 4194304 |
| sleep_and_wake_up | first_success | 0.3564 | 65536 |
| sleep_and_wake_up | graduated | 0.4887 | 65536 |
| collect_wood | first_success | 0.7623 | 65536 |
| collect_wood | graduated | 0.8157 | 131072 |
| place_table | first_success | 0.4361 | 65536 |
| place_table | graduated | 0.9386 | 65536 |
| make_wood_pickaxe | first_success | 0.7857 | 65536 |
| make_wood_pickaxe | graduated | 0.5911 | 131072 |
| collect_stone | first_success | 0.1429 | 65536 |
| collect_stone | graduated | 0.424 | 458752 |
| place_furnace | first_success | 0.6329 | 65536 |
| place_furnace | graduated | 0.8577 | 65536 |
| make_stone_pickaxe | first_success | 0.039 | 131072 |
| make_stone_pickaxe | graduated | 0.3251 | 1245184 |
| collect_coal | first_success | 0.0055 | 131072 |
| collect_coal | graduated | 0.3216 | 1900544 |
| collect_iron | first_success | 0.02 | 131072 |
| collect_iron | graduated | 0.3224 | 2555904 |
| make_iron_pickaxe | first_success | 0.0006 | 589824 |
| make_iron_pickaxe | graduated | 0.3509 | 3276800 |
| collect_diamond | first_success | 0.0016 | 655360 |
| collect_diamond | budget | 0.6287 | 330039296 |

Run ended: `{"t": "2026-12-05T20:04:46", "event": "done", "goal_skill": "collect_diamond", "total_frames": 345505792}`
