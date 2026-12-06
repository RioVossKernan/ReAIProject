# m6_seed2

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_s2_20261205-190114_ToLj`  
Git commit(s): 0b7daf7  
Slurm jobs: api:10145698, eval:10149079  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-06T13:24:52

M6 control run, seed 2 (Sonnet 5.5, fresh LLM cache)

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 0.8% | 0.2% – 2.8% |
| deaths | 99.2% | 97.2% – 99.8% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 312.38 | |
| mean_interrupts | 1.44 | |
| crafter_score | 16.23 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_coal(1) -> collect_iron(1) -> collect_stone(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 99.6% |
| 5:place_furnace(1) | 99.6% |
| 6:collect_wood(1) | 96.5% |
| 7:collect_stone(1) | 92.2% |
| 8:make_stone_pickaxe(1) | 89.5% |
| 9:collect_wood(1) | 86.7% |
| 10:collect_coal(1) | 82.4% |
| 11:collect_iron(1) | 77.7% |
| 12:collect_stone(1) | 8.2% |
| 13:make_iron_pickaxe(1) | 3.1% |
| 14:collect_diamond(1) | 0.8% |

Deaths by cause (share of deaths): lava 0%, zombie 61%, skeleton 4%, starvation 34%, other 2%

Deaths by plan step: 4:collect_stone 0%, 6:collect_wood 3%, 7:collect_stone 4%, 8:make_stone_pickaxe 3%, 9:collect_wood 3%, 10:collect_coal 4%, 11:collect_iron 5%, 12:collect_stone 70%, 13:make_iron_pickaxe 5%, 14:collect_diamond 2%

Died during a survival interrupt: 77%

Ended on a step although its achievement was unlocked (share of episodes): 10:collect_coal 2%, 11:collect_iron 0%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.002 | 131072 |
| collect_drink | graduated | 0.3527 | 524288 |
| eat_cow | first_success | 0.0004 | 1245184 |
| eat_cow | graduated | 0.3455 | 2490368 |
| sleep_and_wake_up | first_success | 0.3866 | 65536 |
| sleep_and_wake_up | graduated | 0.4333 | 131072 |
| collect_wood | first_success | 0.7763 | 65536 |
| collect_wood | graduated | 0.8041 | 131072 |
| place_table | first_success | 0.3868 | 65536 |
| place_table | graduated | 0.8683 | 65536 |
| make_wood_pickaxe | first_success | 0.6875 | 65536 |
| make_wood_pickaxe | graduated | 0.5973 | 131072 |
| collect_stone | first_success | 0.1333 | 65536 |
| collect_stone | graduated | 0.4002 | 524288 |
| place_furnace | first_success | 0.76 | 65536 |
| place_furnace | graduated | 0.726 | 131072 |
| make_stone_pickaxe | first_success | 0.0909 | 65536 |
| make_stone_pickaxe | graduated | 0.3127 | 2031616 |
| collect_coal | first_success | 0.0023 | 196608 |
| collect_coal | graduated | 0.3157 | 1966080 |
| collect_iron | first_success | 0.0217 | 131072 |
| collect_iron | graduated | 0.3245 | 2293760 |
| make_iron_pickaxe | first_success | 0.0079 | 196608 |
| make_iron_pickaxe | graduated | 0.3425 | 3932160 |
| collect_diamond | first_success | 0.0005 | 2162688 |
| collect_diamond | budget | 0.6279 | 330039296 |

Run ended: `{"t": "2026-12-05T21:08:27", "event": "done", "goal_skill": "collect_diamond", "total_frames": 344850432}`
