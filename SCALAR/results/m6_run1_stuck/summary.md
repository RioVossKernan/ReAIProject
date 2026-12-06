# m6_run1_stuck

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_20261203-164341`  
Git commit(s): 353757c, c316dc7, 0df0d78  
Slurm jobs: api:10025689, eval:10085084, eval:10086359  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-04T12:04:03

M6 run 1: Claude Sonnet 5.5, goal diamond. Stuck at collect_diamond. Shaping rewards paid for standing still; fixed in 19a2350.

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 0.0% | 0.0% – 1.5% |
| deaths | 100.0% | 98.5% – 100.0% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 373.27 | |
| mean_interrupts | 1.94 | |
| crafter_score | 8.63 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 30.5% |
| 6:collect_wood(1) | 17.2% |
| 7:collect_stone(1) | 8.2% |
| 8:make_stone_pickaxe(1) | 2.7% |
| 9:collect_wood(1) | 1.2% |
| 10:collect_stone(1) | 0.8% |
| 11:collect_coal(1) | 0.4% |
| 12:collect_iron(1) | 0.0% |
| 13:make_iron_pickaxe(1) | 0.0% |
| 14:collect_diamond(1) | 0.0% |

Deaths by cause (share of deaths): lava 1%, zombie 30%, skeleton 9%, starvation 59%, other 1%

Deaths by plan step: 5:place_furnace 70%, 6:collect_wood 13%, 7:collect_stone 9%, 8:make_stone_pickaxe 5%, 9:collect_wood 2%, 10:collect_stone 0%, 11:collect_coal 0%, 12:collect_iron 0%

Died during a survival interrupt: 92%

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0019 | 131072 |
| collect_drink | graduated | 0.408 | 524288 |
| eat_cow | first_success | 0.0004 | 851968 |
| eat_cow | graduated | 0.3103 | 2359296 |
| sleep_until_wake_up | first_success | 0.3737 | 65536 |
| sleep_until_wake_up | graduated | 0.4069 | 65536 |
| collect_wood | first_success | 0.7845 | 65536 |
| collect_wood | graduated | 0.8364 | 131072 |
| place_table | first_success | 0.4052 | 65536 |
| place_table | graduated | 0.8705 | 131072 |
| make_wood_pickaxe | first_success | 0.4783 | 65536 |
| make_wood_pickaxe | graduated | 0.4204 | 131072 |
| collect_stone | first_success | 0.15 | 65536 |
| collect_stone | graduated | 0.3264 | 393216 |
| place_furnace | first_success | 0.7901 | 65536 |
| place_furnace | graduated | 0.7182 | 131072 |
| make_stone_pickaxe | first_success | 0.5 | 65536 |
| make_stone_pickaxe | graduated | 0.3042 | 1966080 |
| collect_coal | first_success | 0.0014 | 262144 |
| collect_coal | graduated | 0.3497 | 2031616 |
| collect_iron | first_success | 0.0667 | 131072 |
| collect_iron | graduated | 0.3005 | 4390912 |
| make_iron_pickaxe | first_success | 0.001 | 2949120 |
| make_iron_pickaxe | budget | 0.0042 | 30015488 |
| make_iron_pickaxe | budget | 0.1212 | 30015488 |
| make_iron_pickaxe | graduated | 0.3258 | 13172736 |
| collect_diamond | first_success | 0.0005 | 80936960 |
| collect_diamond | budget | 0.0361 | 330039296 |

Run ended: `{"t": "2026-12-03T19:24:32", "event": "stuck", "reason": "failure analysis for collect_diamond proposed no change"}`
