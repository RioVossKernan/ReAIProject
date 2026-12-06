# m6_run2_stuck

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/m6_diamond_20261204-120428`  
Git commit(s): 3770418  
Slurm jobs: api:10087939  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-04T21:46:28

M6 run 2: collect_diamond reached 75% training success, then failure-analysis revisions restarted it down to 1%. Fixed in fb805f1.

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | first_success | 0.0019 | 131072 |
| collect_drink | graduated | 0.316 | 458752 |
| eat_cow | first_success | 0.0004 | 2555904 |
| eat_cow | graduated | 0.3706 | 4325376 |
| sleep_until_wake_up | first_success | 0.375 | 65536 |
| sleep_until_wake_up | graduated | 0.4048 | 65536 |
| collect_wood | first_success | 0.7868 | 65536 |
| collect_wood | graduated | 0.8359 | 131072 |
| place_table | first_success | 0.4138 | 65536 |
| place_table | graduated | 0.8303 | 65536 |
| make_wood_pickaxe | first_success | 0.5946 | 65536 |
| make_wood_pickaxe | graduated | 0.4091 | 131072 |
| collect_stone | first_success | 0.1304 | 65536 |
| collect_stone | graduated | 0.3765 | 458752 |
| place_furnace | first_success | 0.6296 | 65536 |
| place_furnace | graduated | 0.7075 | 131072 |
| make_stone_pickaxe | first_success | 0.3333 | 65536 |
| make_stone_pickaxe | graduated | 0.3425 | 1114112 |
| collect_coal | first_success | 0.0019 | 196608 |
| collect_coal | graduated | 0.322 | 1835008 |
| collect_iron | first_success | 0.0303 | 196608 |
| collect_iron | graduated | 0.3053 | 3735552 |
| make_iron_pickaxe | first_success | 0.0044 | 851968 |
| make_iron_pickaxe | graduated | 0.3099 | 22282240 |
| collect_diamond | first_success | 0.0027 | 3014656 |
| collect_diamond | budget | 0.7494 | 330039296 |
| collect_diamond | budget | 0.1707 | 330039296 |
| collect_diamond | budget | 0.0 | 330039296 |
| make_iron_sword | budget | 0.0 | 30015488 |
| place_furnace | graduated | 0.9459 | 65536 |
| make_iron_sword | first_success | 0.0005 | 3014656 |
| make_iron_sword | graduated | 0.3152 | 13893632 |
| collect_diamond | budget | 0.0097 | 330039296 |

Run ended: `{"t": "2026-12-04T20:14:29", "event": "stuck", "reason": "skill collect_diamond did not reach 90% (got 1.0%) and has no revisions left"}`
