# m5_oracle_diamond

Source run: `/oscar/scratch/rvossker/reai/runs/scalar/oracle-diamond_20261203-133246_vwK9`  
Git commit(s): 1d222e4  
Slurm jobs: eval:10020721, rl:10018257  
Rulebook: `rulebooks/crafter_paper.md` (SHA-256 `566656f7bb6b986c962d747901fb870819979b6cd0a97bb808797edcd6719413`), copied to `rulebook/crafter_paper.md`  
Archived: 2026-12-03T15:20:46

M5: hand-written oracle skills, no LLM, goal diamond. Checks the RL side (PPO, skill chaining, survival interrupts) on its own.

## Evaluation `eval_seed123.json`

256 episodes, sampled actions. Intervals are 95% Wilson.

| Metric | Value | 95% CI |
|---|---|---|
| goal_success | 70.3% | 64.4% – 75.6% |
| deaths | 30.5% | 25.2% – 36.4% |
| timeouts | 0.0% | 0.0% – 1.5% |
| unfinished | 0.0% | 0.0% – 1.5% |
| mean_length | 204.04 | |
| mean_interrupts | 1.45 | |
| crafter_score | 21.41 | |

Plan: `collect_wood(2) -> place_table(1) -> collect_wood(1) -> make_wood_pickaxe(1) -> collect_stone(1) -> place_furnace(1) -> collect_wood(1) -> collect_stone(1) -> make_stone_pickaxe(1) -> collect_wood(1) -> collect_stone(1) -> collect_coal(1) -> collect_iron(1) -> make_iron_pickaxe(1) -> collect_diamond(1)`

| Plan step | Completed |
|---|---|
| 0:collect_wood(2) | 100.0% |
| 1:place_table(1) | 100.0% |
| 2:collect_wood(1) | 100.0% |
| 3:make_wood_pickaxe(1) | 100.0% |
| 4:collect_stone(1) | 100.0% |
| 5:place_furnace(1) | 100.0% |
| 6:collect_wood(1) | 98.4% |
| 7:collect_stone(1) | 98.0% |
| 8:make_stone_pickaxe(1) | 97.3% |
| 9:collect_wood(1) | 95.7% |
| 10:collect_stone(1) | 94.5% |
| 11:collect_coal(1) | 93.0% |
| 12:collect_iron(1) | 89.1% |
| 13:make_iron_pickaxe(1) | 78.5% |
| 14:collect_diamond(1) | 70.3% |

## Training stages

| Skill | Status | Success rate | Frames |
|---|---|---|---|
| collect_drink | graduated | 0.3896 | 524288 |
| eat_cow | graduated | 0.3866 | 3342336 |
| sleep | graduated | 0.3993 | 65536 |
| collect_wood | graduated | 0.3407 | 327680 |
| place_table | graduated | 0.8966 | 65536 |
| make_wood_pickaxe | graduated | 0.4946 | 131072 |
| collect_stone | graduated | 0.4411 | 458752 |
| place_furnace | graduated | 0.7211 | 131072 |
| make_stone_pickaxe | graduated | 0.3219 | 1376256 |
| collect_coal | graduated | 0.3328 | 1441792 |
| collect_iron | graduated | 0.3187 | 2228224 |
| make_iron_pickaxe | graduated | 0.3664 | 3276800 |
| collect_diamond | graduated | 0.9044 | 130678784 |

Run ended: `{"t": "2026-12-03T14:32:25", "event": "done", "goal_skill": "collect_diamond", "total_frames": 144048128}`
