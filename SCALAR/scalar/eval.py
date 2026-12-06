"""Evaluate a SCALAR run: the full plan from fresh worlds (no frontier restores).

Metrics (one episode per env):
  goal_success      fraction of episodes in which the goal skill completed (SCALAR's metric)
  achievements      per-achievement unlock rate at episode end (Crafter-style), plus the Crafter score
  completed         fraction of episodes that completed each plan step
  deaths / timeouts / mean_length
  stalled_with_achievement  per plan step: episodes that ended on that step although its achievement
                    was unlocked (the agent did it, but the skill's task_is_done never fired)
  death_causes      share of deaths by cause (lava / zombie / skeleton / starvation = food, drink or
                    energy at 0 / other), the plan step at death, and how many died during a survival interrupt

    python -m scalar.eval --run runs/myrun [--episodes 256]
"""
from __future__ import annotations

import argparse
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import BlockType
from flax import serialization

from scalar.config import Config, load_config, resolve_path
from scalar.env.abstract_state import ACHIEVEMENT_NAMES, M
from scalar.planner.planner import plan
from scalar.rl import networks
from scalar.rl.executor import NUM_ACTIONS
from scalar.rl.ppo import PPOStage
from scalar.rl.trainer import build_stage
from scalar.skills.library import SkillLibrary


DEATH_CAUSES = ("lava", "zombie", "skeleton", "starvation", "other")
LAVA = BlockType.LAVA.value


def death_cause(pre, post_state):
    """Index into DEATH_CAUSES for an agent that died on this step. pre: abstract state before
    the step; post_state: env state after it. Checked in order; lava kills instantly."""
    pos = post_state.player_position
    lava = post_state.map[pos[0], pos[1]] == LAVA
    zombie = pre.mob_dist[M.ZOMBIE] <= 1
    skeleton = pre.mob_dist[M.SKELETON] <= 4
    starving = (pre.food <= 0) | (pre.drink <= 0) | (pre.energy <= 0)
    return jnp.select([lava, zombie, skeleton, starving], [0, 1, 2, 3], 4).astype(jnp.int32)


def step_achievements(lib: SkillLibrary, p) -> dict[int, list[int]]:
    """Plan step -> indices of the Craftax achievements that step unlocks (its achievement gains,
    or the achievement named like the skill). First occurrence of each skill only: achievements
    unlock once per episode, so a repeated step's achievement is already set."""
    out, seen = {}, set()
    for i, s in enumerate(p.steps):
        if s.skill in seen:
            continue
        seen.add(s.skill)
        keys = {k for k, g in lib[s.skill].gain.items() if g.type == "achievement"}
        if s.skill in ACHIEVEMENT_NAMES:
            keys.add(s.skill)
        idx = sorted(ACHIEVEMENT_NAMES.index(k) for k in keys if k in ACHIEVEMENT_NAMES)
        if idx:
            out[i] = idx
    return out


def stalled_with_achievement(lib: SkillLibrary, p, max_pos, ach) -> dict[str, float]:
    """Per plan step: share of episodes that ended on that step although the step's achievement
    was unlocked, i.e. the agent did the thing but task_is_done never fired (OSCAR M6 run 3:
    place_furnace 0.65, every episode had placed a furnace). Steps with 0 are left out."""
    out = {}
    for i, idx in step_achievements(lib, p).items():
        v = float(((max_pos == i) & ach[:, idx].any(-1)).mean())
        if v > 0:
            out[f"{i}:{p.steps[i].skill}"] = v
    return out


def evaluate(cfg: Config, lib: SkillLibrary, params, episodes: int, max_steps: int, seed: int = 123,
             greedy: bool = False, survival: dict | None = None) -> dict:
    p = plan(lib, cfg.run.goal_key)
    cfg_eval = Config({**cfg, "frontier": Config({**cfg.frontier, "enabled": False})})
    stage: PPOStage = build_stage(cfg_eval, lib, p, budget_frames=1, survival=survival)
    ex = stage.executor
    L = len(p.steps)

    @jax.jit
    def run(params, key):
        k0, k1 = jax.random.split(key)
        carry, obs = ex.init(k0, episodes)
        z = jnp.zeros((episodes,), bool)
        acc = dict(done=z, success=z, death=z, timeout=z, length=jnp.zeros((episodes,), jnp.int32),
                   interrupts=jnp.zeros((episodes,), jnp.int32),
                   max_pos=jnp.zeros((episodes,), jnp.int32),
                   cause=jnp.full((episodes,), -1, jnp.int32), death_pos=jnp.full((episodes,), -1, jnp.int32),
                   death_surv=z,
                   ach=jnp.zeros((episodes, len(ACHIEVEMENT_NAMES)), bool))

        def cond(state):
            t, _, _, acc, _ = state
            return (t < max_steps) & ~jnp.all(acc["done"])

        def body(state):
            t, carry, obs, acc, key = state
            key, ka, ke = jax.random.split(key, 3)
            logits, _ = networks.apply(params, obs, ex.slot_of(carry), stage.slot_ids)
            a = jnp.argmax(logits, -1) if greedy else jax.random.categorical(ka, logits)
            carry2, obs2, info, cont = ex.step_with_post(carry, a, ke)
            live = ~acc["done"]
            end = live & info.ep_end
            new = dict(
                done=acc["done"] | end,
                success=acc["success"] | (live & info.success),
                death=acc["death"] | (end & info.game_over),
                timeout=acc["timeout"] | (end & info.timeout),
                length=acc["length"] + live.astype(jnp.int32),
                interrupts=acc["interrupts"] + (live & info.interrupt).astype(jnp.int32),
                max_pos=jnp.where(live, jnp.maximum(acc["max_pos"], cont.pos + info.success.astype(jnp.int32)), acc["max_pos"]),
                ach=jnp.where(end[:, None], cont.state.achievements, acc["ach"]),
                cause=jnp.where(end & info.game_over, jax.vmap(death_cause)(carry.z, cont.state), acc["cause"]),
                death_pos=jnp.where(end & info.game_over, cont.pos, acc["death_pos"]),
                death_surv=acc["death_surv"] | (end & info.game_over & info.surv),
            )
            return t + 1, carry2, obs2, new, key

        _, carry, _, acc, _ = jax.lax.while_loop(cond, body, (0, carry, obs, acc, k1))
        # episodes still running at max_steps: take their current achievements
        acc["ach"] = jnp.where(acc["done"][:, None], acc["ach"], carry.state.achievements)
        return acc

    acc = jax.device_get(run(params, jax.random.PRNGKey(seed)))
    ach = acc["ach"].mean(0) * 100
    reached = [(acc["max_pos"] > i).mean() for i in range(L)]
    dead = acc["death"]
    nd = max(int(dead.sum()), 1)
    death_info = {
        "causes": {c: float((acc["cause"][dead] == i).sum() / nd) for i, c in enumerate(DEATH_CAUSES)},
        "at_step": {f"{i}:{p.steps[i].skill}": float((acc["death_pos"][dead] == i).sum() / nd)
                    for i in range(L) if (acc["death_pos"][dead] == i).any()},
        "during_survival_interrupt": float(acc["death_surv"][dead].sum() / nd),
    }
    return {
        "plan": str(p), "episodes": episodes, "greedy": greedy,
        "stalled_with_achievement": stalled_with_achievement(lib, p, acc["max_pos"], acc["ach"]),
        "goal_success": float(acc["success"].mean()),
        "deaths": float(acc["death"].mean()), "timeouts": float(acc["timeout"].mean()),
        "unfinished": float((~acc["done"]).mean()), "mean_length": float(acc["length"].mean()),
        "survival_skills": survival or {}, "mean_interrupts": float(acc["interrupts"].mean()),
        "completed": {f"{i}:{s.skill}({s.n})": float(r) for i, (s, r) in enumerate(zip(p.steps, reached))},
        "death_causes": death_info,
        "achievements": {n: float(v) for n, v in zip(ACHIEVEMENT_NAMES, ach)},
        "crafter_score": float(np.exp(np.mean(np.log(1 + ach))) - 1),
    }


def load_run(run_dir: str | pathlib.Path):
    from scalar.config import _deep_update, _wrap
    run_dir = resolve_path(run_dir)
    saved = json.loads((run_dir / "config.json").read_text())
    cfg = _wrap(_deep_update(load_config().to_dict(), saved))  # defaults for any newer keys
    lib = SkillLibrary.load(run_dir / "library")
    c = cfg.ppo
    p = plan(lib, cfg.run.goal_key)
    obs_dim = build_stage(cfg, lib, p, 1).executor.obs_dim
    template = networks.init_params(jax.random.PRNGKey(0), obs_dim, NUM_ACTIONS, int(cfg.skills.max_skills),
                                    int(c.trunk_width), int(c.head_width), int(c.head_layers))
    params = serialization.from_bytes(template, (run_dir / "ckpt" / "params.msgpack").read_bytes())
    state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}
    return cfg, lib, params, state.get("survival_ready") or {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)
    cfg, lib, params, survival = load_run(args.run)
    res = evaluate(cfg, lib, params, args.episodes or int(cfg.eval.episodes),
                   args.max_steps or int(cfg.eval.max_steps), seed=args.seed, greedy=args.greedy, survival=survival)
    out = resolve_path(args.run) / f"eval_seed{args.seed}{'_greedy' if args.greedy else ''}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "achievements"}, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
