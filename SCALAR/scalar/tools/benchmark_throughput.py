"""Training throughput benchmark (plan Phase 1): frames/sec of full PPO updates
(rollout + SGD) for several env counts, on a realistic multi-skill plan prefix.

    python -m scalar.tools.benchmark_throughput --num-envs 512 1024 2048 --updates 20 --out bench.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import jax

from scalar.config import load_config
from scalar.planner.planner import plan
from scalar.rl import networks
from scalar.rl.executor import NUM_ACTIONS
from scalar.rl.trainer import build_stage
from scalar.skills.oracle import oracle_library


def bench(num_envs: int, updates: int, target: str, overrides: list[str]) -> dict:
    cfg = load_config(None, [f"ppo.num_envs={num_envs}", *overrides])
    lib = oracle_library()
    prefix = plan(lib, "diamond").prefix_until(target)
    stage = build_stage(cfg, lib, prefix, budget_frames=10**9)
    c = cfg.ppo
    params = networks.init_params(jax.random.PRNGKey(0), stage.executor.obs_dim, NUM_ACTIONS,
                                  int(cfg.skills.max_skills), int(c.trunk_width), int(c.head_width), int(c.head_layers))
    rs = stage.init_runner(jax.random.PRNGKey(1), params)
    t = time.time()
    rs, m = stage.update(rs)
    jax.block_until_ready(m)
    compile_s = time.time() - t
    t = time.time()
    for _ in range(updates):
        rs, m = stage.update(rs)
    jax.block_until_ready(m)
    dt = time.time() - t
    fps = updates * stage.frames_per_update / dt
    return {"num_envs": num_envs, "slots": len(prefix.unique_skills()), "compile_s": round(compile_s, 1),
            "fps": round(fps), "frames_per_hour": f"{fps * 3600:.2e}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--target", default="make_iron_pickaxe", help="plan prefix target (sets number of active heads)")
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    dev = jax.devices()[0]
    res = {"device": f"{dev.platform}:{getattr(dev, 'device_kind', '')}", "host": platform.node(), "runs": []}
    for n in args.num_envs:
        r = bench(n, args.updates, args.target, args.overrides)
        print(r, flush=True)
        res["runs"].append(r)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
