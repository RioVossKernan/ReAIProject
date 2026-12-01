"""Record real Crafter episodes as .mp4 clips for the VLM.

    python VLM_Model/record_crafter_clips.py --num_clips 20 --policy ppo

A stand-in clip source until the DreamerV3 world model can render rollouts: the VLM
side of the pipeline (write_rulebook.py) reads any folder of .mp4 files, so
world-model clips can replace these later without code changes.

Each clip gets a sidecar <clip>.json with the actions and the achievements unlocked.
The sidecar is ground truth for checking a rulebook and is never shown to the VLM.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent


def make_policy(kind: str, checkpoint: str, n_actions: int, seed: int):
    rng = np.random.default_rng(seed)
    if kind == "random":
        return lambda obs: int(rng.integers(n_actions))

    import torch
    sys.path.insert(0, str(REPO / "PPO_Crafter"))
    from ppo_crafter import ActorCritic  # noqa: E402

    net = ActorCritic(observation_shape=(3, 64, 64), n_actions=n_actions)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net.load_state_dict(state["policy_state_dict"])
    net.eval()

    def act(obs: np.ndarray) -> int:
        x = torch.from_numpy(obs.transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        with torch.no_grad():
            logits, _ = net(x)
        return int(torch.distributions.Categorical(logits=logits).sample().item())

    torch.manual_seed(seed)
    return act


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default="VLM_Model/clips")
    p.add_argument("--num_clips", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=400, help="steps per clip (episodes end earlier on death)")
    p.add_argument("--policy", choices=["random", "ppo"], default="ppo")
    p.add_argument("--checkpoint", default=str(REPO / "PPO_Crafter" / "ppo_crafter_final.pt"))
    p.add_argument("--size", type=int, default=256, help="rendered frame size in pixels")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import crafter
    import imageio

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = crafter.Env(seed=args.seed)  # 64x64 observations, as the PPO policy expects
    policy = make_policy(args.policy, args.checkpoint, env.action_space.n, args.seed)

    for i in range(args.num_clips):
        obs = env.reset()
        frames = [env.render((args.size, args.size))]
        actions, unlocked = [], []
        for _ in range(args.max_steps):
            a = policy(obs)
            obs, _, done, info = env.step(a)
            actions.append(env.action_names[a])
            frames.append(env.render((args.size, args.size)))
            for name, count in info["achievements"].items():
                if count and name not in unlocked:
                    unlocked.append(name)
            if done:
                break
        name = f"crafter_{args.policy}_s{args.seed}_{i:03d}"
        imageio.mimsave(out / f"{name}.mp4", frames, fps=args.fps, macro_block_size=1)
        (out / f"{name}.json").write_text(json.dumps(
            {"policy": args.policy, "seed": args.seed, "episode": i, "steps": len(actions),
             "achievements": unlocked, "actions": actions}, indent=1))
        print(f"{name}.mp4  steps={len(actions):4d}  achievements={unlocked}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
