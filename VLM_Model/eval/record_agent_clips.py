"""Record DreamerV3 agent episodes, and optionally paired world-model dreams, with ground truth.

The agent plays from reset exactly as in World_Model/record_clips.py (same env,
its usual 64 px observations, memory kept through the episode). Each 2-second
window becomes a clip, and private/<id>.json holds the game state of every frame
in the format score_vlm.py reads (record_eval_clips.describe, with "view").

Outputs (each folder has batch.json, manifest.jsonl and private/, so clipstore
ingest takes it as is; describe_clips.py takes a clips/ folder and score_vlm.py
takes the folder holding private/):
  <out>/agent/clips/          the game rendered at --render_size (default 576)
  <out>/paired/real/clips/    (--dreams) the same windows at the size the agent sees (64 px, or
                              what the checkpoint was trained at), upscaled
  <out>/paired/dream/clips/   (--dreams) the world model's dream of each window: decoded start
                              frame, then imagined from the same actions. Both share
                              paired/private/, so dreams are scored against the real
                              window and errors include where the dream drifts.
  The paired layout is dream_clips.py's, so the clip store links each dream to its real clip.

    python VLM_Model/eval/record_agent_clips.py --checkpoint=<run>/logdir/ckpt \\
        --out=agent_clips --episodes=3 --clips=100 --dreams
"""
import argparse
import datetime
import json
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL.parents[1] / "World_Model"))
sys.path.insert(0, str(EVAL))
import record_clips as rc  # noqa: E402  (sets up DreamerV3 imports)
import record_eval_clips as rec  # noqa: E402
from clip_io import upscale, write_batch_info, write_mp4  # noqa: E402

import crafter  # noqa: E402
import numpy as np  # noqa: E402


def game_of(env):
  """The crafter.Env inside DreamerV3's wrapped env."""
  for _ in range(20):
    if isinstance(env, crafter.Env):
      return env
    env = getattr(env, "_env", None) or getattr(env, "env", None)
  raise RuntimeError("no crafter.Env inside the DreamerV3 env")


def play_episode(agent, env, render_size, snap_every, max_steps):
  """One episode from reset: agent observations, renders, states, actions, policy snapshots."""
  carry = agent.init_policy(1)
  obs = env.step({"action": np.zeros((), np.int32), "reset": np.ones((), bool)})
  game = game_of(env)
  ep = {"obs": [], "render": [], "states": [], "actions": [], "snaps": {}}
  while True:
    obs_b = {k: np.asarray(v)[None] for k, v in obs.items() if not k.startswith("log/")}
    carry, acts, _ = agent.policy(carry, obs_b, mode="eval")
    t = len(ep["obs"])
    ep["obs"].append(np.asarray(obs["image"], np.uint8))
    ep["render"].append(game.render((render_size, render_size)))
    ep["states"].append(rec.describe(game))
    if snap_every and t % snap_every == 0:
      ep["snaps"][t] = (carry[1], carry[2])  # dyn and dec carries after frame t
    if obs["is_last"] or (max_steps and t + 1 >= max_steps):
      ep["actions"].append(-1)
      return ep
    a = int(np.asarray(acts["action"])[0])
    ep["actions"].append(a)
    obs = env.step({"action": np.asarray(a, np.int32), "reset": np.asarray(False)})


class Folder:
  """One batch: batch.json, manifest.jsonl, private/, and clips/ (or <sub>/clips/)."""

  def __init__(self, path, args, passthrough, ckpt_name):
    self.path, self.ckpt, self.fps = path, ckpt_name, args.fps
    (path / "private").mkdir(parents=True, exist_ok=True)
    write_batch_info(path, "record_agent_clips", args, passthrough, seed=args.seed,
                     policy="dreamer", world_model_checkpoint=ckpt_name)
    self.manifest = open(path / "manifest.jsonl", "a")

  def write(self, clip_id, frames, actions, private, source, sub="", extra=None, frame_size=64):
    clips = pathlib.Path(sub) / "clips"
    (self.path / clips).mkdir(parents=True, exist_ok=True)
    write_mp4(self.path / clips / f"{clip_id}.mp4", frames, self.fps)
    public = {"clip_id": clip_id, "source": source, "policy": "dreamer",
              "world_model_checkpoint": self.ckpt,
              "env": {"name": "crafter", "frame_size_px": [frame_size, frame_size],
                      "seed": private["start"]["crafter_seed"],
                      "episode_index": private["start"]["crafter_episode"],
                      "start_step": private["start"]["step"]},
              "fps": self.fps, "n_frames": len(frames), "video_size_px": list(frames[0].shape[:2]),
              "actions": [int(a) for a in actions],
              "action_names": list(crafter.constants.actions), **(extra or {})}
    (self.path / clips / f"{clip_id}.json").write_text(json.dumps(public, indent=1))
    (self.path / "private" / f"{clip_id}.json").write_text(json.dumps({"clip_id": clip_id, **private}))
    self.manifest.write(json.dumps({"clip_id": clip_id, "mp4": f"{clips}/{clip_id}.mp4",
                                    "json": f"{clips}/{clip_id}.json"}) + "\n")
    self.manifest.flush()


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--clips", type=int, default=100, help="stop after this many windows")
  ap.add_argument("--episodes", type=int, default=20, help="at most this many episodes")
  ap.add_argument("--max_steps", type=int, default=0, help="cut episodes at this many steps (0: no cut)")
  ap.add_argument("--render_size", type=int, default=576)
  ap.add_argument("--dreams", action="store_true", help="also write real64/ and dream/ for each window")
  ap.add_argument("--clip_seconds", type=float, default=2.0)
  ap.add_argument("--fps", type=int, default=15)
  ap.add_argument("--seed", type=int, default=0)
  args, passthrough = ap.parse_known_args()

  out = pathlib.Path(args.out)
  length = round(args.clip_seconds * args.fps)
  run_tag = f"{datetime.datetime.now():%Y%m%dT%H%M%S}_s{args.seed}"
  ckpt, run_dir = rc.resolve_checkpoint(args.checkpoint)
  config = rc.build_config(passthrough, args.seed, out / "_dreamer", run_dir)
  agent = rc.dreamer_main.make_agent(config)
  cp = rc.elements.Checkpoint()
  cp.agent = agent
  cp.load(str(ckpt), keys=["agent"])
  env = rc.dreamer_main.make_env(config, 0, seed=args.seed)

  folders = {"agent": Folder(out / "agent", args, passthrough, ckpt.name)}
  if args.dreams:
    import jax
    import ninjax as nj
    import dream_clips as dc
    dream_fn = jax.jit(nj.pure(dc.make_dream_fn(agent.model)))
    reset_flag = jax.device_put(np.zeros((1,), bool))
    folders["paired"] = Folder(out / "paired", args, passthrough, ckpt.name)

  written = 0
  for episode in range(args.episodes):
    if written >= args.clips:
      break
    ep = play_episode(agent, env, args.render_size, length if args.dreams else 0, args.max_steps)
    n = len(ep["obs"])
    obs_size = ep["obs"][0].shape[0]  # 64, or 144 for a model trained at 144 px
    up = max(1, args.render_size // obs_size)  # show them at about the size of the renders
    print(f"episode {episode}: {n} steps", flush=True)
    for start in range(0, n - length + 1, length):
      if written >= args.clips:
        break
      end = start + length
      states, actions = ep["states"][start:end], ep["actions"][start:end]
      died = end == n and states[-1]["inventory"]["health"] <= 0
      private = {"start": {"crafter_seed": args.seed, "crafter_episode": episode, "step": start,
                           "sleeping": states[0]["sleeping"],
                           "achievements": states[0]["achievements"]},
                 "died": bool(died), "frames": states}
      clip_id = f"{run_tag}_ep{episode:04d}_t{start:05d}"
      folders["agent"].write(clip_id, ep["render"][start:end], actions, private, "policy_rollout",
                             frame_size=args.render_size)
      if args.dreams:
        folders["paired"].write(clip_id, [upscale(f, up) for f in ep["obs"][start:end]],
                                actions, private, "policy_rollout", "real",
                                {"paired_dream_clip_id": clip_id}, frame_size=obs_size)
        dyn_c, dec_c = (dc.batch_carry(c) for c in ep["snaps"][start])
        seed = args.seed * 100003 + episode * 10007 + start
        window = [a if a >= 0 else 0 for a in actions]  # a final no-op where the episode ended
        _, dream = dream_fn(agent.policy_params, dyn_c, dec_c,
                            jax.device_put(np.asarray(window, np.int32)), reset_flag,
                            seed=jax.device_put(np.array([seed, seed], np.uint32)))
        folders["paired"].write(clip_id, [upscale(f, up) for f in dc.to_uint8(dream)], actions,
                                private, "world_model_dream", "dream",
                                {"paired_real_clip_id": clip_id,
                                 "frame_0": "decoded posterior of the real start frame",
                                 "frames_1_on": "imagined from the same actions the real agent took"},
                                frame_size=obs_size)
      written += 1
  print(f"done: {written} windows -> {', '.join(str(f.path) for f in folders.values())}")


if __name__ == "__main__":
  main()
