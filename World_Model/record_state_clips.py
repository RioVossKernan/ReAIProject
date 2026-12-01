"""Record Crafter clips that start in uniformly sampled game states.

record_clips.py films a policy from the start of each game, so clips only show
what that policy reaches (mostly the early game). This script instead starts
every clip in a fresh state from crafter_states.StateSampler: any progress
stage from bare hands to diamonds, any vitals, time of day, terrain, nearby
stations and creatures, uniform over legal combinations. A policy then plays
for one clip.

Outputs (under --out), in record_clips.py's clip format:
  clips/<id>.mp4 + <id>.json  public: frames and the action taken on each frame
  private/<id>.json           ground truth: the sampled spec, the start layout and
                              the player's state on every frame. Never give these
                              to the VLM; they are for checking and coverage.
  manifest.jsonl              one line per clip
  coverage.json               how often each factor value was sampled

As in record_clips.py, a clip has one action per frame and the last action's
outcome is not shown. If the player dies, the clip ends on the death frame,
whose action is -1.

Usage:
  python World_Model/record_state_clips.py --out=state_clips --clips=2000 --seed=0
  python World_Model/record_state_clips.py --out=state_clips --clips=200 \
      --policy=dreamer --checkpoint=dreamer-ckpt --jax.platform=cpu

Give each parallel job its own --seed. The same seed reproduces the same clips
with the random policy.
"""

import argparse
import collections
import dataclasses
import datetime
import json
import pathlib

import numpy as np

import crafter_states
from clip_io import upscale, write_batch_info, write_mp4

ACTION_NAMES = list(crafter_states.constants.actions)


class RandomPolicy:
  """Uniformly random actions, except that it never presses sleep.

  Pressed at random, sleep would put the player to sleep in most clips (it
  lasts until energy refills). Sleep is covered by --sleep_prob instead.
  """

  name = "random"
  ACTIONS = [i for i, name in enumerate(ACTION_NAMES) if name != "sleep"]

  def __init__(self, seed):
    self._rng = np.random.default_rng(seed)

  def reset(self):
    pass

  def __call__(self, image, reward, is_first):
    return self.ACTIONS[self._rng.integers(len(self.ACTIONS))]


class DreamerPolicy:
  """A trained DreamerV3 agent. Its memory starts fresh at each clip."""

  def __init__(self, checkpoint, passthrough, seed, out):
    import record_clips as rc  # loads JAX and DreamerV3, so only on request
    ckpt, run_dir = rc.resolve_checkpoint(checkpoint)
    config = rc.build_config(passthrough, seed, out / "agent", run_dir)
    self._agent = rc.dreamer_main.make_agent(config)
    cp = rc.elements.Checkpoint()
    cp.agent = self._agent
    cp.load(str(ckpt), keys=["agent"])
    self.name = f"dreamer:{ckpt.name}"
    self._carry = None

  def reset(self):
    self._carry = self._agent.init_policy(1)

  def __call__(self, image, reward, is_first):
    obs = {
        "image": image[None],
        "reward": np.float32([reward]),
        "is_first": np.array([is_first]),
        "is_last": np.array([False]),
        "is_terminal": np.array([False]),
    }
    self._carry, act, _ = self._agent.policy(self._carry, obs, mode="eval")
    return int(np.asarray(act["action"])[0])


def play(env, policy, length):
  """Play up to `length` frames. Returns frames, actions, per-frame states, died."""
  policy.reset()
  image, reward, died = env.render(), 0.0, False
  frames, actions, states = [], [], []
  while len(frames) < length:
    frames.append(image)
    states.append(crafter_states.describe(env))
    if died:
      actions.append(-1)
      break
    action = policy(image, reward, is_first=not actions)
    actions.append(action)
    image, reward, died, _ = env.step(action)
  return frames, actions, states, died


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", required=True)
  ap.add_argument("--clips", type=int, default=100)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--policy", choices=("random", "dreamer"), default="random")
  ap.add_argument("--checkpoint", help="DreamerV3 checkpoint, for --policy=dreamer")
  ap.add_argument("--sleep_prob", type=float, default=0.1,
                  help="chance that a clip starts with a tired player asleep")
  ap.add_argument("--reuse", type=int, default=10,
                  help="clips started from each generated world (worldgen ~0.5 s)")
  ap.add_argument("--clip_seconds", type=float, default=2.0)
  ap.add_argument("--fps", type=int, default=15)
  ap.add_argument("--scale", type=int, default=4,
                  help="nearest-neighbour upscale factor for the MP4 (64px -> 256px at 4)")
  args, passthrough = ap.parse_known_args()
  if args.policy == "dreamer" and not args.checkpoint:
    ap.error("--policy=dreamer needs --checkpoint")
  if passthrough and args.policy != "dreamer":
    ap.error(f"unrecognized arguments: {' '.join(passthrough)}")

  out = pathlib.Path(args.out)
  clips_dir, private_dir = out / "clips", out / "private"
  clips_dir.mkdir(parents=True, exist_ok=True)
  private_dir.mkdir(parents=True, exist_ok=True)
  length = round(args.clip_seconds * args.fps)
  run_tag = f"{datetime.datetime.now():%Y%m%dT%H%M%S}_s{args.seed}"

  sampler = crafter_states.StateSampler(
      args.seed, reuse=args.reuse, sleep_prob=args.sleep_prob)
  if args.policy == "dreamer":
    policy = DreamerPolicy(args.checkpoint, passthrough, args.seed, out)
  else:
    policy = RandomPolicy(args.seed + 1)
  write_batch_info(out, "record_state_clips", args, passthrough, seed=args.seed,
                   policy=policy.name)

  coverage = {name: collections.Counter() for name in crafter_states.FACTORS}
  deaths = asleep = written = 0
  try:
    with open(out / "manifest.jsonl", "a") as manifest:
      for i in range(args.clips):
        spec, env, start = sampler.sample()
        frames, actions, states, died = play(env, policy, length)
        clip_id = f"{run_tag}_{i:05d}"

        up = [upscale(f, args.scale) for f in frames]
        write_mp4(clips_dir / f"{clip_id}.mp4", up, args.fps)
        public = {
            "clip_id": clip_id,
            "source": "sampled_state_rollout",
            "policy": policy.name,
            "env": {"name": "crafter", "frame_size_px": list(frames[0].shape[:2])},
            "fps": args.fps,
            "n_frames": len(frames),
            "video_size_px": list(up[0].shape[:2]),
            "actions": actions,
            "action_names": ACTION_NAMES,
        }
        (clips_dir / f"{clip_id}.json").write_text(json.dumps(public, indent=1))
        private = {"clip_id": clip_id, "spec": dataclasses.asdict(spec),
                   "start": start, "died": died, "frames": states}
        (private_dir / f"{clip_id}.json").write_text(json.dumps(private))
        manifest.write(json.dumps({"clip_id": clip_id,
                                   "mp4": f"clips/{clip_id}.mp4",
                                   "json": f"clips/{clip_id}.json"}) + "\n")
        manifest.flush()

        for name, value in dataclasses.asdict(spec).items():
          coverage[name][str(value)] += 1
        deaths += died
        asleep += start["sleeping"]
        written += 1
  except KeyboardInterrupt:
    print("interrupted")
  finally:
    report = {
        "clips": written,
        "died_during_clip": deaths,
        "started_asleep": asleep,
        "specs_rejected": len(sampler.rejected),
        "factors": {name: dict(sorted(c.items())) for name, c in coverage.items()},
    }
    (out / "coverage.json").write_text(json.dumps(report, indent=1))
    print(f"done: {written} clips ({deaths} ended in death, "
          f"{len(sampler.rejected)} unrealizable specs redrawn) -> {out}")


if __name__ == "__main__":
  main()
