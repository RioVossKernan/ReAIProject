"""Roll out a trained DreamerV3 policy in Crafter and save labeled 2-second clips.

Each clip is an MP4 plus a JSON sidecar listing the action taken on every frame.
The sidecar deliberately omits rewards and achievements: SCALAR_PLAN says
achievements are for evaluation only and must never reach the VLM.

Usage (Mac, CPU; the default platform in configs.yaml is cuda):
  PYTHONHASHSEED=0 python World_Model/record_clips.py \
      --checkpoint=<run>/logdir/ckpt --out=/tmp/clips_test --episodes=2 \
      --jax.platform=cpu

Usage (Oscar container):
  python World_Model/record_clips.py --checkpoint=<run>/logdir/ckpt \
      --out=$REAI_RUN_DIR/clips --episodes=50

--checkpoint may be the logdir/ckpt folder (uses its `latest` file), a
checkpoint folder itself (contains agent.pkl), or the run's logdir.
Any extra --dotted.flags are passed to DreamerV3's config parser.
"""

import argparse
import datetime
import json
import os
import pathlib
import sys
import time

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
DREAMERV3_PATH = SCRIPT_DIR / "dreamerv3-main"
sys.path.insert(0, str(DREAMERV3_PATH))
sys.path.insert(0, str(DREAMERV3_PATH / "dreamerv3"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import av  # noqa: E402
import crafter  # noqa: E402
import elements  # noqa: E402
import embodied  # noqa: E402
import numpy as np  # noqa: E402
import ruamel.yaml as yaml  # noqa: E402
from dreamerv3 import main as dreamer_main  # noqa: E402


def resolve_checkpoint(path):
  """Return (checkpoint folder containing agent.pkl, run dir holding config.yaml).

  Two layouts are supported:
  - a training run: <run>/ckpt/latest names <run>/ckpt/<id>/ (run dir = <run>)
  - a flat folder (e.g. a GitHub release): <dir>/agent.pkl with config.yaml beside it
  """
  p = pathlib.Path(path)
  for candidate in (p, p / "ckpt"):
    latest = candidate / "latest"
    if latest.exists():
      folder = candidate / latest.read_text().strip()
      return _require_done(folder), candidate.parent
  if (p / "agent.pkl").exists():
    return _require_done(p), p
  raise FileNotFoundError(f"no checkpoint found under {path}")


def _require_done(folder):
  """elements.checkpoint.load() refuses folders without a `done` marker."""
  if not (folder / "done").exists():
    raise FileNotFoundError(
        f"{folder} has no `done` marker (training writes it last). "
        f"If the save finished, create it with: touch {folder}/done")
  return folder


def build_config(passthrough, seed, logdir, run_dir):
  """Config for the model that produced the checkpoint.

  The weights only load into the architecture they were trained with, so the
  config.yaml that training saved in the run dir is the base. Flags given on
  this command line (e.g. --jax.platform=cpu) override it. Without a saved
  config, fall back to the Crafter preset.
  """
  saved = run_dir / "config.yaml"
  if saved.exists():
    base = elements.Config(
        yaml.YAML(typ="safe").load(elements.Path(saved).read()))
    other = elements.Flags(base).parse(passthrough)
    config = other
  else:
    print(f"no config.yaml in {run_dir}; using the crafter preset")
    configs = yaml.YAML(typ="safe").load(
        elements.Path(DREAMERV3_PATH / "dreamerv3" / "configs.yaml").read())
    parsed, other_flags = elements.Flags(configs=["crafter"]).parse_known(passthrough)
    config = elements.Config(configs["defaults"])
    for name in parsed.configs:
      config = config.update(configs[name])
    config = elements.Flags(config).parse(other_flags)
  return config.update(logdir=str(logdir), seed=seed)


def write_mp4(path, frames, fps):
  """Encode a list of HxWx3 uint8 RGB frames as H.264 (yuv420p)."""
  container = av.open(str(path), mode="w")
  stream = container.add_stream("libx264", rate=fps)
  stream.width = frames[0].shape[1]
  stream.height = frames[0].shape[0]
  stream.pix_fmt = "yuv420p"
  for frame in frames:
    for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
      container.mux(packet)
  for packet in stream.encode():
    container.mux(packet)
  container.close()


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--episodes", type=int, default=10,
                  help="number of complete episodes to roll out")
  ap.add_argument("--max_steps", type=int, default=0,
                  help="stop after this many env steps in total (0 = no cap)")
  ap.add_argument("--max_seconds", type=float, default=0,
                  help="stop after this much wall-clock time (0 = no limit); "
                       "the unfinished episode is flushed so its clips are kept")
  ap.add_argument("--checkpoint_id", default="",
                  help="provenance string written to each sidecar "
                       "(default: the checkpoint folder name)")
  ap.add_argument("--clip_seconds", type=float, default=2.0)
  ap.add_argument("--fps", type=int, default=15)
  ap.add_argument("--scale", type=int, default=4,
                  help="nearest-neighbour upscale factor for the MP4 (64px -> 256px at 4)")
  ap.add_argument("--seed", type=int, default=0)
  args, passthrough = ap.parse_known_args()

  out = pathlib.Path(args.out)
  clips_dir = out / "clips"
  clips_dir.mkdir(parents=True, exist_ok=True)
  ckpt, run_dir = resolve_checkpoint(args.checkpoint)
  run_tag = f"{datetime.datetime.now():%Y%m%dT%H%M%S}_s{args.seed}"
  clip_len = round(args.clip_seconds * args.fps)
  action_names = list(crafter.constants.actions)

  config = build_config(passthrough, args.seed, out / "agent", run_dir)
  agent = dreamer_main.make_agent(config)
  cp = elements.Checkpoint()
  cp.agent = agent
  cp.load(str(ckpt), keys=["agent"])
  print(f"Loaded agent from {ckpt}")

  manifest = open(out / "manifest.jsonl", "a")
  stats = {"clips": 0, "episodes": 0, "steps": 0}

  def save_episode(frames, actions, episode_index):
    # The last frame of an episode has no action (it is masked), so only
    # frames 0..n-2 can be labeled.
    labeled = len(frames) - 1
    for k in range(labeled // clip_len):
      start = k * clip_len
      clip_frames = frames[start:start + clip_len]
      clip_actions = actions[start:start + clip_len]
      up = [np.repeat(np.repeat(f, args.scale, 0), args.scale, 1)
            for f in clip_frames]
      clip_id = f"{run_tag}_ep{episode_index:04d}_c{k:03d}"
      write_mp4(clips_dir / f"{clip_id}.mp4", up, args.fps)
      sidecar = {
          "clip_id": clip_id,
          "source": "policy_rollout",
          "world_model_checkpoint": args.checkpoint_id or ckpt.name,
          "env": {"name": "crafter", "frame_size_px": [64, 64],
                  "seed": args.seed, "episode_index": episode_index,
                  "start_step": start},
          "fps": args.fps,
          "n_frames": clip_len,
          "video_size_px": [up[0].shape[0], up[0].shape[1]],
          "actions": [int(a) for a in clip_actions],
          "action_names": action_names,
      }
      (clips_dir / f"{clip_id}.json").write_text(json.dumps(sidecar, indent=1))
      manifest.write(json.dumps({"clip_id": clip_id,
                                 "mp4": f"clips/{clip_id}.mp4",
                                 "json": f"clips/{clip_id}.json"}) + "\n")
      manifest.flush()
      stats["clips"] += 1
    print(f"episode {episode_index}: {len(frames)} steps, {labeled // clip_len} clips")

  state = {"frames": [], "actions": [], "episodes": 0}

  def on_step(tran, worker):
    state["frames"].append(np.array(tran["image"], dtype=np.uint8))
    state["actions"].append(-1 if tran["is_last"] else int(tran["action"]))
    stats["steps"] += 1
    if tran["is_last"]:
      save_episode(state["frames"], state["actions"], state["episodes"])
      state["episodes"] += 1
      stats["episodes"] += 1
      state["frames"], state["actions"] = [], []

  env_fn = lambda: dreamer_main.make_env(config, 0, seed=args.seed)
  driver = embodied.Driver([env_fn], parallel=False)
  driver.on_step(on_step)
  policy = lambda carry, obs: agent.policy(carry, obs, mode="eval")
  driver.reset(agent.init_policy)

  t0 = time.time()
  try:
    while state["episodes"] < args.episodes:
      if args.max_steps and stats["steps"] >= args.max_steps:
        print(f"stopping at max_steps={args.max_steps} before finishing all episodes")
        break
      if args.max_seconds and time.time() - t0 >= args.max_seconds:
        print(f"stopping at max_seconds={args.max_seconds}")
        break
      driver(policy, steps=1)
  except KeyboardInterrupt:
    print("interrupted; saving the unfinished episode")
  finally:
    # Keep clips from the episode in progress. Its last frame has a valid
    # action, but save_episode drops the final frame, so only complete
    # 30-frame windows are written.
    if len(state["frames"]) > clip_len:
      save_episode(state["frames"], state["actions"], state["episodes"])
    manifest.close()
    print(f"done: {stats['episodes']} complete episodes, {stats['steps']} steps, "
          f"{stats['clips']} clips -> {clips_dir}")


if __name__ == "__main__":
  main()
