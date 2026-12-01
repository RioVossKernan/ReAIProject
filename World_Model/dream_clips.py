"""Generate world-model "dream" clips and paired real clips from a DreamerV3 checkpoint.

For each start step t of a real episode (every --stride steps), the world model
is run forward without any real frames after t:

  frame 0  = decoder applied to the model's posterior at t (the model's
             reconstruction of the real start frame)
  frame k  = decoder applied to the imagined state after actions a_t..a_{t+k-1}

Default ("paired") mode dreams the same actions the real agent took, and saves
the real game clip for the same window next to it (out/real/clips), so each
dream has a real counterpart with identical action labels.

--all_actions also dreams every one of the 17 actions held constant for the
whole clip. These are the "actions the agent rarely took" from the PDF; there is
no real counterpart, so they are labeled source "world_model_probe".

Usage (Mac, CPU):
  python World_Model/dream_clips.py --checkpoint=dreamer-ckpt --out=dreams_out \
      --episodes=1 --jax.platform=cpu

Outputs (under --out):
  dream/clips/<id>.mp4 + .json      world-model clips (+ probes with --all_actions)
  real/clips/<id>.mp4 + .json       real-game clips with the same actions (paired mode)
  manifest.jsonl                    one line per clip
"""

import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))
import record_clips as rc  # noqa: E402  (sets up sys.path for DreamerV3)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import ninjax as nj  # noqa: E402
import numpy as np  # noqa: E402

dreamer_main = rc.dreamer_main
elements = rc.elements


def make_dream_fn(model):
  """Impure function, wrapped with nj.pure so it runs with the policy parameters."""

  def dream(dyn_carry, dec_carry, actions, reset):
    feat = {"deter": dyn_carry["deter"], "stoch": dyn_carry["stoch"]}
    dec_carry, _, recons = model.dec(dec_carry, feat, reset, training=False, single=True)
    frames = [recons["image"].pred()]
    for k in range(1, actions.shape[0]):
      act = {"action": actions[k - 1:k]}
      dyn_carry, (feat, _) = model.dyn.imagine(
          dyn_carry, act, 1, training=False, single=True)
      dec_carry, _, recons = model.dec(dec_carry, feat, reset, training=False, single=True)
      frames.append(recons["image"].pred())
    return jnp.stack(frames)  # (H, 1, 64, 64, 3) floats in [0, 1]

  return dream


def batch_carry(tree):
  """The policy returns carries split per environment: each leaf is a list with
  one entry per env, and each entry lacks the batch dimension. Restore (1, ...)."""
  if isinstance(tree, dict):
    return {k: batch_carry(v) for k, v in tree.items()}
  if isinstance(tree, list):
    return jax.device_put(np.stack([np.asarray(x) for x in tree]))
  return tree


def to_uint8(frames):
  """(H, 1, 64, 64, 3) float -> list of (64, 64, 3) uint8, as the report() code does."""
  x = np.asarray(frames)[:, 0]
  x = np.clip(x * 255, 0, 255).astype(np.uint8)
  return list(x)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--episodes", type=int, default=1)
  ap.add_argument("--stride", type=int, default=30,
                  help="start a dream every this many real steps")
  ap.add_argument("--clip_seconds", type=float, default=2.0)
  ap.add_argument("--fps", type=int, default=15)
  ap.add_argument("--scale", type=int, default=4)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--all_actions", action="store_true",
                  help="also dream each of the 17 actions held for the whole clip")
  args, passthrough = ap.parse_known_args()

  out = pathlib.Path(args.out)
  dream_dir, real_dir = out / "dream" / "clips", out / "real" / "clips"
  dream_dir.mkdir(parents=True, exist_ok=True)
  real_dir.mkdir(parents=True, exist_ok=True)
  ckpt, run_dir = rc.resolve_checkpoint(args.checkpoint)
  clip_len = round(args.clip_seconds * args.fps)
  action_names = list(rc.crafter.constants.actions)
  run_tag = f"{datetime.datetime.now():%Y%m%dT%H%M%S}_s{args.seed}"

  config = rc.build_config(passthrough, args.seed, out / "agent", run_dir)
  agent = dreamer_main.make_agent(config)
  cp = elements.Checkpoint()
  cp.agent = agent
  cp.load(str(ckpt), keys=["agent"])
  print(f"Loaded agent from {ckpt}")
  rc.write_batch_info(out, "dream_clips", args, passthrough, seed=args.seed,
                      policy="dreamer", world_model_checkpoint=ckpt.name)

  model = agent.model
  # jit compiles the constants inside the model code; eager calls would copy
  # them host-to-device, which JAX blocks here.
  pure_dream = jax.jit(nj.pure(make_dream_fn(model)))
  reset_flag = jax.device_put(np.zeros((1,), bool))
  env = dreamer_main.make_env(config, 0, seed=args.seed)
  manifest = open(out / "manifest.jsonl", "a")
  stats = {"dreams": 0, "real": 0, "probes": 0}

  def write_clip(folder, clip_id, frames_u8, actions, source, extra, episode, start):
    up = [np.repeat(np.repeat(f, args.scale, 0), args.scale, 1) for f in frames_u8]
    rc.write_mp4(folder / f"{clip_id}.mp4", up, args.fps)
    sidecar = {
        "clip_id": clip_id,
        "source": source,
        "world_model_checkpoint": ckpt.name,
        "env": {"name": "crafter", "frame_size_px": [64, 64], "seed": args.seed,
                "episode_index": episode, "start_step": start},
        "fps": args.fps,
        "n_frames": len(actions),
        "video_size_px": [up[0].shape[0], up[0].shape[1]],
        "actions": [int(a) for a in actions],
        "action_names": action_names,
        **extra,
    }
    (folder / f"{clip_id}.json").write_text(json.dumps(sidecar, indent=1))
    manifest.write(json.dumps({"clip_id": clip_id, "source": source,
                               "mp4": f"{folder.parent.name}/clips/{clip_id}.mp4",
                               "json": f"{folder.parent.name}/clips/{clip_id}.json"}) + "\n")
    manifest.flush()

  for episode in range(args.episodes):
    # ---- real rollout with the trained policy, saving model state every stride steps
    carry = agent.init_policy(1)
    obs = env.step({"action": np.zeros((), np.int32), "reset": np.ones((), bool)})
    frames, actions, snaps = [], [], {}
    t = 0
    while True:
      obs_b = {k: np.asarray(v)[None] for k, v in obs.items() if not k.startswith("log/")}
      carry, acts, _ = agent.policy(carry, obs_b, mode="eval")
      a = int(np.asarray(acts["action"])[0])
      frames.append(np.asarray(obs["image"], np.uint8))
      if t % args.stride == 0:
        snaps[t] = (carry[1], carry[2])  # dyn and dec carries after observing frame t
      if obs["is_last"]:
        actions.append(-1)
        break
      actions.append(a)
      obs = env.step({"action": np.asarray(a, np.int32), "reset": np.asarray(False)})
      t += 1
    n = len(frames)
    print(f"episode {episode}: {n} real steps")

    # ---- dreams from each start whose window has valid actions
    for start in sorted(snaps):
      if start + clip_len - 1 > n - 2:
        continue
      dyn_c, dec_c = batch_carry(snaps[start][0]), batch_carry(snaps[start][1])
      window = actions[start:start + clip_len]
      seed = args.seed * 100003 + start
      clip_id = f"{run_tag}_ep{episode:04d}_t{start:05d}"

      _, dream = pure_dream(agent.policy_params, dyn_c, dec_c,
                            jax.device_put(np.asarray(window, np.int32)), reset_flag, seed=jax.device_put(np.array([seed, seed], np.uint32)),
                            )
      write_clip(dream_dir, clip_id, to_uint8(dream), window, "world_model_dream",
                 {"frame_0": "decoded posterior of the real start frame",
                  "frames_1_on": "imagined from the same actions the real agent took",
                  "paired_real_clip_id": clip_id},
                 episode, start)
      stats["dreams"] += 1

      write_clip(real_dir, clip_id, [f for f in frames[start:start + clip_len]],
                 window, "policy_rollout", {"paired_dream_clip_id": clip_id},
                 episode, start)
      stats["real"] += 1

      if args.all_actions:
        for a in range(len(action_names)):
          held = [a] * clip_len
          _, probe = pure_dream(agent.policy_params, dyn_c, dec_c,
                                jax.device_put(np.asarray(held, np.int32)), reset_flag, seed=jax.device_put(np.array([seed + a + 1] * 2, np.uint32)),
                                )
          probe_id = f"{clip_id}_a{a:02d}"
          write_clip(dream_dir, probe_id, to_uint8(probe), held, "world_model_probe",
                     {"held_action": a, "held_action_name": action_names[a],
                      "frame_0": "decoded posterior of the real start frame",
                      "frames_1_on": "imagined with the action held constant"},
                     episode, start)
          stats["probes"] += 1

  manifest.close()
  print(f"done: {stats['dreams']} dreams, {stats['real']} paired real clips, "
        f"{stats['probes']} probes -> {out}")


if __name__ == "__main__":
  main()
