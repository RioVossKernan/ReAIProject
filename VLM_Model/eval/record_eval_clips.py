"""Record state-sampled clips whose ground truth also says what is on screen.

Runs World_Model/record_state_clips.py unchanged (same flags, same outputs),
except that each frame in private/<id>.json also gets a "view": the materials
and creatures in the 9x7 tiles above the inventory, and the items the inventory
shows. score_vlm.py checks VLM notes against it.

--render_size N renders the game at N x N instead of Crafter's 64 x 64. At 64 px
each of the 9 tiles across is 7 px, smaller than the 16 px sprites, so sprite
detail is lost before --scale upscales it; at 576 (with --scale=1) every sprite
pixel shows as a 4 x 4 block. Night noise draws from the world's RNG per pixel,
so night clips play out differently at different sizes; specs do not change.
With --policy=dreamer the agent still sees the 64 x 64 render it was trained on.

    python VLM_Model/eval/record_eval_clips.py --out=eval_clips --clips=100 --seed=0
    python VLM_Model/eval/record_eval_clips.py --out=eval_clips_576 --clips=100 --seed=0 \
        --render_size=576 --scale=1
"""

import argparse
import collections
import json
import pathlib
import sys

WORLD_MODEL = pathlib.Path(__file__).resolve().parents[2] / "World_Model"
sys.path.insert(0, str(WORLD_MODEL))
import crafter_states  # noqa: E402
import record_state_clips  # noqa: E402

GRID = (9, 7)  # crafter.Env(view=(9, 9)) minus the two inventory rows
_describe = crafter_states.describe


def view(env):
  """Materials, creatures and inventory items visible in the frame env renders."""
  world, player = env._world, env._player
  x0, y0 = player.pos[0] - GRID[0] // 2, player.pos[1] - GRID[1] // 2
  materials, creatures = set(), collections.Counter()
  for x in range(x0, x0 + GRID[0]):
    for y in range(y0, y0 + GRID[1]):
      material, obj = world[x, y]
      if material:
        materials.add(material)
      if obj is not None and obj is not player:
        creatures[obj.texture] += 1  # cow, zombie, skeleton, arrow-*, plant, plant-ripe
  items = sorted(k for k, v in player.inventory.items() if v > 0)
  return {"materials": sorted(materials), "creatures": dict(creatures), "items": items}


def describe(env):
  state = _describe(env)
  state["view"] = view(env)
  return state


def render_at(size):
  """Make every crafter.Env render at size x size unless told otherwise.

  A DreamerV3 policy (--policy=dreamer) still gets the 64 x 64 render it was trained on.
  """
  env_cls = crafter_states.crafter.Env
  init = env_cls.__init__

  def __init__(self, *args, **kwargs):
    kwargs.setdefault("size", (size, size))
    init(self, *args, **kwargs)
  env_cls.__init__ = __init__

  play, current = record_state_clips.play, {}

  def play_keeping_env(env, policy, length):
    current["env"] = env
    return play(env, policy, length)
  record_state_clips.play = play_keeping_env

  call = record_state_clips.DreamerPolicy.__call__

  def call_at_64(self, image, reward, is_first):
    if image.shape[0] != 64:
      image = current["env"].render((64, 64))
    return call(self, image, reward, is_first)
  record_state_clips.DreamerPolicy.__call__ = call_at_64


if __name__ == "__main__":
  ap = argparse.ArgumentParser(add_help=False)
  ap.add_argument("--render_size", type=int)
  args, rest = ap.parse_known_args()
  sys.argv[1:] = rest  # the rest goes to record_state_clips
  if args.render_size:
    render_at(args.render_size)
  crafter_states.describe = describe  # record_state_clips.play looks it up at call time
  record_state_clips.main()
  # Record the render size in batch.json too (the clip store keeps it with the batch).
  out = argparse.ArgumentParser(add_help=False)
  out.add_argument("--out")
  batch = pathlib.Path(out.parse_known_args(rest)[0].out) / "batch.json"
  if batch.exists():
    info = json.loads(batch.read_text())
    info["args"]["render_size"] = args.render_size or 64
    info["args"]["ground_truth_view"] = True  # private/ frames carry "view"
    batch.write_text(json.dumps(info, indent=1))
