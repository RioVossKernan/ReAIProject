"""Sample Crafter start states uniformly over the situations a player can be in.

Crafter's raw state space is far too large to enumerate, so "uniform" is defined
over the factors that decide what a clip can show:

  stage      progress along the tech tree, from bare hands to diamonds
  vitals     health 1-9; food, drink and energy 0-9
  daytime    day, twilight or night
  scene      the terrain in view: grassland, forest, lake, beach, mountain,
             cave, or visible coal / iron / diamond / lava
  stations   none, a table, or a table and furnace within crafting reach
  creature   none, a cow, zombie, skeleton, sapling or ripe plant in view
  facing     the direction the player faces

`sample_spec` draws the factors in that order, each uniformly over the values
the game allows given the earlier ones (a furnace needs stone, so it is only
offered once the player has stone tools). Every stage is therefore equally
likely, however hard it is to reach in normal play.

`realize` builds the sampled state by editing Crafter directly. Terrain is never
painted: the player is moved to a real spot in a generated world whose
surroundings match the scene, and only the things a player could have done
there are added (placed stations, a planted sapling, the inventory and
achievements of the stage). Worlds without a matching spot are discarded, so
rare scenes are not under-sampled. A spec that no world can satisfy is redrawn.

Crafter keeps this state in private attributes (`env._player`, `env._world`,
`env._step`). They are stable in the pinned Crafter version.
"""

import copy
import dataclasses
import math
import pathlib
import sys

import numpy as np

try:
  import crafter
except ImportError:  # outside the team image, use the vendored copy
  sys.path.insert(0, str(pathlib.Path(__file__).parent / "crafter-main"))
  import crafter
from crafter import constants, objects


# ---------------------------------------------------------------- the factors

@dataclasses.dataclass(frozen=True)
class Stage:
  name: str
  achievements: tuple  # unlocked on the way to this stage
  tools: tuple         # tools held at this stage
  counts: dict         # item -> inclusive (low, high) count


def _build_stages():
  ladder = [
      ("start", (), (), {}),
      ("wood", ("collect_wood",), (), {"wood": (1, 9)}),
      ("wood_tools", ("place_table", "make_wood_pickaxe"), ("wood_pickaxe",),
       {"wood": (0, 9)}),
      ("stone_tools", ("collect_stone", "make_stone_pickaxe"), ("stone_pickaxe",),
       {"stone": (0, 9)}),
      ("furnace", ("place_furnace", "collect_coal"), (), {"coal": (0, 9)}),
      ("iron_tools", ("collect_iron", "make_iron_pickaxe"), ("iron_pickaxe",),
       {"iron": (0, 9)}),
      ("diamond", ("collect_diamond",), (), {"diamond": (1, 9)}),
  ]
  achievements, tools, counts = (), (), {}
  for name, new_achievements, new_tools, new_counts in ladder:
    achievements += new_achievements
    tools += new_tools
    counts = {**counts, **new_counts}
    yield Stage(name, achievements, tools, counts)


STAGES = {stage.name: stage for stage in _build_stages()}
STAGE_INDEX = {name: i for i, name in enumerate(STAGES)}

# Optional progress a player at a stage may or may not have made, each with
# probability 1/2: achievement -> (earliest stage, item it leaves behind).
EXTRAS = {
    "collect_drink": ("start", None),
    "collect_sapling": ("start", None),
    "eat_cow": ("start", None),
    "defeat_zombie": ("start", None),
    "defeat_skeleton": ("start", None),
    "wake_up": ("start", None),
    "make_wood_sword": ("wood_tools", "wood_sword"),
    "place_stone": ("stone_tools", None),
    "make_stone_sword": ("stone_tools", "stone_sword"),
    "make_iron_sword": ("iron_tools", "iron_sword"),
}

DAY_LENGTH = 300


def daylight(step):
  """Crafter's light level at a step (copied from crafter.Env._update_time)."""
  progress = (step / DAY_LENGTH) % 1 + 0.3
  return 1 - abs(math.cos(math.pi * progress)) ** 3


_LIGHT_BANDS = {"night": (0.0, 0.3), "twilight": (0.3, 0.7), "day": (0.7, 1.1)}
DAYTIME_STEPS = {
    name: tuple(s for s in range(DAY_LENGTH) if low <= daylight(s) < high)
    for name, (low, high) in _LIGHT_BANDS.items()}

FACING = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}

STATIONS = {"none": (), "table": ("table",), "table_furnace": ("table", "furnace")}
STATION_STAGE = {"none": "start", "table": "wood", "table_furnace": "stone_tools"}

# creature -> (material it stands on, constructor(world, pos, player, rng))
CREATURES = {
    "none": None,
    "cow": ("grass", lambda world, pos, player, rng: objects.Cow(world, pos)),
    "zombie": ("grass", lambda world, pos, player, rng: objects.Zombie(world, pos, player)),
    "skeleton": ("path", lambda world, pos, player, rng: objects.Skeleton(world, pos, player)),
    "sapling": ("grass", lambda world, pos, player, rng: _plant(world, pos, rng, ripe=False)),
    "ripe_plant": ("grass", lambda world, pos, player, rng: _plant(world, pos, rng, ripe=True)),
}
PLANTS = ("sapling", "ripe_plant")


def _plant(world, pos, rng, ripe):
  plant = objects.Plant(world, pos)
  plant.grown = int(rng.integers(301, 601) if ripe else rng.integers(0, 301))
  return plant


# scene -> standing tiles whose surroundings match it, given a _Terrain
SCENES = {
    "grassland": lambda t: t.on("grass") & (t.in_view("grass") == t.view_area),
    "forest": lambda t: t.next_to("tree"),
    "lake": lambda t: t.next_to("water"),
    "beach": lambda t: t.on("sand"),
    "mountain": lambda t: t.on("grass", "sand") & t.next_to("stone"),
    "cave": lambda t: t.on("path") & (
        2 * t.in_view("stone", "coal", "iron", "diamond", "lava") >= t.view_area),
    "coal": lambda t: t.in_view("coal") > 0,
    "iron": lambda t: t.in_view("iron") > 0,
    "diamond": lambda t: t.in_view("diamond") > 0,
    "lava": lambda t: t.in_view("lava") > 0,
}


def _creature_options(values):
  if values["scene"] in ("grassland", "cave"):  # their views lack path / grass
    blocked = "path" if values["scene"] == "grassland" else "grass"
    return tuple(c for c, need in CREATURES.items() if need is None or need[0] != blocked)
  return tuple(CREATURES)


# Sampled in this order. A callable gets the values drawn so far.
FACTORS = {
    "stage": tuple(STAGES),
    "health": tuple(range(1, 10)),
    "food": tuple(range(10)),
    "drink": tuple(range(10)),
    "energy": tuple(range(10)),
    "daytime": tuple(DAYTIME_STEPS),
    "scene": tuple(SCENES),
    "stations": lambda v: tuple(
        s for s, need in STATION_STAGE.items()
        if STAGE_INDEX[v["stage"]] >= STAGE_INDEX[need]),
    "creature": _creature_options,
    "facing": tuple(FACING),
}


@dataclasses.dataclass(frozen=True)
class Spec:
  stage: str
  health: int
  food: int
  drink: int
  energy: int
  daytime: str
  scene: str
  stations: str
  creature: str
  facing: str


def sample_spec(rng):
  """Draw each factor uniformly over the values allowed by the earlier ones."""
  values = {}
  for name, options in FACTORS.items():
    choices = options(values) if callable(options) else options
    values[name] = choices[rng.integers(len(choices))]
  return Spec(**values)


# ------------------------------------------------------- finding a location

def _box_count(mask, rx, ry):
  """For every tile, the number of True tiles in the (2rx+1) x (2ry+1) box around it."""
  w, h = mask.shape
  c = np.pad(mask.astype(np.int32), ((rx + 1, rx), (ry + 1, ry))).cumsum(0).cumsum(1)
  dx, dy = 2 * rx + 1, 2 * ry + 1
  return c[dx:dx + w, dy:dy + h] - c[:w, dy:dy + h] - c[dx:dx + w, :h] + c[:w, :h]


class _Terrain:
  """Material masks of one world, for vectorized searches over standing tiles."""

  def __init__(self, world, radius):
    self._mat = world._mat_map
    self._ids = world._mat_ids
    self.radius = radius
    self.view_area = (2 * radius[0] + 1) * (2 * radius[1] + 1)

  def on(self, *materials):
    return np.isin(self._mat, [self._ids[m] for m in materials])

  def in_view(self, *materials):
    return _box_count(self.on(*materials), *self.radius)

  def next_to(self, *materials):
    mask, near = self.on(*materials), np.zeros(self._mat.shape, bool)
    near[1:] |= mask[:-1]
    near[:-1] |= mask[1:]
    near[:, 1:] |= mask[:, :-1]
    near[:, :-1] |= mask[:, 1:]
    return near

  def interior(self):
    """Tiles far enough from the edge that the whole view is inside the world."""
    rx, ry = self.radius
    mask = np.zeros(self._mat.shape, bool)
    mask[rx:-rx, ry:-ry] = True
    return mask


def _candidates(terrain, spec):
  """Standing tiles that match the scene and have room for the stations and creature."""
  walkable = terrain.on(*constants.walkable)
  ok = walkable & terrain.interior() & SCENES[spec.scene](terrain)
  stations = STATIONS[spec.stations]
  if stations:
    placeable = terrain.on(*constants.place["table"]["where"])
    room = _box_count(placeable, 1, 1) - placeable  # crafting reach, minus own tile
    ok &= room >= len(stations)
  if spec.creature != "none":
    material = CREATURES[spec.creature][0]
    ground = terrain.on(material)
    # Station tiles may take some of the creature's ground, so ask for spare.
    ok &= terrain.in_view(material) - ground >= 1 + len(stations)
  return np.argwhere(ok)


def _tiles(world, center, radius, materials, exclude):
  """Tiles within `radius` of center made of `materials`, minus `exclude`."""
  (cx, cy), (rx, ry) = center, radius
  ids = [world._mat_ids[m] for m in materials]
  return [
      (x, y)
      for x in range(cx - rx, cx + rx + 1)
      for y in range(cy - ry, cy + ry + 1)
      if world._mat_map[x, y] in ids and (x, y) not in exclude]


# ---------------------------------------------------------- building a state

def _inventory_and_achievements(spec, rng):
  stage = STAGES[spec.stage]
  inventory = {name: 0 for name in constants.items}
  inventory.update(health=spec.health, food=spec.food, drink=spec.drink,
                   energy=spec.energy)
  for tool in stage.tools:
    inventory[tool] = 1
  for item, (low, high) in stage.counts.items():
    inventory[item] = int(rng.integers(low, high + 1))
  achievements = set(stage.achievements)
  for achievement, (first, item) in EXTRAS.items():
    if STAGE_INDEX[spec.stage] >= STAGE_INDEX[first] and rng.random() < 0.5:
      achievements.add(achievement)
      if item:
        inventory[item] = 1
  achievements.update(f"place_{s}" for s in STATIONS[spec.stations])
  if spec.creature in PLANTS:
    achievements.update(("collect_sapling", "place_plant"))
  if "collect_sapling" in achievements:
    inventory["sapling"] = int(rng.integers(0, 10))
  return inventory, achievements


def _build(env, spec, pos, rng, radius):
  """Edit a freshly generated env into the state described by spec, at pos."""
  world, player = env._world, env._player
  pos = tuple(int(v) for v in pos)
  margin = (radius[0] + 2, radius[1] + 2)  # also clear creatures about to walk in
  for obj in world.objects:
    offset = np.abs(obj.pos - pos)
    if obj is not player and offset[0] <= margin[0] and offset[1] <= margin[1]:
      world.remove(obj)
  if tuple(player.pos) != pos:
    world.move(player, pos)
  player.facing = FACING[spec.facing]

  taken = {pos}
  stations = {}
  near = _tiles(world, pos, (1, 1), constants.place["table"]["where"], taken)
  for name, i in zip(STATIONS[spec.stations],
                     rng.permutation(len(near))[:len(STATIONS[spec.stations])]):
    world[near[i]] = name
    stations[name] = list(near[i])
    taken.add(near[i])

  creature = None
  if spec.creature != "none":
    material, make = CREATURES[spec.creature]
    ground = _tiles(world, pos, radius, (material,), taken)
    tile = ground[rng.integers(len(ground))]
    world.add(make(world, tile, player, rng))
    creature = list(tile)

  inventory, achievements = _inventory_and_achievements(spec, rng)
  player.inventory = inventory
  player.achievements = {a: int(a in achievements) for a in constants.achievements}
  # Hidden timers that decide when the next vital ticks; within Crafter's ranges.
  player._hunger = float(rng.uniform(0, 25))
  player._thirst = float(rng.uniform(0, 20))
  player._fatigue = float(rng.uniform(0, 30))
  player._recover = float(rng.uniform(-15, 25))
  player._last_health = player.health
  env._last_health = player.health
  env._unlocked = set(achievements)  # no reward for progress made "before" the clip
  steps = DAYTIME_STEPS[spec.daytime]
  env._step = steps[rng.integers(len(steps))]
  env._update_time()

  return {
      "crafter_seed": int(env._seed),
      "crafter_episode": int(env._episode),
      "step": int(env._step),
      "player_pos": list(pos),
      "stations": stations,
      "creature_pos": creature,
      "achievements": sorted(achievements),
  }


class StateSampler:
  """Draws specs and realizes them in generated worlds.

  Generating a world takes about 0.5 s and copying one about 1 ms, so each world
  is reused for `reuse` clips, every clip starting from a pristine copy.
  """

  def __init__(self, seed, reuse=10, max_worlds=10, sleep_prob=0.1):
    self._rng = np.random.default_rng(seed)
    self._env = crafter.Env(seed=seed)
    self._reuse = reuse
    self._max_worlds = max_worlds
    self._sleep_prob = sleep_prob
    self._pristine = None
    self._uses = 0
    self.radius = tuple(int(r) for r in self._env._local_view._grid // 2)
    self.rejected = []  # specs no world could satisfy

  def _world(self, fresh):
    if fresh or self._pristine is None or self._uses >= self._reuse:
      self._env.reset()
      self._pristine = copy.deepcopy(self._env)
      self._uses = 0
    self._uses += 1
    return copy.deepcopy(self._pristine)

  def realize(self, spec):
    """Return (env, start info) in the state spec describes, or None.

    With probability sleep_prob a tired player (energy below max) starts asleep.
    Sleep is not a uniform factor because a sleeping player ignores input and
    the screen goes dark until energy refills, so sleep clips look alike.
    """
    for attempt in range(self._max_worlds):
      env = self._world(fresh=attempt > 0)
      found = _candidates(_Terrain(env._world, self.radius), spec)
      if len(found):
        pos = found[self._rng.integers(len(found))]
        start = _build(env, spec, pos, self._rng, self.radius)
        tired = spec.energy < constants.items["energy"]["max"]
        env._player.sleeping = start["sleeping"] = bool(
            tired and self._rng.random() < self._sleep_prob)
        return env, start
    return None

  def sample(self):
    """Return (spec, env, start info) for a uniformly drawn, realizable spec."""
    while True:
      spec = sample_spec(self._rng)
      built = self.realize(spec)
      if built:
        return (spec, *built)
      self.rejected.append(spec)


def describe(env):
  """Ground-truth player state for one frame."""
  player = env._player
  return {
      "inventory": {k: int(v) for k, v in player.inventory.items()},
      "achievements": sorted(a for a, n in player.achievements.items() if n),
      "pos": [int(v) for v in player.pos],
      "facing": list(player.facing),
      "sleeping": bool(player.sleeping),
      "daylight": round(float(env._world.daylight), 3),
  }
