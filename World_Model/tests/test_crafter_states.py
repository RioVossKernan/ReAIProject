"""Tests for crafter_states.py and record_state_clips.py (CPU only, no DreamerV3).

  python -m pytest -q World_Model/tests
"""

import collections
import dataclasses
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crafter_states as cs  # noqa: E402


@pytest.fixture(scope="module")
def realized():
  sampler = cs.StateSampler(seed=0, reuse=5)
  return sampler, [sampler.sample() for _ in range(150)]


def test_daylight_matches_crafter():
  env = cs.crafter.Env(seed=0)
  env.reset()
  for step in range(0, cs.DAY_LENGTH, 7):
    env._step = step
    env._update_time()
    assert env._world.daylight == pytest.approx(cs.daylight(step))
  assert all(cs.DAYTIME_STEPS.values())


def test_box_count_matches_brute_force():
  mask = np.random.default_rng(0).random((12, 10)) < 0.3
  counts = cs._box_count(mask, 2, 1)
  for x in range(12):
    for y in range(10):
      assert counts[x, y] == mask[max(0, x - 2):x + 3, max(0, y - 1):y + 2].sum()


def test_sampler_is_uniform_over_allowed_values():
  rng = np.random.default_rng(1)
  specs = [cs.sample_spec(rng) for _ in range(14000)]
  stages = collections.Counter(s.stage for s in specs)
  expected = len(specs) / len(cs.STAGES)
  assert all(abs(n - expected) < 0.1 * expected for n in stages.values())
  for spec in specs:
    assert cs.STAGE_INDEX[spec.stage] >= cs.STAGE_INDEX[cs.STATION_STAGE[spec.stations]]
  # Given the stage, every allowed station option is equally likely.
  late = collections.Counter(s.stations for s in specs if s.stage == "diamond")
  assert max(late.values()) < 1.25 * min(late.values())


def test_realized_states_match_their_specs(realized):
  sampler, samples = realized
  rx, ry = sampler.radius
  for spec, env, start in samples:
    world, player = env._world, env._player
    pos = tuple(player.pos)
    terrain = cs._Terrain(world, sampler.radius)
    assert world[pos][0] in cs.constants.walkable
    assert tuple(player.facing) == cs.FACING[spec.facing]

    stage = cs.STAGES[spec.stage]
    inv = player.inventory
    assert [inv[k] for k in ("health", "food", "drink", "energy")] == [
        spec.health, spec.food, spec.drink, spec.energy]
    assert all(inv[tool] == 1 for tool in stage.tools)
    unlocked = {a for a, n in player.achievements.items() if n}
    assert set(stage.achievements) <= unlocked == env._unlocked

    low, high = cs._LIGHT_BANDS[spec.daytime]
    assert low <= world.daylight < high

    nearby, _ = world.nearby(player.pos, 1)
    assert all(s in nearby for s in cs.STATIONS[spec.stations])

    in_view = [o for o in world.objects if o is not player
               and abs(o.pos[0] - pos[0]) <= rx and abs(o.pos[1] - pos[1]) <= ry]
    if spec.creature == "none":
      assert not in_view
    else:
      assert len(in_view) == 1
      kind = {"cow": cs.objects.Cow, "zombie": cs.objects.Zombie,
              "skeleton": cs.objects.Skeleton}.get(spec.creature, cs.objects.Plant)
      assert isinstance(in_view[0], kind)
      if spec.creature in cs.PLANTS:
        assert in_view[0].ripe == (spec.creature == "ripe_plant")

    # Stations only replace walkable ground, which breaks no scene except
    # "grassland" (all grass in view), where they are the only other tiles.
    if spec.scene == "grassland":
      assert terrain.in_view("grass", "table", "furnace")[pos] == terrain.view_area
    else:
      assert cs.SCENES[spec.scene](terrain)[pos]


def test_realized_states_cover_every_value(realized):
  _, samples = realized
  seen = collections.defaultdict(set)
  for spec, _, _ in samples:
    for name in ("stage", "daytime", "scene", "stations", "creature"):
      seen[name].add(getattr(spec, name))
  assert seen["stage"] == set(cs.STAGES)
  assert seen["daytime"] == set(cs.DAYTIME_STEPS)
  assert seen["scene"] == set(cs.SCENES)
  assert seen["stations"] == set(cs.STATIONS)
  assert seen["creature"] == set(cs.CREATURES)


def test_crafting_works_from_a_built_state():
  sampler = cs.StateSampler(seed=3)
  spec = cs.Spec("furnace", 9, 9, 9, 9, "day", "mountain", "table_furnace", "none", "up")
  env, _ = sampler.realize(spec)
  env._player.inventory.update(wood=1, coal=1, iron=1)
  env.step(cs.constants.actions.index("make_iron_pickaxe"))
  assert env._player.inventory["iron_pickaxe"] == 1
  assert env._player.achievements["make_iron_pickaxe"] == 1


def test_sleep_prob_controls_sleeping_starts():
  tired = cs.Spec("start", 9, 9, 9, 3, "night", "forest", "none", "none", "up")
  rested = dataclasses.replace(tired, energy=9)
  always = cs.StateSampler(seed=4, sleep_prob=1.0)
  assert always.realize(tired)[0]._player.sleeping
  assert not always.realize(rested)[0]._player.sleeping
  assert not cs.StateSampler(seed=4, sleep_prob=0.0).realize(tired)[0]._player.sleeping


def test_random_policy_never_sleeps():
  import record_state_clips
  policy = record_state_clips.RandomPolicy(seed=0)
  sleep = cs.constants.actions.index("sleep")
  assert sleep not in {policy(None, 0.0, False) for _ in range(2000)}


def test_record_state_clips_end_to_end(tmp_path, monkeypatch):
  pytest.importorskip("av")
  import record_state_clips
  monkeypatch.setattr(sys, "argv", [
      "record_state_clips.py", f"--out={tmp_path}", "--clips=4", "--seed=5",
      "--reuse=2"])
  record_state_clips.main()

  manifest = [json.loads(l) for l in (tmp_path / "manifest.jsonl").read_text().splitlines()]
  assert len(manifest) == 4
  for entry in manifest:
    public = json.loads((tmp_path / entry["json"]).read_text())
    private = json.loads((tmp_path / "private" / f"{entry['clip_id']}.json").read_text())
    assert (tmp_path / entry["mp4"]).stat().st_size > 0
    assert len(public["actions"]) == public["n_frames"] == len(private["frames"]) <= 30
    assert "spec" not in public and "achievements" not in json.dumps(public)
    assert private["frames"][0]["inventory"]["health"] == private["spec"]["health"]
  coverage = json.loads((tmp_path / "coverage.json").read_text())
  assert coverage["clips"] == 4
  assert sum(coverage["factors"]["stage"].values()) == 4
