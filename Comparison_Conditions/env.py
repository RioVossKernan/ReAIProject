"""Pin the real simulator to the repository's vendored Crafter."""
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "World_Model" / "crafter-main"))

import crafter
import numpy as np

ACTIONS = tuple(crafter.constants.actions)
INVENTORY = tuple(crafter.constants.items)
PLACED = ("table", "furnace", "plant")
MATERIALS = tuple(crafter.constants.materials)
TOOLS = tuple(key for key in INVENTORY if key.endswith(("pickaxe", "sword")))


class ComparisonCrafter(crafter.Env):
    def _balance_chunk(self, chunk, objects):
        # Object hashes depend on memory addresses. Keep the same population
        # rules while ordering candidates by their stable world insertion slots.
        ordered = [obj for obj in self._world.objects if obj in objects]
        super()._balance_chunk(chunk, ordered)


def new_game(seed, length):
    return ComparisonCrafter(seed=seed, length=length, reward=False)


def snapshot(game):
    # Copy the whole graph together to preserve player/world/RNG aliases.
    return copy.deepcopy(game)


def transition(game, action):
    frame, _, done, info = game.step(action)
    return frame, bool(done), info


def state(game):
    """Fresh scalar-only reward state. Counters and raw game objects stay private."""
    player = game._player
    x, y = player.pos
    tiles = {
        (dx, dy): game._world[(x + dx, y + dy)]
        for dx in range(-3, 4)
        for dy in range(-3, 4)
    }
    result = {key: int(player.inventory[key]) for key in INVENTORY}
    for key in PLACED:
        result["near_" + key] = sum(
            (material == key or (key == "plant" and isinstance(obj, crafter.objects.Plant)))
            and max(abs(dx), abs(dy)) <= 1
            for (dx, dy), (material, obj) in tiles.items()
        )
    for key in MATERIALS:
        result["distance_" + key] = min(
            (abs(dx) + abs(dy) for (dx, dy), (material, _) in tiles.items() if material == key),
            default=99,
        )
    return result


def verify_replay(expected, actual):
    frame, done, info = expected
    other_frame, other_done, other_info = actual
    if (
        not np.array_equal(frame, other_frame)
        or done != other_done
        or info["inventory"] != other_info["inventory"]
        or info["achievements"] != other_info["achievements"]
        or not np.array_equal(info["semantic"], other_info["semantic"])
        or not np.array_equal(info["player_pos"], other_info["player_pos"])
    ):
        raise RuntimeError("Crafter replay diverged from a restored snapshot")
