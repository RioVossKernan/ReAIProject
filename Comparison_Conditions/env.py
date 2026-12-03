"""Pin the real simulator to the repository's vendored Crafter."""
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "World_Model" / "crafter-main"))

import crafter
import numpy as np

ACTIONS = tuple(crafter.constants.actions)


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
