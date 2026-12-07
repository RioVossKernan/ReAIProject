"""IDs, S3 keys, splits and ground-truth rows: the clip store's naming rules.

Everything here is deterministic, so re-ingesting a folder gives the same IDs
and keys, and a clip's split never changes.
"""

from __future__ import annotations

import hashlib
import uuid

VERSION = "v1"
SPLITS = (("train", 90), ("val", 5), ("test", 5))  # percent


def clip_id(batch_id, local_name) -> uuid.UUID:
  """Stable ID of a clip: the same folder always gives the same IDs."""
  return uuid.uuid5(uuid.UUID(str(batch_id)), local_name)


def video_key(source, batch_id, clip):
  return f"clips/{VERSION}/{source}/{batch_id}/{clip}.mp4"


def sidecar_key(source, batch_id, clip):
  return f"clips/{VERSION}/{source}/{batch_id}/{clip}.json"


def ground_truth_key(batch_id, clip):
  return f"ground-truth/{VERSION}/{batch_id}/{clip}.json"


def batch_key(batch_id, name):
  return f"batches/{VERSION}/{batch_id}/{name}"


def partner_name(meta):
  """Local name of a dream's real clip, or a real clip's dream (dream_clips.py)."""
  if "paired_real_clip_id" in meta:
    return f"real/clips/{meta['paired_real_clip_id']}"
  if "paired_dream_clip_id" in meta:
    return f"dream/clips/{meta['paired_dream_clip_id']}"
  return None


def group_key(meta, private=None):
  """The world a clip came from. Clips from one world share a split, so near-
  duplicates (a reused sampler world, a dream and its real twin, probes from the
  same start) never land on both sides of a train/test split."""
  if private:
    start = private["start"]
    return f"crafter:{start['crafter_seed']}:{start['crafter_episode']}"
  env = meta["env"]
  return f"rollout:{env['seed']}:{env['episode_index']}"


def split(group) -> str:
  bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
  for name, percent in SPLITS:
    if bucket < percent:
      return name
    bucket -= percent
  raise AssertionError("SPLITS must add up to 100")


def state_row(clip, private) -> dict:
  """The clip_states row for a sampled-state clip's private ground truth."""
  spec, start, frames = private["spec"], private["start"], private["frames"]
  gained = set(frames[-1]["achievements"]) - set(start["achievements"])
  return {
      "clip_id": clip,
      **{k: spec[k] for k in ("stage", "health", "food", "drink", "energy", "daytime",
                              "scene", "stations", "creature", "facing")},
      "started_asleep": bool(start.get("sleeping", False)),
      "crafter_seed": start["crafter_seed"],
      "crafter_episode": start["crafter_episode"],
      "start_step": start["step"],
      "achievements_start": sorted(start["achievements"]),
      "achievements_gained": sorted(gained),
  }
