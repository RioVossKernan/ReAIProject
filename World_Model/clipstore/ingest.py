"""Upload a recorder's output folder to S3 and index it in Neon.

Works on the output of record_state_clips.py, record_clips.py and dream_clips.py.
Each clip's files are uploaded before its row is inserted, so every row points
at objects that exist. Clips already in the database are skipped, so re-running
after a crash or on a folder that grew only uploads what is missing.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import pathlib
import uuid

from . import layout

INGEST_CHUNK = 256


@dataclasses.dataclass
class LocalClip:
  local_name: str            # mp4 path in the output folder, without ".mp4"
  video: pathlib.Path
  sidecar: pathlib.Path
  ground_truth: pathlib.Path | None


@dataclasses.dataclass
class Prepared:
  row: dict
  state: dict | None
  objects: list              # (key, bytes, content type, S3 metadata)
  pair: tuple | None         # (clip_id, paired clip_id)


def scan(out_dir) -> list[LocalClip]:
  """The clips listed in out_dir/manifest.jsonl, in order, without duplicates."""
  out = pathlib.Path(out_dir)
  manifest = out / "manifest.jsonl"
  if not manifest.exists():
    raise FileNotFoundError(f"no manifest.jsonl in {out}")
  clips, seen = [], set()
  for line in manifest.read_text().splitlines():
    if not line.strip():
      continue
    entry = json.loads(line)
    local_name = entry["mp4"].removesuffix(".mp4")
    if local_name in seen:
      continue
    seen.add(local_name)
    private = out / "private" / f"{entry['clip_id']}.json"
    clips.append(LocalClip(local_name, out / entry["mp4"], out / entry["json"],
                           private if private.exists() else None))
  return clips


def read_batch(out_dir) -> dict:
  """batch.json written by the recorder, or one created now for older folders."""
  path = pathlib.Path(out_dir) / "batch.json"
  if path.exists():
    return json.loads(path.read_text())
  sidecars = [json.loads(c.sidecar.read_text()) for c in scan(out_dir)[:50]]
  sources = {s["source"] for s in sidecars}
  recorder = ("dream_clips" if "world_model_dream" in sources or "world_model_probe" in sources
              else "record_state_clips" if "sampled_state_rollout" in sources
              else "record_clips")
  batch = {
      "batch_id": str(uuid.uuid4()),
      "recorder": recorder,
      "args": {},
      "world_model_checkpoint": next(
          (s["world_model_checkpoint"] for s in sidecars if s.get("world_model_checkpoint")),
          None),
      "note": "created by clipstore ingest; the recorder wrote no batch.json",
  }
  path.write_text(json.dumps(batch, indent=1))
  return batch


def prepare(batch_id, clip: LocalClip) -> Prepared:
  """Build the rows and S3 objects for one clip. Pure apart from reading its files."""
  meta = json.loads(clip.sidecar.read_text())
  video = clip.video.read_bytes()
  source = meta["source"]
  clip_id = layout.clip_id(batch_id, clip.local_name)
  partner = layout.partner_name(meta)
  paired_id = layout.clip_id(batch_id, partner) if partner else None
  private = json.loads(clip.ground_truth.read_text()) if clip.ground_truth else None
  if len(meta["actions"]) != meta["n_frames"]:
    raise ValueError(f"{clip.sidecar}: {len(meta['actions'])} actions for "
                     f"{meta['n_frames']} frames")

  group = layout.group_key(meta, private)
  ids = {"clip_id": str(clip_id), "local_clip_id": meta["clip_id"],
         "batch_id": str(batch_id)}
  public = {**meta, **ids}
  for key in ("paired_real_clip_id", "paired_dream_clip_id"):
    if key in public:
      public[key] = str(paired_id)

  video_key = layout.video_key(source, batch_id, clip_id)
  sidecar_key = layout.sidecar_key(source, batch_id, clip_id)
  s3_meta = {"clip-id": str(clip_id), "batch-id": str(batch_id)}
  objects = [(video_key, video, "video/mp4", s3_meta),
             (sidecar_key, json.dumps(public, indent=1).encode(), "application/json", s3_meta)]
  ground_truth_key = None
  if private:
    ground_truth_key = layout.ground_truth_key(batch_id, clip_id)
    objects.append((ground_truth_key, json.dumps({**private, **ids}).encode(),
                    "application/json", s3_meta))

  height, width = meta["video_size_px"]
  row = {
      "clip_id": clip_id,
      "batch_id": uuid.UUID(str(batch_id)),
      "local_name": clip.local_name,
      "source": source,
      "video_key": video_key,
      "sidecar_key": sidecar_key,
      "ground_truth_key": ground_truth_key,
      "video_bytes": len(video),
      "video_sha256": hashlib.sha256(video).hexdigest(),
      "n_frames": meta["n_frames"],
      "fps": meta["fps"],
      "width": width,
      "height": height,
      "frame_size": meta["env"]["frame_size_px"][0],
      "actions": [int(a) for a in meta["actions"]],
      "held_action": meta.get("held_action"),
      "group_key": group,
      "split": layout.split(group),
      "died": private["died"] if private else None,
  }
  # clip_states rows describe sampled-state clips; other clips' ground truth only goes to S3.
  state = layout.state_row(clip_id, private) if private and "spec" in private else None
  return Prepared(row, state, objects, (clip_id, paired_id) if paired_id else None)


def ingest(out_dir, db, bucket, workers=16, delete_local=False, log=print) -> dict:
  out = pathlib.Path(out_dir)
  batch = read_batch(out)
  batch_id = batch["batch_id"]
  clips = scan(out)
  if not clips:
    raise ValueError(f"{out} has no clips")
  first = json.loads(clips[0].sidecar.read_text())
  db.upsert_batch({**batch, "batch_id": uuid.UUID(batch_id),
                   "action_names": first["action_names"],
                   "recorded_at": batch.get("created_at")})

  done = db.clip_ids(batch_id)
  todo = [c for c in clips if layout.clip_id(batch_id, c.local_name) not in done]
  log(f"batch {batch_id}: {len(clips)} clips, {len(clips) - len(todo)} already stored")

  def upload(clip):
    prepared = prepare(batch_id, clip)
    for key, body, content_type, metadata in prepared.objects:
      bucket.put(key, body, content_type, metadata)
    return prepared

  pairs = []
  with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    for start in range(0, len(todo), INGEST_CHUNK):
      prepared = list(pool.map(upload, todo[start:start + INGEST_CHUNK]))
      db.insert_clips([p.row for p in prepared], [p.state for p in prepared if p.state])
      pairs += [p.pair for p in prepared if p.pair]
      log(f"  stored {min(start + INGEST_CHUNK, len(todo))}/{len(todo)}")
  db.link_pairs(pairs)

  for name in ("batch.json", "coverage.json"):
    if (out / name).exists():
      bucket.put_json(layout.batch_key(batch_id, name), json.loads((out / name).read_text()))
  stored = db.finish_batch(batch_id)

  deleted = 0
  if delete_local:
    in_db = db.clip_ids(batch_id)
    for clip in clips:
      if layout.clip_id(batch_id, clip.local_name) in in_db:
        for path in (clip.video, clip.sidecar, clip.ground_truth):
          if path:
            path.unlink(missing_ok=True)
        deleted += 1
  summary = {"batch_id": batch_id, "local_clips": len(clips), "uploaded": len(todo),
             "stored_in_batch": stored, "deleted_local": deleted}
  log(f"done: {summary}")
  return summary
