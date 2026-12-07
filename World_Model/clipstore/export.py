"""Turn database queries into VLM-ready JSONL datasets, and download their videos."""

from __future__ import annotations

import concurrent.futures
import json
import pathlib
import urllib.parse
import urllib.request

PUBLIC = ("clip_id", "source", "split", "n_frames", "fps", "width", "height",
          "actions", "held_action", "paired_clip_id")
STATE = ("stage", "health", "food", "drink", "energy", "daytime", "scene", "stations",
         "creature", "facing", "started_asleep", "achievements_start",
         "achievements_gained")


def export(db, bucket, out, split=None, sources=(), where=None, limit=None,
           presign=0, with_ground_truth=False) -> int:
  """Write one JSON line per matching clip. Returns the number of lines.

  `where` is a trusted SQL condition over the clips (c), clip_states (s) and
  clip_batches (b) tables, e.g. "s.stage = 'diamond' and s.daytime = 'night'".
  Ground truth is only included with with_ground_truth; never train the VLM on it.
  """
  conditions, params = [], []
  if split:
    conditions.append("c.split = %s")
    params.append(split)
  if sources:
    conditions.append("c.source::text = any(%s)")
    params.append(list(sources))
  if where:
    conditions.append(f"({where})")
  columns = [f"c.{c}" for c in PUBLIC] + [
      "c.video_key", "c.ground_truth_key", "b.action_names"] + [f"s.{c}" for c in STATE]
  query = (
      f"select {', '.join(columns)} from {db.schema}.clips c "
      f"join {db.schema}.clip_batches b using (batch_id) "
      f"left join {db.schema}.clip_states s using (clip_id) "
      + (f"where {' and '.join(conditions)} " if conditions else "")
      + "order by c.clip_id" + (" limit %s" if limit else ""))
  if limit:
    params.append(limit)

  def link(key):
    return bucket.presign(key, presign) if presign else bucket.uri(key)

  count = 0
  pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
  with open(out, "w") as f, db.conn.transaction(), \
       db.conn.cursor(name="clipstore_export") as cur:
    cur.itersize = 5000
    cur.execute(query, params)
    for values in cur:
      row = dict(zip([c.split(".")[1] for c in columns], values))
      line = {k: row[k] for k in PUBLIC}
      line["clip_id"] = str(line["clip_id"])
      if line["paired_clip_id"]:
        line["paired_clip_id"] = str(line["paired_clip_id"])
      line["source"] = str(line["source"])
      line["video"] = link(row["video_key"])
      line["action_names"] = row["action_names"]
      if with_ground_truth and row["ground_truth_key"]:
        line["ground_truth"] = link(row["ground_truth_key"])
        line["state"] = {k: row[k] for k in STATE}
      f.write(json.dumps(line) + "\n")
      count += 1
  return count


def fetch(bucket, dataset, cache, workers=16) -> int:
  """Download every video in a dataset JSONL to cache/<clip_id>.mp4 (skips existing)."""
  cache = pathlib.Path(cache)
  cache.mkdir(parents=True, exist_ok=True)
  lines = [json.loads(l) for l in pathlib.Path(dataset).read_text().splitlines() if l]

  def get(line):
    path = cache / f"{line['clip_id']}.mp4"
    if path.exists():
      return 0
    partial = path.with_suffix(".part")
    url = urllib.parse.urlparse(line["video"])
    if url.scheme == "s3":
      bucket.download(url.path.lstrip("/"), partial)
    else:
      urllib.request.urlretrieve(line["video"], partial)
    partial.rename(path)
    return 1

  with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    return sum(pool.map(get, lines))
