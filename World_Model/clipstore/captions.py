"""VLM captions for stored clips: which clips still need one, and storing the notes.

oscar/caption_clips.sh runs the three steps on Oscar:
  prepare   pick clips with no caption from CAPTIONER and download them in shards
  (caption  VLM_Model/eval/describe_clips.py writes <shard>.notes.json per shard)
  store     check each notes file was made with SETUP, then save one row per clip

A clip keeps its first caption from a captioner, so re-running only fills gaps.
"""

from __future__ import annotations

import json
import pathlib
import uuid

from VLM_Model.notes_to_summaries import drop_hedged

from . import export as export_lib
from . import layout

# The captioning setup that scored best on held-out clips (.claude/skills/caption-clips).
# A notes file is stored under CAPTIONER only if its header matches SETUP.
CAPTIONER = "qwen3-vl-32b-fp8/sprites-vote"
SETUP = {"model": "Qwen/Qwen3-VL-32B-Instruct-FP8", "num_frames": 30, "frame_size": 0,
         "legend": True, "strict": True, "samples": 3, "verify": False, "max_tokens": 1024,
         "sprites": "VLM_Model/eval/sprite_sheet.png"}


def uncaptioned(schema, captioner=CAPTIONER) -> str:
  """export() condition: clips with no caption from the captioner."""
  assert "'" not in captioner
  return (f"not exists (select 1 from {schema}.clip_captions k "
          f"where k.clip_id = c.clip_id and k.captioner = '{captioner}')")


def prepare(db, bucket, out, shard_size=100, sources=(), limit=None, workers=16) -> int:
  """Download the clips that need a caption to out/shards/NNN/<clip_id>.mp4.

  Writes out/shards/NNN.jsonl (the shard's export lines) next to each folder.
  Returns the number of clips.
  """
  shards = pathlib.Path(out) / "shards"
  shards.mkdir(parents=True, exist_ok=True)
  pending = pathlib.Path(out) / "pending.jsonl"
  export_lib.export(db, bucket, pending, sources=sources, where=uncaptioned(db.schema),
                    limit=limit)
  lines = pending.read_text().splitlines()
  for i, start in enumerate(range(0, len(lines), shard_size)):
    part = shards / f"{i:03d}.jsonl"
    part.write_text("\n".join(lines[start:start + shard_size]) + "\n")
    export_lib.fetch(bucket, part, shards / f"{i:03d}", workers)
  return len(lines)


def check_setup(header):
  wrong = {k: header.get(k) for k, v in SETUP.items() if header.get(k) != v}
  if wrong:
    raise ValueError(f"notes not made with the {CAPTIONER} setup: {wrong} (expected {SETUP})")


def rows_from_notes(path, batch=None) -> list[dict]:
  """Caption rows from a describe_clips.py notes file.

  Clips named <clip_id>.mp4 (from prepare) map directly; for older files named by
  their recording name, pass the clip store batch they were ingested as.
  """
  data = json.loads(pathlib.Path(path).read_text())
  check_setup(data)
  settings = {k: v for k, v in data.items() if k not in ("clips", "usage")}
  rows = []
  for clip in data["clips"]:
    stem = pathlib.Path(clip["clip"]).stem
    rows.append({
        "clip_id": layout.clip_id(batch, f"clips/{stem}") if batch else uuid.UUID(stem),
        "captioner": CAPTIONER, "notes": clip["notes"], "samples": clip.get("samples"),
        "settings": settings, "source_run": str(path)})
  return rows


def notes_files(paths) -> list[pathlib.Path]:
  """The given files, plus every *.notes.json inside the given directories."""
  out = []
  for p in map(pathlib.Path, paths):
    out += sorted(p.rglob("*.notes.json")) if p.is_dir() else [p]
  return out


def store(db, paths, batch=None) -> int:
  """Save the captions in the notes files. Returns the number of clips read."""
  n = 0
  for path in notes_files(paths):
    rows = rows_from_notes(path, batch)
    db.insert_captions(rows)
    print(f"{path}: {len(rows)} clips")
    n += len(rows)
  return n


def summaries(db, sources=(), captioner=CAPTIONER) -> list[dict]:
  """[{"id", "summary"}] for the rulebook generator, hedged lines dropped."""
  rows = db.conn.execute(
      f"select k.clip_id, k.notes from {db.schema}.clip_captions k "
      f"join {db.schema}.clips c using (clip_id) where k.captioner = %s "
      f"and (cardinality(%s::text[]) = 0 or c.source::text = any(%s)) order by k.clip_id",
      (captioner, list(sources), list(sources))).fetchall()
  db.conn.commit()
  out = [{"id": str(clip), "summary": drop_hedged(notes).strip()} for clip, notes in rows]
  return [r for r in out if r["summary"]]


def coverage(db, captioner=CAPTIONER) -> list[tuple]:
  """(source, clips, captioned) per clip source."""
  rows = db.conn.execute(
      f"select c.source::text, count(*), count(k.clip_id) from {db.schema}.clips c "
      f"left join {db.schema}.clip_captions k on k.clip_id = c.clip_id and k.captioner = %s "
      f"group by 1 order by 1", (captioner,)).fetchall()
  db.conn.commit()
  return rows
