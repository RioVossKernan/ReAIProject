"""Neon Postgres access for the clip store (psycopg 3)."""

from __future__ import annotations

import pathlib
import uuid

import psycopg
from psycopg.types.json import Jsonb

SCHEMA_SQL = pathlib.Path(__file__).with_name("schema.sql")

BATCH_COLUMNS = (
    "batch_id", "recorder", "args", "seed", "policy", "world_model_checkpoint",
    "git_commit", "git_dirty", "host", "slurm_job_id", "action_names", "recorded_at")
CLIP_COLUMNS = (
    "clip_id", "batch_id", "local_name", "source", "video_key", "sidecar_key",
    "ground_truth_key", "video_bytes", "video_sha256", "n_frames", "fps", "width",
    "height", "frame_size", "actions", "held_action", "group_key", "split", "died")
STATE_COLUMNS = (
    "clip_id", "stage", "health", "food", "drink", "energy", "daytime", "scene",
    "stations", "creature", "facing", "started_asleep", "crafter_seed",
    "crafter_episode", "start_step", "achievements_start", "achievements_gained")
CAPTION_COLUMNS = ("clip_id", "captioner", "notes", "samples", "settings", "source_run")


def _insert(schema, table, columns):
  names = ", ".join(columns)
  values = ", ".join(f"%({c})s" for c in columns)
  return f"insert into {schema}.{table} ({names}) values ({values})"


class Database:
  """One connection; every method commits its own transaction."""

  def __init__(self, config):
    self.schema = config.schema  # validated in config.load
    # prepare_threshold=None: Neon's pooled endpoint runs PgBouncer, which does
    # not keep server-side prepared statements between transactions.
    self.conn = psycopg.connect(config.database_url, prepare_threshold=None)

  def close(self):
    self.conn.close()

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  def init_schema(self):
    with self.conn.transaction():
      if self.schema != "public":  # needs CREATE on the database; public always exists
        self.conn.execute(f"create schema if not exists {self.schema}")
      self.conn.execute(SCHEMA_SQL.read_text().replace("{schema}", self.schema))

  def delete_batches(self, batch_ids):
    """Delete batches and, by cascade, their clips and ground truth rows.

    S3 objects are left in place.
    """
    with self.conn.transaction():
      self.conn.execute(
          f"delete from {self.schema}.clip_batches where batch_id = any(%s)",
          ([uuid.UUID(str(b)) for b in batch_ids],))

  def upsert_batch(self, batch):
    row = {c: batch.get(c) for c in BATCH_COLUMNS}
    row["args"] = Jsonb(row["args"] or {})
    updates = ", ".join(f"{c} = excluded.{c}" for c in BATCH_COLUMNS[1:])
    with self.conn.transaction():
      self.conn.execute(
          _insert(self.schema, "clip_batches", BATCH_COLUMNS)
          + f" on conflict (batch_id) do update set {updates}, status = 'ingesting'",
          row)

  def clip_ids(self, batch_id) -> set:
    rows = self.conn.execute(
        f"select clip_id from {self.schema}.clips where batch_id = %s", (batch_id,))
    ids = {r[0] for r in rows}
    self.conn.commit()
    return ids

  def insert_clips(self, clips, states):
    """Insert clip rows and their ground truth; existing clips are left alone."""
    with self.conn.transaction(), self.conn.cursor() as cur:
      cur.executemany(
          _insert(self.schema, "clips", CLIP_COLUMNS) + " on conflict do nothing",
          [{c: row[c] for c in CLIP_COLUMNS} for row in clips])
      if states:
        cur.executemany(
            _insert(self.schema, "clip_states", STATE_COLUMNS) + " on conflict do nothing",
            [{c: row[c] for c in STATE_COLUMNS} for row in states])

  def link_pairs(self, pairs):
    """Set paired_clip_id for (clip_id, paired_clip_id) pairs whose partner exists."""
    if not pairs:
      return
    with self.conn.transaction(), self.conn.cursor() as cur:
      cur.executemany(
          f"update {self.schema}.clips set paired_clip_id = %s "
          f"where clip_id = %s and exists "
          f"(select 1 from {self.schema}.clips where clip_id = %s)",
          [(paired, clip, paired) for clip, paired in pairs])

  def finish_batch(self, batch_id) -> int:
    with self.conn.transaction():
      n = self.conn.execute(
          f"update {self.schema}.clip_batches set status = 'complete', n_clips = "
          f"(select count(*) from {self.schema}.clips where batch_id = %s) "
          f"where batch_id = %s returning n_clips", (batch_id, batch_id)).fetchone()[0]
    return n

  def insert_captions(self, rows):
    """Insert caption rows; a clip that already has one for the captioner keeps it."""
    with self.conn.transaction(), self.conn.cursor() as cur:
      cur.executemany(
          _insert(self.schema, "clip_captions", CAPTION_COLUMNS) + " on conflict do nothing",
          [{**{c: row[c] for c in CAPTION_COLUMNS}, "settings": Jsonb(row["settings"])}
           for row in rows])
