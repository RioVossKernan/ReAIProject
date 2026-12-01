"""Tests for World_Model/clipstore. S3 is mocked with moto.

  python -m pytest -q World_Model/tests
  CLIPSTORE_TEST_DB=1 python -m pytest -q World_Model/tests  # also uses Neon

The Neon test reads DATABASE_URL from the environment or the repo .env, works
in a temporary schema and drops it afterwards.
"""

import collections
import json
import os
import pathlib
import sys
import uuid

import numpy as np
import pytest

WORLD_MODEL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORLD_MODEL))
sys.path.insert(0, str(WORLD_MODEL.parent))
from World_Model.clipstore import config, export, ingest, layout  # noqa: E402

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")


# ------------------------------------------------------------------ fixtures

def _write_clip(out, folder, name, meta, actions, scale=4):
  from clip_io import upscale, write_mp4
  path = out / folder
  path.mkdir(parents=True, exist_ok=True)
  frames = [upscale(np.full((64, 64, 3), 10 * i, np.uint8), scale) for i in range(len(actions))]
  write_mp4(path / f"{name}.mp4", frames, 15)
  sidecar = {"clip_id": name, "fps": 15, "n_frames": len(actions),
             "video_size_px": [64 * scale, 64 * scale], "actions": actions,
             "action_names": ["noop"] * 17, **meta}
  (path / f"{name}.json").write_text(json.dumps(sidecar))
  with open(out / "manifest.jsonl", "a") as f:
    f.write(json.dumps({"clip_id": name, "mp4": f"{folder}/{name}.mp4",
                        "json": f"{folder}/{name}.json"}) + "\n")


def _env(episode, start):
  return {"name": "crafter", "frame_size_px": [64, 64], "seed": 3,
          "episode_index": episode, "start_step": start}


@pytest.fixture(scope="module")
def sampled_dir(tmp_path_factory):
  """Real output of record_state_clips.py."""
  import record_state_clips
  out = tmp_path_factory.mktemp("sampled")
  argv = sys.argv
  sys.argv = ["record_state_clips.py", f"--out={out}", "--clips=5", "--seed=9", "--reuse=2"]
  try:
    record_state_clips.main()
  finally:
    sys.argv = argv
  return out


@pytest.fixture
def rollout_dir(tmp_path):
  """record_clips.py layout: two episodes, no batch.json (like older folders)."""
  for episode in range(2):
    for k in range(2):
      _write_clip(tmp_path, "clips", f"run_ep{episode:04d}_c{k:03d}",
                  {"source": "policy_rollout", "world_model_checkpoint": "dreamer-100k-v1",
                   "env": _env(episode, 30 * k)}, [1, 2, 3])
  return tmp_path


@pytest.fixture
def dream_dir(tmp_path):
  """dream_clips.py layout: a dream, its real twin (same local id) and a probe."""
  env = _env(0, 0)
  _write_clip(tmp_path, "dream/clips", "run_ep0000_t00000",
              {"source": "world_model_dream", "env": env,
               "paired_real_clip_id": "run_ep0000_t00000"}, [5, 5, 1])
  _write_clip(tmp_path, "real/clips", "run_ep0000_t00000",
              {"source": "policy_rollout", "env": env,
               "paired_dream_clip_id": "run_ep0000_t00000"}, [5, 5, 1])
  _write_clip(tmp_path, "dream/clips", "run_ep0000_t00000_a05",
              {"source": "world_model_probe", "env": env, "held_action": 5}, [5, 5, 5])
  return tmp_path


class FakeDatabase:
  """In-memory stand-in with the same interface as clipstore.db.Database."""

  schema = "public"

  def __init__(self):
    self.batches, self.clips, self.states = {}, {}, {}

  def upsert_batch(self, batch):
    self.batches[batch["batch_id"]] = {**batch, "status": "ingesting"}

  def clip_ids(self, batch_id):
    return {c for c, row in self.clips.items() if str(row["batch_id"]) == str(batch_id)}

  def insert_clips(self, clips, states):
    for row in clips:
      self.clips.setdefault(row["clip_id"], dict(row))
    for row in states:
      self.states.setdefault(row["clip_id"], dict(row))

  def link_pairs(self, pairs):
    for clip, paired in pairs:
      if paired in self.clips:
        self.clips[clip]["paired_clip_id"] = paired

  def finish_batch(self, batch_id):
    batch = self.batches[uuid.UUID(str(batch_id))]
    batch["status"] = "complete"
    return len(self.clip_ids(batch_id))


@pytest.fixture
def bucket(monkeypatch):
  from World_Model.clipstore.s3 import Bucket
  monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
  monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
  with moto.mock_aws():
    boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="test-bucket")
    cfg = config.Config(database_url="", bucket="test-bucket", region="us-east-1",
                        aws_access_key_id="test", aws_secret_access_key="test")
    yield Bucket(cfg)


def _keys(bucket):
  pages = bucket.client.get_paginator("list_objects_v2").paginate(Bucket=bucket.name)
  return {o["Key"] for page in pages for o in page.get("Contents", [])}


# --------------------------------------------------------------- unit tests

def test_env_file_handles_ampersands_and_quotes(tmp_path):
  env = tmp_path / ".env"
  env.write_text("# comment\n\nDATABASE_URL=postgresql://u:p@h/db?sslmode=require&x=1\n"
                 "export S3_BUCKET='my-bucket'\nAWS_REGION=\"us-east-1\"\n")
  values = config.read_env_file(env)
  assert values["DATABASE_URL"].endswith("sslmode=require&x=1")
  assert values["S3_BUCKET"] == "my-bucket"
  assert values["AWS_REGION"] == "us-east-1"


def test_config_rejects_unsafe_schema_names(tmp_path):
  env = tmp_path / ".env"
  env.write_text("DATABASE_URL=postgresql://x\nS3_BUCKET=b\n")
  assert config.load(env, "clipstore_test_1").schema == "clipstore_test_1"
  with pytest.raises(ValueError):
    config.load(env, "public; drop table clips")
  assert "postgresql" not in repr(config.load(env))


def test_ids_are_deterministic_and_splits_are_90_5_5():
  batch = uuid.uuid4()
  assert layout.clip_id(batch, "clips/a") == layout.clip_id(str(batch), "clips/a")
  assert layout.clip_id(batch, "clips/a") != layout.clip_id(batch, "clips/b")
  counts = collections.Counter(layout.split(f"crafter:0:{i}") for i in range(20000))
  assert abs(counts["train"] / 20000 - 0.90) < 0.01
  assert abs(counts["val"] / 20000 - 0.05) < 0.01
  assert abs(counts["test"] / 20000 - 0.05) < 0.01


def test_prepare_sampled_clips(sampled_dir):
  batch = ingest.read_batch(sampled_dir)
  assert batch["recorder"] == "record_state_clips" and batch["policy"] == "random"
  for clip in ingest.scan(sampled_dir):
    p = ingest.prepare(batch["batch_id"], clip)
    private = json.loads(clip.ground_truth.read_text())
    assert p.row["source"] == "sampled_state_rollout"
    assert p.row["group_key"] == (f"crafter:{private['start']['crafter_seed']}:"
                                  f"{private['start']['crafter_episode']}")
    assert p.row["ground_truth_key"].startswith(f"ground-truth/v1/{batch['batch_id']}/")
    assert p.state["stage"] == private["spec"]["stage"]
    assert len(p.objects) == 3
    public = json.loads(p.objects[1][1])
    assert public["clip_id"] == str(p.row["clip_id"]) and "spec" not in public


def test_prepare_links_dreams_to_real_clips_and_shares_their_split(dream_dir):
  batch = ingest.read_batch(dream_dir)
  assert batch["recorder"] == "dream_clips"
  prepared = {c.local_name: ingest.prepare(batch["batch_id"], c)
              for c in ingest.scan(dream_dir)}
  dream = prepared["dream/clips/run_ep0000_t00000"]
  real = prepared["real/clips/run_ep0000_t00000"]
  probe = prepared["dream/clips/run_ep0000_t00000_a05"]
  assert dream.pair == (dream.row["clip_id"], real.row["clip_id"])
  assert real.pair == (real.row["clip_id"], dream.row["clip_id"])
  assert probe.pair is None and probe.row["held_action"] == 5
  assert len({p.row["split"] for p in prepared.values()}) == 1
  assert dream.row["video_key"].startswith("clips/v1/world_model_dream/")


# --------------------------------------------------------- ingest with S3

@pytest.mark.parametrize("folder", ["sampled_dir", "rollout_dir", "dream_dir"])
def test_ingest_uploads_everything_once(folder, request, bucket):
  out = request.getfixturevalue(folder)
  db = FakeDatabase()
  first = ingest.ingest(out, db, bucket, workers=4, log=lambda *_: None)
  n = len(ingest.scan(out))
  assert first["uploaded"] == first["stored_in_batch"] == len(db.clips) == n
  keys = _keys(bucket)
  for row in db.clips.values():
    assert bucket.size(row["video_key"]) == row["video_bytes"]
    assert row["sidecar_key"] in keys
  assert any(k.startswith("batches/v1/") for k in keys)

  again = ingest.ingest(out, db, bucket, workers=4, log=lambda *_: None)
  assert again["uploaded"] == 0 and len(db.clips) == n


def test_ingest_delete_local_keeps_the_batch_record(rollout_dir, bucket):
  db = FakeDatabase()
  summary = ingest.ingest(rollout_dir, db, bucket, workers=4, delete_local=True,
                          log=lambda *_: None)
  assert summary["deleted_local"] == 4
  assert not list(rollout_dir.glob("clips/*.mp4"))
  assert (rollout_dir / "batch.json").exists() and (rollout_dir / "manifest.jsonl").exists()


# ---------------------------------------------------------- live Neon test

@pytest.mark.skipif(not os.environ.get("CLIPSTORE_TEST_DB"),
                    reason="set CLIPSTORE_TEST_DB=1 to test against Neon")
def test_neon_ingest_and_export(sampled_dir, dream_dir, bucket, tmp_path):
  """Uses the real tables (public unless CLIPSTORE_SCHEMA is set) and deletes the
  test's own batches afterwards. S3 stays mocked."""
  from World_Model.clipstore.db import Database
  cfg = config.load()
  folders = (sampled_dir, dream_dir)
  batches = [ingest.read_batch(out)["batch_id"] for out in folders]
  mine = "c.batch_id in ({})".format(", ".join(f"'{b}'" for b in batches))
  with Database(cfg) as db:
    try:
      db.init_schema()
      db.init_schema()  # idempotent
      for out in folders:
        ingest.ingest(out, db, bucket, workers=4, log=lambda *_: None)
        assert ingest.ingest(out, db, bucket, workers=4, log=lambda *_: None)["uploaded"] == 0

      def count(sql):
        return db.conn.execute(sql.format(s=cfg.schema, mine=mine)).fetchone()[0]
      assert count("select count(*) from {s}.clip_states join {s}.clips c "
                   "using (clip_id) where {mine}") == 5
      assert count("select count(*) from {s}.clips c "
                   "where {mine} and paired_clip_id is not null") == 2
      db.conn.commit()

      dataset = tmp_path / "all.jsonl"
      assert export.export(db, bucket, dataset, where=mine) == 8
      lines = [json.loads(l) for l in dataset.read_text().splitlines()]
      assert all(l["video"].startswith("s3://test-bucket/clips/v1/") for l in lines)
      assert all("state" not in l for l in lines)
      private = tmp_path / "sampled.jsonl"
      export.export(db, bucket, private, sources=["sampled_state_rollout"], where=mine,
                    with_ground_truth=True)
      assert all("stage" in json.loads(l)["state"] for l in private.read_text().splitlines())
      assert export.fetch(bucket, dataset, tmp_path / "cache", workers=4) == 8
    finally:
      db.conn.rollback()
      db.delete_batches(batches)
