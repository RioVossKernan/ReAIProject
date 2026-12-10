"""Clip store: Crafter clips in S3, indexed in Neon Postgres.

Run from the repository root:
  python -m World_Model.clipstore check
  python -m World_Model.clipstore init-db
  python -m World_Model.clipstore ingest OUT_DIR [--delete-local]
  python -m World_Model.clipstore export --split train --out train.jsonl
  python -m World_Model.clipstore fetch train.jsonl --cache videos/
  python -m World_Model.clipstore caption-status
  python -m World_Model.clipstore caption-prepare WORK_DIR [--shard-size 100]
  python -m World_Model.clipstore caption-store WORK_DIR/shards
  python -m World_Model.clipstore caption-export --out summaries.json [--source S]

Settings come from the environment, else from --env-file (default: the repo's
.env): DATABASE_URL, S3_BUCKET, AWS_REGION, AWS_ACCESS_KEY_ID,
AWS_SECRET_ACCESS_KEY, and optionally CLIPSTORE_SCHEMA (default public).
"""

import argparse
import json
import pathlib
import sys

from . import captions as captions_lib
from . import config as config_lib
from . import export as export_lib
from . import ingest as ingest_lib
from .db import Database
from .s3 import Bucket


def cmd_check(cfg, args):
  ok = True
  try:
    with Database(cfg) as db:
      db.conn.execute("select 1")
      tables = {r[0] for r in db.conn.execute(
          "select table_name from information_schema.tables where table_schema = %s",
          (cfg.schema,))}
    print(f"database: ok (schema {cfg.schema}: "
          f"{'initialized' if 'clips' in tables else 'not initialized, run init-db'})")
  except Exception as error:  # report every failing check, not just the first
    ok = False
    print(f"database: FAILED ({type(error).__name__}: {error})")
  try:
    bucket = Bucket(cfg)
    key = "_healthcheck/check.txt"
    bucket.put(key, b"ok\n", "text/plain")
    assert bucket.size(key) == 3
    print(f"s3: ok (put and head on {bucket.uri(key)})")
  except Exception as error:
    ok = False
    print(f"s3: FAILED ({type(error).__name__}: {error})")
  return 0 if ok else 1


def cmd_init_db(cfg, args):
  with Database(cfg) as db:
    db.init_schema()
  print(f"schema {cfg.schema} is ready")
  return 0


def cmd_ingest(cfg, args):
  with Database(cfg) as db:
    for out_dir in args.out_dirs:
      ingest_lib.ingest(out_dir, db, Bucket(cfg, args.workers), workers=args.workers,
                        delete_local=args.delete_local)
  return 0


def cmd_export(cfg, args):
  with Database(cfg) as db:
    n = export_lib.export(db, Bucket(cfg), args.out, split=args.split,
                          sources=args.source or (), where=args.where, limit=args.limit,
                          presign=args.presign, with_ground_truth=args.with_ground_truth)
  print(f"wrote {n} clips to {args.out}")
  return 0


def cmd_fetch(cfg, args):
  n = export_lib.fetch(Bucket(cfg, args.workers), args.dataset, args.cache, args.workers)
  print(f"downloaded {n} videos to {args.cache}")
  return 0


def cmd_caption_status(cfg, args):
  with Database(cfg) as db:
    rows = captions_lib.coverage(db)
  print(f"captioner {captions_lib.CAPTIONER}")
  for source, clips, done in rows + [("total", sum(r[1] for r in rows), sum(r[2] for r in rows))]:
    print(f"  {source:<22} {done:>6} / {clips:<6} captioned, {clips - done} pending")
  return 0


def cmd_caption_prepare(cfg, args):
  with Database(cfg) as db:
    n = captions_lib.prepare(db, Bucket(cfg, args.workers), args.out_dir, args.shard_size,
                             args.source or (), args.limit, args.workers)
  print(f"{n} clips to caption in {args.out_dir}/shards")
  return 0


def cmd_caption_store(cfg, args):
  with Database(cfg) as db:
    n = captions_lib.store(db, args.notes, args.batch)
  print(f"stored captions for {n} clips (clips captioned before keep their caption)")
  return cmd_caption_status(cfg, args)


def cmd_caption_export(cfg, args):
  with Database(cfg) as db:
    rows = captions_lib.summaries(db, args.source or ())
  pathlib.Path(args.out).write_text(json.dumps(rows, indent=1))
  print(f"wrote {len(rows)} clip summaries to {args.out}")
  return 0


def main(argv=None):
  ap = argparse.ArgumentParser(prog="python -m World_Model.clipstore",
                               description=__doc__.split("\n")[0])
  ap.add_argument("--env-file", help="KEY=VALUE file with settings (default: repo .env)")
  ap.add_argument("--schema", help="Postgres schema (default: $CLIPSTORE_SCHEMA or public)")
  sub = ap.add_subparsers(dest="command", required=True)

  sub.add_parser("check", help="test the database connection and S3 upload rights")
  sub.add_parser("init-db", help="create the tables (safe to re-run)")

  p = sub.add_parser("ingest", help="upload recorder output folders and index them")
  p.add_argument("out_dirs", nargs="+")
  p.add_argument("--workers", type=int, default=16)
  p.add_argument("--delete-local", action="store_true",
                 help="delete each clip's local files once it is stored")

  p = sub.add_parser("export", help="write a JSONL dataset of stored clips")
  p.add_argument("--out", required=True)
  p.add_argument("--split", choices=("train", "val", "test"))
  p.add_argument("--source", action="append",
                 choices=("sampled_state_rollout", "policy_rollout",
                          "world_model_dream", "world_model_probe"))
  p.add_argument("--where", help="extra SQL condition over c (clips), s (clip_states), "
                                 "b (clip_batches), e.g. \"s.stage = 'diamond'\"")
  p.add_argument("--limit", type=int)
  p.add_argument("--presign", type=int, default=0, metavar="SECONDS",
                 help="give https links valid this long instead of s3:// URIs")
  p.add_argument("--with-ground-truth", action="store_true",
                 help="add private state; for evaluation, never as VLM input")

  p = sub.add_parser("fetch", help="download the videos of a dataset JSONL")
  p.add_argument("dataset")
  p.add_argument("--cache", required=True)
  p.add_argument("--workers", type=int, default=16)

  sources = ("sampled_state_rollout", "policy_rollout", "world_model_dream", "world_model_probe")
  sub.add_parser("caption-status", help="captioned and pending clips per source")
  p = sub.add_parser("caption-prepare", help="download clips with no caption, in shards")
  p.add_argument("out_dir")
  p.add_argument("--shard-size", type=int, default=100)
  p.add_argument("--source", action="append", choices=sources)
  p.add_argument("--limit", type=int)
  p.add_argument("--workers", type=int, default=16)
  p = sub.add_parser("caption-store", help="save describe_clips.py notes as captions")
  p.add_argument("notes", nargs="+", help=".notes.json files, or directories holding them")
  p.add_argument("--batch", help="clip store batch of notes named by recording name, "
                                 "not clip_id (the files in VLM_Model/eval/captions)")
  p = sub.add_parser("caption-export", help="write rulebook summaries of stored captions")
  p.add_argument("--out", required=True)
  p.add_argument("--source", action="append", choices=sources)

  args = ap.parse_args(argv)
  cfg = config_lib.load(args.env_file, args.schema)
  command = {"check": cmd_check, "init-db": cmd_init_db, "ingest": cmd_ingest,
             "export": cmd_export, "fetch": cmd_fetch,
             "caption-status": cmd_caption_status, "caption-prepare": cmd_caption_prepare,
             "caption-store": cmd_caption_store, "caption-export": cmd_caption_export}[args.command]
  return command(cfg, args)


if __name__ == "__main__":
  sys.exit(main())
