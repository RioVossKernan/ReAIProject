"""Caption one frozen OSCAR assignment and store one 2-7B row per clip."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from .artifacts import save
from .evidence import decode
from .integrations import describe_archive

MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
SETTINGS = {"frame_size": 576, "chunk_frames": 4, "observation_tokens": 192}


def assignment(path, worker):
    plan = json.loads(path.read_text())
    selected = {}
    for category, entry in plan["categories"].items():
        for index, clip_id in enumerate(entry["clips"]):
            if index % 2 == worker - 1:
                uid = UUID(clip_id)
                if uid in selected:
                    raise ValueError(f"Duplicate clip ID in assignment: {uid}")
                selected[uid] = category
    return plan["captioner"], plan["split"], selected


def credentials(path):
    values = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and not key.startswith("#"):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            values[key.strip()] = value
    return {**values, **os.environ}


def caption_clip(bucket, bucket_name, video_key, frame_count, uid, output):
    if output.exists():
        return json.loads(output.read_text())["summary"]
    with TemporaryDirectory(prefix="frames-", dir=output.parent) as directory:
        work = Path(directory)
        video = work / "clip.mp4"
        bucket.download_file(bucket_name, video_key, str(video))
        frames = decode(video, range(frame_count), frame_count)
        public = work / "public"
        public.mkdir()
        names = []
        for index, frame in enumerate(frames):
            name = f"frame-{index:03d}.png"
            frame.save(public / name)
            names.append(name)
        examples = public / "examples.json"
        save(examples, [{"frames": names}])
        notes, = describe_archive(examples, SETTINGS)
        summary = "\n".join(
            f"Frames {note['frames'][0]} to {note['frames'][-1]}: {note['response']}"
            for note in notes
        )
        if sum(len(note["frames"]) for note in notes) != frame_count:
            raise ValueError("Caption omitted frames")
        save(output, {"id": str(uid), "summary": summary, "settings": {"model": MODEL, **SETTINGS}})
        return summary


def run(args):
    import boto3
    import psycopg
    from psycopg import sql
    from psycopg.types.json import Jsonb

    label, split, selected = assignment(args.plan, args.worker)
    config = credentials(args.env)
    schema = config.get("CLIPSTORE_SCHEMA") or "public"
    clips = sql.Identifier(schema, "clips")
    captions = sql.Identifier(schema, "clip_captions")
    inventory = sql.SQL("""
        SELECT c.clip_id, c.source, c.split, c.video_key, c.n_frames, k.clip_id IS NOT NULL
        FROM {} c LEFT JOIN {} k ON c.clip_id = k.clip_id AND k.captioner = %s
        WHERE c.clip_id = ANY(%s)
    """).format(clips, captions)
    insert = sql.SQL("""
        INSERT INTO {} (clip_id, captioner, notes, settings, source_run)
        VALUES (%s, %s, %s, %s, %s) ON CONFLICT (clip_id, captioner) DO NOTHING
    """).format(captions)
    settings = Jsonb({"model": MODEL, **SETTINGS})
    bucket = boto3.client(
        "s3", region_name=config.get("AWS_REGION") or config.get("AWS_DEFAULT_REGION"),
        aws_access_key_id=config.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=config.get("AWS_SECRET_ACCESS_KEY"),
        aws_session_token=config.get("AWS_SESSION_TOKEN"),
    )
    with psycopg.connect(config["DATABASE_URL"], connect_timeout=15, autocommit=True) as db:
        rows = {row[0]: row[1:] for row in db.execute(inventory, (label, list(selected)))}
        if rows.keys() != selected.keys() or any(
            row[0] != selected[uid] or row[1] != split for uid, row in rows.items()
        ):
            raise ValueError("Archive inventory differs from the frozen work assignment")
        pending = [uid for uid in selected if not rows[uid][-1]]
        print(f"Worker {args.worker}: {len(selected)} assigned, {len(pending)} pending.", flush=True)
        if not pending:
            return 0
        if args.check:
            allowed, = db.execute("SELECT has_table_privilege(%s, 'INSERT')",
                                  (captions.as_string(db),)).fetchone()
            if not allowed:
                raise PermissionError("Database user cannot insert captions")
            bucket.head_object(Bucket=config["S3_BUCKET"], Key=rows[pending[0]][2])
            print("Read-only preflight passed.", flush=True)
            return 0
        if os.environ.get("VLM_MODEL") != MODEL:
            raise ValueError(f"The 2-7B assignment requires {MODEL}")
        if args.limit is not None:
            pending = pending[:args.limit]
        args.out.mkdir(parents=True, exist_ok=True)
        failed = 0
        for uid in pending:
            category, _, key, frame_count, _ = rows[uid]
            output = args.out / f"{uid}.json"
            try:
                summary = caption_clip(bucket, config["S3_BUCKET"], key, frame_count, uid, output)
                result = db.execute(insert, (uid, label, summary, settings, str(output)))
                status = "inserted" if result.rowcount else "already stored"
                print(f"{category} {uid}: {status}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"{category} {uid}: failed ({type(exc).__name__}, "
                      f"SQLSTATE {getattr(exc, 'sqlstate', None)})", flush=True)
        print(f"Attempted {len(pending)} clips, {failed} failed.", flush=True)
        return bool(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(1, 2))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        return run(args)
    except Exception as exc:
        # Database and object-store exceptions may contain connection details.
        print(f"Caption job failed ({type(exc).__name__}, "
              f"SQLSTATE {getattr(exc, 'sqlstate', None)}).", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
