"""Select archive clips and materialize the exact frames for the VLM."""
import json
import random
import re
from pathlib import Path

from .artifacts import digest, read, save

MAIN = ("real", "static", "dream", "mixed")
PAIRED = ("matched-real", "matched-dream")
REAL_SOURCES = {"sampled_state_rollout", "policy_rollout"}
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")


def select(manifest, cfg):
    rows = {}
    per_clip = cfg.get("frames_per_clip", 1)
    budgets = cfg["frame_budgets"]
    full_clips = budgets == ["all"]
    if not full_clips and (type(per_clip) is not int or per_clip < 1 or not budgets or any(
        type(n) is not int or n <= 0 or n % (2 * per_clip) for n in budgets
    ) or sorted(set(budgets)) != budgets):
        raise ValueError("Frame budgets must increase and be positive multiples of twice frames_per_clip")
    conditions = cfg.get("conditions", [*MAIN, *PAIRED])
    if not conditions or len(conditions) != len(set(conditions)) or set(conditions) - set(MAIN + PAIRED):
        raise ValueError("Choose unique supported conditions")
    if (set(conditions) & set(PAIRED)) not in (set(), set(PAIRED)):
        raise ValueError("Select both matched conditions together")
    if full_clips and conditions != ["real"]:
        raise ValueError("The all-frames archive run requires conditions=[real]")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if raw["split"] != cfg["split"] or raw["n_frames"] < per_clip:
            continue
        if raw["source"] not in REAL_SOURCES | {"world_model_dream"}:
            continue
        key = raw["clip_id"]
        if not SAFE_ID.fullmatch(key) or key in rows:
            raise ValueError("Invalid or duplicate archive clip identifier")
        rows[key] = {k: raw[k] for k in ("clip_id", "source", "split", "n_frames", "fps",
                                       "actions", "paired_clip_id", "video")}
        if len(raw["actions"]) != raw["n_frames"]:
            raise ValueError(f"Action metadata does not match frame count for {key}")
    rng = random.Random(cfg["seed"])
    real = sorted(k for k, r in rows.items() if r["source"] in REAL_SOURCES)
    dream = sorted(k for k, r in rows.items() if r["source"] == "world_model_dream")
    rng.shuffle(real)
    rng.shuffle(dream)
    paired = []
    for d in dream:
        r = rows.get(rows[d]["paired_clip_id"])
        if (r and r["source"] in REAL_SOURCES and r["paired_clip_id"] == d
                and all(r[key] == rows[d][key] for key in ("n_frames", "fps", "actions"))):
            paired.append((r["clip_id"], d))

    cells = []
    if full_clips:
        if not real:
            raise ValueError("No real videos meet the archive filters")
        cells.append({"condition": "real", "vlm_frames": sum(rows[k]["n_frames"] for k in real),
                      "clip_ids": real})
    for budget in ([] if full_clips else budgets):
        count = budget // per_clip
        shared = real[:count // 2]
        real_twins = {rows[r]["paired_clip_id"] for r in shared}
        alternate = [d for d in dream if rows[d]["paired_clip_id"] not in shared and d not in real_twins]
        pools = {
            "real": real[:count], "static": real[:count], "dream": dream[:count],
            "mixed": [key for pair in zip(shared, alternate[:count // 2]) for key in pair],
            "matched-real": [r for r, _ in paired[:count]],
            "matched-dream": [d for _, d in paired[:count]],
        }
        for condition in conditions:
            ids = pools[condition]
            if len(ids) != count:
                raise ValueError(f"{condition} needs {count} clips at {budget} frames; only {len(ids)} available")
            cells.append({"condition": condition, "vlm_frames": budget, "clip_ids": ids})
    used = {clip for cell in cells for clip in cell["clip_ids"]}
    return {
        "source_sha256": digest(manifest), "settings": cfg,
        "clips": {key: rows[key] for key in sorted(used)}, "cells": cells,
    }


def write_selection(manifest, cfg, out):
    plan = select(manifest, cfg)
    index = out / "selection.json"
    if index.exists() and read(index) != plan:
        raise ValueError("Experiment already has a different archive selection")
    save(index, plan)
    selected = out / "selected.jsonl"
    selected.write_text("".join(json.dumps({"clip_id": row["clip_id"], "video": row["video"]}) + "\n"
                                for row in plan["clips"].values()))


def decode(video, indices, expected_count):
    from PIL import Image
    import imageio.v3 as iio

    wanted = set(indices)
    images = []
    count = 0
    for index, frame in enumerate(iio.imiter(video, plugin="FFMPEG")):
        count += 1
        if index in wanted:
            images.append(Image.fromarray(frame).convert("RGB"))
    if count != expected_count or len(images) != len(indices):
        raise ValueError(f"Decoded frame count does not match the manifest for {video.name}")
    return images


def prepare(plan, cell, cache, directory):
    public = directory / "public"
    public.mkdir(parents=True, exist_ok=True)
    private, examples, stills = [], [], []
    static = cell["condition"] == "static"
    for slot, key in enumerate(cell["clip_ids"]):
        row = plan["clips"][key]
        settings = plan["settings"]
        if settings["frame_budgets"] == ["all"]:
            indices = list(range(row["n_frames"]))
        else:
            count = settings["frames_per_clip"]
            indices = (list(range(count)) if settings.get("consecutive_frames") else
                       [i * (row["n_frames"] - 1) // max(1, count - 1) for i in range(count)])
        path = cache / f"{key}.mp4"
        if not path.is_file():
            raise FileNotFoundError(f"Fetch selected archive video {key}.mp4 first")
        frames = decode(path, indices, row["n_frames"])
        private.append({"clip_id": key, "sha256": digest(path), "frame_indices": indices})
        if static:
            stills.extend(frames)
        else:
            names = []
            for index, frame in enumerate(frames):
                name = f"item-{slot:05d}-{index:03d}.png"
                frame.save(public / name)
                names.append(name)
            examples.append({"frames": names})
    if static:
        random.Random(plan["settings"]["seed"] + 1).shuffle(stills)
        for index, frame in enumerate(stills):
            name = f"image-{index:06d}.png"
            frame.save(public / name)
            examples.append({"image": name})
    save(public / "examples.json", examples)
    save(directory / "manifest.json", {
        "inputs": private,
        "vlm_frames": cell["vlm_frames"],
        "public_hashes": {path.name: digest(path) for path in public.iterdir()},
    })
