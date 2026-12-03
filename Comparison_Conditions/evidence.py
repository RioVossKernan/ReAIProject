"""Package public examples and retain private provenance separately."""
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .artifacts import digest, read, save
from .env import ACTIONS, new_game, snapshot, transition, verify_replay

CONDITIONS = ("static", "recorded", "real-probes", "world-model")


def image(out, frame, name):
    path = out / f"{name}.png"
    Image.fromarray(frame).save(path)
    return path.name


def collect(condition, cfg, out):
    public = out / "public"
    histories = out / "histories"
    public.mkdir(parents=True, exist_ok=True)
    histories.mkdir(exist_ok=True)
    ordering = np.random.default_rng(cfg["sampling_seed"])
    examples, sources = [], []
    interactions = probes = checks = 0
    candidates = cfg["candidate_actions"]
    for seed in cfg["seeds"]:
        rng = np.random.default_rng([cfg["sampling_seed"], seed])
        game = new_game(seed, cfg["episode_steps"])
        frames = [game.reset()]
        actions = []
        done = False
        for _ in range(cfg["warmup_steps"]):
            action = int(rng.integers(len(ACTIONS)))
            frame, done, _ = transition(game, action)
            actions.append(action)
            frames.append(frame)
            interactions += 1
            if done:
                break
        if done:
            continue

        anchor = len(actions)
        history = histories / f"{seed}.npz"
        np.savez_compressed(history, observations=np.stack(frames),
                            actions=np.asarray(actions, dtype=np.int64),
                            candidate_actions=np.array(candidates, dtype=np.int64))
        sources.append({"seed": seed, "anchor_step": anchor, "history": str(history.relative_to(out)),
                        "sha256": digest(history)})
        if condition == "static":
            examples.append(frames[-1])
            continue

        if condition == "recorded":
            clip_frames, clip_actions = [frames[-1]], []
            for _ in range(cfg["clip_steps"]):
                action = int(rng.integers(len(ACTIONS)))
                frame, done, _ = transition(game, action)
                clip_frames.append(frame)
                clip_actions.append(action)
                interactions += 1
                if done:
                    break
            examples.append((clip_frames, clip_actions))
            continue

        baseline = snapshot(game)
        actual = {}
        for action in candidates:
            actual[action] = transition(snapshot(baseline), action)
            probes += 1
        # Verify every action again in reverse order, then repeat via the original game.
        for action in reversed(candidates):
            verify_replay(actual[action], transition(snapshot(baseline), action))
            checks += 1
        verify_replay(actual[candidates[0]], transition(game, candidates[0]))
        checks += 1
        examples.append((frames[-1], [(action, actual[action][0]) for action in candidates]))

    if not examples:
        raise ValueError("No evidence anchors survived warmup")
    manifest = []
    # Independent shuffled filenames and no seed, tick, action, or source metadata.
    for index, item in enumerate(ordering.permutation(len(examples))):
        example = examples[item]
        sources[item]["public_index"] = index
        name = f"example-{index:06d}"
        if condition == "static":
            manifest.append({"image": image(public, example, name)})
        elif condition == "recorded":
            frames, actions = example
            manifest.append({
                "frames": [image(public, frame, f"{name}-{i}") for i, frame in enumerate(frames)],
                "actions": [ACTIONS[action] for action in actions],
            })
        else:
            frame, outcomes = example
            manifest.append({
                "before": image(public, frame, name),
                "outcomes": [
                    {"action": ACTIONS[action], "after": image(public, frame, f"{name}-{i}")}
                    for i, (action, frame) in enumerate(outcomes)
                ],
            })
    save(public / "examples.json", manifest)
    return {
        "condition": condition, "sources": sources, "example_count": len(manifest),
        "evidence_steps": interactions, "probe_steps": probes, "verification_steps": checks,
        "action_labels": ACTIONS, "seed_set": cfg["seeds"],
        "presented_frames": sum(1 if condition == "static" else
                                len(e.get("frames", ())) if condition == "recorded" else
                                1 + len(e["outcomes"]) for e in manifest),
    }


def import_world_model(source, cfg, out):
    """Import exporter results using the real-probe manifest as anchor contract."""
    source = Path(source)
    provenance = read(source / "provenance.json")
    anchors_path = Path(cfg["real_probe_manifest"])
    anchors = read(anchors_path)
    if anchors["condition"] != "real-probes" or anchors["seed_set"] != cfg["seeds"]:
        raise ValueError("The real probe manifest does not match the configured evidence seeds")
    if provenance["anchor_manifest_sha256"] != digest(anchors_path):
        raise ValueError("World-model predictions must reference the exact real-probe manifest")
    if not provenance.get("model_checkpoint"):
        raise ValueError("World-model evidence needs a checkpoint identifier")
    examples = read(source / "public" / "examples.json")
    anchors_public = anchors_path.parent / "public"
    if {p.name: digest(p) for p in anchors_public.iterdir()} != anchors["public_hashes"]:
        raise ValueError("Real-probe public inputs differ from the anchor manifest")
    reference = read(anchors_public / "examples.json")
    if len(examples) != len(reference):
        raise ValueError("World-model evidence needs one example per real probe anchor")
    public = out / "public"
    public.mkdir(parents=True, exist_ok=True)
    for example, target in zip(examples, reference, strict=True):
        if set(example) != {"before", "outcomes"}:
            raise ValueError("Expected the common probe presentation schema")
        if any(set(outcome) != {"action", "after"} for outcome in example["outcomes"]):
            raise ValueError("Unexpected fields in world-model outcomes")
        if [e["action"] for e in example["outcomes"]] != [e["action"] for e in target["outcomes"]]:
            raise ValueError("World-model probe actions must match real probe actions in order")
        paths = [example["before"], *(e["after"] for e in example["outcomes"])]
        for name in paths:
            if Path(name).name != name or not name.endswith(".png"):
                raise ValueError("Expected a local PNG filename")
        # Re-encode and rename so exporter metadata and filenames never reach the VLM.
        for name, output_name in zip(paths, [target["before"], *(e["after"] for e in target["outcomes"])], strict=True):
            with Image.open(source / "public" / name) as frame:
                rgb = np.asarray(frame.convert("RGB"))
                if rgb.shape != (64, 64, 3):
                    raise ValueError("Expected a 64×64 RGB probe frame")
                if name == example["before"] and output_name == target["before"]:
                    with Image.open(anchors_public / output_name) as actual:
                        if not np.array_equal(rgb, np.asarray(actual)):
                            raise ValueError("World-model probe must start with the actual anchor observation")
                Image.fromarray(rgb).save(public / output_name)
    shutil.copyfile(anchors_public / "examples.json", public / "examples.json")
    for entry in anchors["sources"]:
        history = Path(entry["history"])
        if history.parts != ("histories", f'{entry["seed"]}.npz'):
            raise ValueError("Invalid anchor history path")
        original = anchors_path.parent / history
        if digest(original) != entry["sha256"]:
            raise ValueError("Real-probe anchor history differs from its manifest")
        (out / history.parent).mkdir(exist_ok=True)
        shutil.copyfile(original, out / history)
    return {**anchors, "condition": "world-model", "exporter": provenance,
            "evidence_steps": 0, "probe_steps": 0, "verification_steps": 0,
            "predicted_steps": anchors["probe_steps"]}
