"""Contributor-owned service entry points."""
import importlib
import json
from pathlib import Path


def generate_rulebook(examples, settings):
    module, name = settings["adapter"].split(":", 1)
    generate = getattr(importlib.import_module(module), name)
    result = generate(examples=examples, settings=settings["inference"])
    if (not isinstance(result, dict) or not isinstance(result.get("rulebook"), str)
            or not result["rulebook"].strip() or not isinstance(result.get("calls"), list)
            or not result["calls"]
            or any(not {"prompt", "response"} <= call.keys() for call in result["calls"])):
        raise ValueError("Rulebook adapter must return nonempty rulebook text and prompt/response records")
    return result


def team_rulebook(*, examples, settings):
    """Use the shared write_rulebook prompts and client with prepared frames."""
    import os

    import numpy as np
    from PIL import Image
    try:
        from VLM_Model import write_rulebook as shared
    except ModuleNotFoundError as error:
        if error.name not in {"VLM_Model", "VLM_Model.write_rulebook"}:
            raise
        raise RuntimeError("Use an updated checkout containing VLM_Model/write_rulebook.py") from error
    except ImportError as error:
        if "write_rulebook" not in str(error):
            raise
        raise RuntimeError("Use an updated checkout containing VLM_Model/write_rulebook.py") from error
    from vlm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, VLMClient, clip_message

    from .artifacts import read

    client = VLMClient(
        base_url=settings.get("base_url") or os.environ.get("VLM_BASE_URL", DEFAULT_BASE_URL),
        model=settings.get("model") or os.environ.get("VLM_MODEL", DEFAULT_MODEL),
        cache_dir=examples.parent.parent / "vlm_cache",
        temperature=settings.get("temperature", 0),
        max_tokens=settings.get("max_tokens", 1024),
    )
    client.check_server()
    calls, notes = [], []
    frame_count = 0

    def ask(user, tag):
        messages = [{"role": "system", "content": shared.SYSTEM}, user]
        response = client.chat(messages, tag=tag)
        content = user["content"]
        prompt = [
            part["text"] if part["type"] == "text" else "<image>"
            for part in content
        ] if isinstance(content, list) else content
        calls.append({"tag": tag, "prompt": [shared.SYSTEM, prompt], "response": response})
        return response

    for index, example in enumerate(read(examples), start=1):
        still = "image" in example
        names = [example["image"]] if still else example["frames"]
        frames = []
        for name in names:
            with Image.open(examples.parent / name) as image:
                frames.append(np.asarray(image.convert("RGB")))
        instruction = shared.OBSERVE.format(n=len(frames))
        if still:
            _, rest = instruction.split("\n", 1)
            instruction = "This is an independent screenshot.\n" + rest
        message = clip_message(frames, instruction, settings.get("frame_size", 256))
        frame_count += sum(part["type"] == "image_url" for part in message["content"])
        notes.append(ask(message, f"observe:{index}"))
    if not notes:
        raise ValueError("The VLM evidence manifest is empty")
    joined = "\n\n".join(f"### Clip {index}\n{note}" for index, note in enumerate(notes, start=1))
    client.params["max_tokens"] = settings.get("merge_max_tokens", 2048)
    rulebook = ask({"role": "user", "content": shared.MERGE.format(n=len(notes), notes=joined)}, "merge")
    return {"rulebook": rulebook, "calls": calls, "frames_consumed": frame_count, "usage": client.usage}


def describe_archive(examples, settings):
    """Describe consecutive chunks and resume at the last recorded response."""
    import os

    import numpy as np
    from PIL import Image
    from VLM_Model import write_rulebook as shared
    from vlm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, VLMClient

    from .artifacts import read, save

    directory = examples.parent.parent / "descriptions"
    client = VLMClient(
        base_url=os.environ.get("VLM_BASE_URL", DEFAULT_BASE_URL),
        model=os.environ.get("VLM_MODEL", DEFAULT_MODEL),
        max_tokens=settings["observation_tokens"],
        cache_dir=directory / "cache",
    )
    size = settings["chunk_frames"]
    if size < 1:
        raise ValueError("chunk_frames must be positive")
    client.check_server()
    clips = []
    for index, example in enumerate(read(examples)):
        names = example["frames"]
        notes = []
        for start in range(0, len(names), size):
            chunk = names[start:start + size]
            path = directory / f"clip-{index:05d}-{start:04d}.json"
            if path.exists():
                record = read(path)
            else:
                images = []
                for name in chunk:
                    with Image.open(examples.parent / name) as image:
                        images.append(np.asarray(image.convert("RGB")))
                prompt = shared.OBSERVE.format(n=len(chunk))
                text = client.describe_clip(images, prompt, system=shared.SYSTEM,
                                            frame_size=settings["frame_size"], tag=path.stem)
                if not text.strip():
                    raise RuntimeError(f"No observation for {path.stem}")
                record = {"frames": chunk, "prompt": prompt, "response": text}
                save(path, record)
            if record["frames"] != chunk:
                raise ValueError(f"Saved description does not match the input for {path.stem}")
            notes.append(record)
        clips.append(notes)
    return clips


def consolidate_archive(evidence, clips, settings):
    """Consolidate bounded batches using the upstream open-weight rulebook writer."""
    import os
    import subprocess
    import sys

    from .artifacts import digest, read, save

    directory = evidence / "consolidation"
    directory.mkdir(exist_ok=True)
    script = (Path(__file__).resolve().parents[1] /
              "SCALAR_Rulebook_Generation/generate_scalar_rulebook.py")
    inputs = read(evidence / "manifest.json")["inputs"]
    rows = [{"id": row["clip_id"], "summary": "\n".join(
        f"Frames {chunk['frames'][0]} to {chunk['frames'][-1]}: {chunk['response']}"
        for chunk in chunks
    )} for row, chunks in zip(inputs, clips, strict=True)]
    if not rows:
        raise ValueError("No clip descriptions to consolidate")
    frame_count = sum(len(chunk["frames"]) for chunks in clips for chunk in chunks)
    trace = []
    limit = settings["batch_input_bytes"]
    for depth in range(12):
        batches, batch, total = [], [], 0
        for row in rows:
            length = len(json.dumps(row, ensure_ascii=False).encode("utf-8")) + 100
            if length > limit:
                raise ValueError(f"Description {row['id']} exceeds the rulebook batch input limit")
            if batch and total + length > limit:
                batches.append(batch)
                batch, total = [], 0
            batch.append(row)
            total += length
        if batch:
            batches.append(batch)
        if depth and len(batches) >= len(rows):
            raise ValueError("Rulebook consolidation cannot reduce the number of batches")
        next_rows = []
        for number, batch in enumerate(batches):
            tag = f"level-{depth:02d}-batch-{number:04d}"
            source = directory / f"{tag}-input.json"
            output = directory / f"{tag}.md"
            structured = output.with_suffix(".json")
            complete = directory / f"{tag}-complete.json"
            if not source.exists():
                save(source, batch)
            if read(source) != batch:
                raise ValueError(f"Saved rulebook batch input changed: {tag}")
            if not complete.exists():
                subprocess.run([
                    sys.executable, str(script), "--backend", "server", "--overwrite",
                    "--model", settings["model"], "--base_url", os.environ["RULEBOOK_BASE_URL"],
                    "--summaries", str(source), "--output", str(output),
                    "--max_tokens", str(settings["final_tokens"] if len(batches) == 1
                                        else settings["batch_output_tokens"]),
                ], check=True)
                save(complete, {"markdown": digest(output), "structured": digest(structured)})
            if read(complete) != {"markdown": digest(output), "structured": digest(structured)}:
                raise ValueError(f"Saved rulebook batch output changed: {tag}")
            text = output.read_text()
            trace.append({"batch": tag, "source": str(source.name), "response": structured.name})
            next_rows.append({"id": tag, "summary": text})
        if len(batches) == 1:
            return {"rulebook": text, "frames_consumed": frame_count, "batches": trace}
        rows = next_rows
    raise RuntimeError("Rulebook consolidation exceeded its maximum batch depth")
