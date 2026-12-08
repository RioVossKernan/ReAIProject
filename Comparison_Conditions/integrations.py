"""Contributor-owned service entry points."""
import importlib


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
