"""Write per-clip VLM notes (no rulebook merge), for scoring with score_vlm.py.

Uses write_rulebook.py's prompts, so the notes are what the rulebook step would
see. --legend adds a list of the game's object names and looks (vocabulary only,
no rules) to the system prompt, to test whether naming errors come from not
knowing what the sprites are.

    python VLM_Model/eval/describe_clips.py --clips eval_clips/clips \\
        --out runs/qwen3_8b.notes.json --frame_size 512 --num_frames 30 [--legend]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vlm_client import (VLMError, add_client_args, client_from_args, clip_message,  # noqa: E402
                        frame_to_data_url, read_clip)
from write_rulebook import OBSERVE, SYSTEM  # noqa: E402

LEGEND = """
What can appear on screen, with the names to use:
- The player is the character in the center of the view. It turns to face where it moves.
  While it sleeps it shows a "z" and the screen goes dark.
- Ground: grass (green), sand (pale yellow), water (blue), path (dark gray floor of tunnels), lava (orange).
- Blocks: tree (round green canopy), stone (gray), coal (stone with black spots), iron (stone with
  orange spots), diamond (stone with white gems), table (brown wooden workbench; the tools drawn on it are
  part of its picture), furnace (gray block
  with a fire), plant (a small sapling, later with a red fruit when ripe).
- Creatures: cow (brown and white), zombie (green humanoid), skeleton (white bony humanoid), arrow.
- Status row: health (heart), food, drink (water drop), energy. Inventory row: sapling, wood,
  stone, coal, iron, diamond, and wood / stone / iron pickaxes and swords. A number next to an
  icon is how many there are.
Use other words only for things that match none of these."""

STRICT = """These {n} frames are evenly spaced, in order, from one clip of the game.
The bottom rows show the player's status and inventory.

Report only what you can clearly see, as short bullet points:
- What the player does, and what changes on screen right after.
- Creatures in view, and what they do.
- Status or inventory numbers that change: the item, its count before and after.
Do not list the inventory unless a count changes. If you cannot tell what an object
is, call it "unknown object" instead of guessing. Do not explain or predict."""

SPRITES = ("Reference: what each thing in the game looks like, with its name under it. "
           "Use these names.")

AGREE = """Below are {k} sets of notes written independently about the same clip of the game.

{notes}

Output, as short bullet points, only the observations that at least {m} of the sets state
(in any wording), keeping the wording and numbers of one of them. Leave out everything else
entirely: do not mention the sets, or which points were left out. Output only the bullet points."""

VERIFY = """These {n} frames are evenly spaced, in order, from one clip of the game.
Here are notes written about the clip:

{notes}

Check each bullet point against the frames. Keep it only if you can clearly see it in the
frames. Delete it if you cannot, or if it names something you cannot clearly identify.
Do not add new points. Output only the kept bullet points, unchanged."""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", required=True, help="directory of .mp4 clips")
    p.add_argument("--out", required=True, help="output .notes.json")
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--legend", action="store_true", help="add the object legend to the system prompt")
    p.add_argument("--strict", action="store_true",
                   help="ask only for visible changes (STRICT) instead of write_rulebook's OBSERVE")
    p.add_argument("--samples", type=int, default=1,
                   help="write the notes this many times (sampled), then keep what most of them agree on")
    p.add_argument("--sample_temperature", type=float, default=0.7)
    p.add_argument("--sprites", help="labeled sprite sheet image (make_sprite_sheet.py) shown before the frames")
    p.add_argument("--verify", action="store_true",
                   help="second pass: show the frames and notes, delete what the frames do not show")
    p.add_argument("--workers", type=int, default=8, help="concurrent requests (vLLM batches them)")
    p.add_argument("--keep_going", action="store_true",
                   help="leave out clips that fail (unreadable video, failed call) instead of stopping; "
                        "the notes file is still written and the exit status is 1")
    add_client_args(p)
    args = p.parse_args(argv)

    clips = sorted(pathlib.Path(args.clips).glob("*.mp4"))[: args.max_clips]
    if not clips:
        print(f"error: no .mp4 clips in {args.clips}", file=sys.stderr)
        return 2
    system = SYSTEM + ("\n" + LEGEND if args.legend else "")
    prompt = STRICT if args.strict else OBSERVE
    client = client_from_args(args)
    sheet = None
    if args.sprites:
        import numpy as np
        from PIL import Image
        sheet_img = np.asarray(Image.open(args.sprites).convert("RGB"))
        sheet = [{"type": "text", "text": SPRITES},
                 {"type": "image_url", "image_url": {"url": frame_to_data_url(sheet_img)}},
                 {"type": "text", "text": "The clip:"}]

    def ask(c, frames, text, tag):
        """Frames then instruction, after the sprite sheet if there is one."""
        msg = clip_message(frames, text, args.frame_size)
        if sheet:
            msg["content"] = sheet + msg["content"]
        return c.chat([{"role": "system", "content": system}, msg], tag=tag)

    samplers = []
    for i in range(args.samples if args.samples > 1 else 0):
        c = client_from_args(args)  # its own params, so each sample has its own cache key
        c.params.update(temperature=args.sample_temperature, seed=i)
        samplers.append(c)

    def describe(clip):
        frames = read_clip(clip, args.num_frames)
        n, out = len(frames), {"clip": clip.name, "frames": len(frames)}
        if samplers:
            drafts = [ask(c, frames, prompt.format(n=n), f"observe:{clip.name}#s{i}")
                      for i, c in enumerate(samplers)]
            sets = "\n\n".join(f"Notes {i + 1}:\n{t}" for i, t in enumerate(drafts))
            text = client.chat([{"role": "system", "content": system},
                                {"role": "user", "content": AGREE.format(k=len(drafts), notes=sets,
                                                                         m=len(drafts) // 2 + 1)}],
                               tag=f"agree:{clip.name}")
            out["samples"] = drafts
        else:
            text = ask(client, frames, prompt.format(n=n), f"observe:{clip.name}")
        if args.verify:
            out["draft"] = text
            text = ask(client, frames, VERIFY.format(n=n, notes=text), f"verify:{clip.name}")
        return {**out, "notes": text}

    def attempt(clip):
        try:
            return describe(clip)
        except (VLMError, OSError, ValueError) as e:
            if not args.keep_going:
                raise
            print(f"skipped {clip.name}: {e}", file=sys.stderr, flush=True)
            return None

    try:
        client.check_server()
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            notes, failed = [], 0
            for i, n in enumerate(pool.map(attempt, clips)):
                if n is None:
                    failed += 1
                    continue
                notes.append(n)
                print(f"[{i + 1}/{len(clips)}] {n['clip']}: {len(n['notes'])} chars", flush=True)
    except VLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"model": args.vlm_model, "clips_dir": str(args.clips), "num_frames": args.num_frames,
         "frame_size": args.frame_size, "legend": args.legend, "strict": args.strict, "max_tokens": args.max_tokens,
         "samples": args.samples, "verify": args.verify, "sprites": args.sprites,
         "usage": {k: sum(c.usage[k] for c in [client, *samplers]) for k in client.usage}, "clips": notes}, indent=1))
    print(f"wrote {out}  (usage: {client.usage})")
    if failed:
        print(f"{failed} of {len(clips)} clips failed and were left out", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
