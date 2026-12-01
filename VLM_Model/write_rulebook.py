"""Watch Crafter gameplay clips with the VLM and write a SCALAR rulebook.

    python VLM_Model/write_rulebook.py --clips VLM_Model/clips --name onevision

1. Each clip: the VLM writes observations (what was collected, placed, made, what
   seemed to be required, how survival stats changed).
2. All observations go back to the model (text only) to be merged into one rulebook.
3. The rulebook is written to SCALAR/rulebooks/vlm_<name>.md, and the per-clip notes
   to <out>.notes.json, so a bad rule can be traced to the clip that produced it.

The clips may be real Crafter rollouts (record_crafter_clips.py) or world-model
rollouts. Action logs next to the clips are never shown to the model: the
rulebook must come from what the VLM sees.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from vlm_client import VLMError, add_client_args, client_from_args, read_clip  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent

SYSTEM = ("You are studying an unknown 2D top-down survival and crafting game by watching "
          "gameplay. Report only what the frames show. Say when you are unsure.")

OBSERVE = """These {n} frames are evenly spaced, in order, from one episode of the game.
The bottom of the screen shows the player's status bars and inventory.

Describe what happens, as specific observations:
- Objects and terrain the player interacts with, and what happens when it does.
- Items that appear in or disappear from the inventory, and what the player was next to
  or had in the inventory at that moment (this hints at recipes and requirements).
- Things the player places in the world.
- Creatures, and what they do to the player or the player to them.
- How the status bars change, and what seems to cause it.

Write short bullet points. Mark guesses with "(unsure)"."""

MERGE = """Below are notes from watching {n} gameplay clips of the same game.

{notes}

Write a rulebook for this game in Markdown that someone could use to plan how to
progress. Use these sections: World, Survival, Creatures, Resources and crafting
(include any requirements: what must be in the inventory or nearby to collect, place or
make something), and Progression (the order in which things become possible).
Only state rules supported by the notes. Mark weakly supported rules with "(unsure)".
Do not mention the clips or notes themselves."""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", default="VLM_Model/clips", help="directory of .mp4 clips")
    p.add_argument("--max_clips", type=int, default=20)
    p.add_argument("--name", required=True, help="rulebook name: writes SCALAR/rulebooks/vlm_<name>.md")
    p.add_argument("--out", default=None, help="override the output path")
    p.add_argument("--merge_max_tokens", type=int, default=2048)
    add_client_args(p)
    args = p.parse_args(argv)

    clips = sorted(pathlib.Path(args.clips).glob("*.mp4"))[: args.max_clips]
    if not clips:
        print(f"error: no .mp4 clips in {args.clips}", file=sys.stderr)
        return 2
    out = pathlib.Path(args.out) if args.out else REPO / "SCALAR" / "rulebooks" / f"vlm_{args.name}.md"

    client = client_from_args(args)
    try:
        client.check_server()
        notes = []
        for i, clip in enumerate(clips):
            frames = read_clip(clip, args.num_frames)
            text = client.describe_clip(frames, OBSERVE.format(n=len(frames)), system=SYSTEM,
                                        frame_size=args.frame_size, tag=f"observe:{clip.name}")
            notes.append({"clip": clip.name, "frames": len(frames), "notes": text})
            print(f"[{i + 1}/{len(clips)}] {clip.name}: {len(text)} chars", flush=True)

        joined = "\n\n".join(f"### Clip {i + 1}\n{n['notes']}" for i, n in enumerate(notes))
        client.params["max_tokens"] = args.merge_max_tokens
        rulebook = client.chat([{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": MERGE.format(n=len(notes), notes=joined)}],
                               tag="merge")
    except VLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    header = (f"# Crafter rulebook (VLM: {args.vlm_model})\n\n"
              f"> Generated {datetime.date.today().isoformat()} by VLM_Model/write_rulebook.py from "
              f"{len(notes)} clips in `{args.clips}` ({args.num_frames} frames each). "
              f"Per-clip notes: `{out.with_suffix('.notes.json').name}`.\n\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + rulebook.strip() + "\n")
    out.with_suffix(".notes.json").write_text(json.dumps(
        {"model": args.vlm_model, "clips_dir": str(args.clips), "num_frames": args.num_frames,
         "usage": client.usage, "clips": notes}, indent=1))
    print(f"wrote {out}  (usage: {client.usage})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
