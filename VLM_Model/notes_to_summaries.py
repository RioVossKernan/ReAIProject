"""Turn per-clip VLM notes into the clip summaries the rulebook generator reads.

Reads one or more .notes.json files from eval/describe_clips.py and writes the
JSON list SCALAR_Rulebook_Generation/generate_scalar_rulebook.py takes as
--summaries: [{"id": <clip name>, "summary": <notes>}, ...]. Lines where the
VLM hedges ("possibly a torch", "resembling a skeleton") are dropped by
default, since most of its naming mistakes are on those lines; clips left with
no notes are skipped.

    python VLM_Model/notes_to_summaries.py runs/qwen3-32b_sprites-vote.notes.json \\
        --out clip_summaries.json
    python SCALAR_Rulebook_Generation/generate_scalar_rulebook.py --summaries clip_summaries.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

HEDGE = re.compile(r"unsure|not sure|possibl|maybe|might be|may be|perhaps|resembl|looks like|appears to be"
                   r"|seems to be|likely")


def drop_hedged(notes: str) -> str:
    """The notes without the lines where the VLM hedges."""
    return "\n".join(line for line in notes.splitlines() if not HEDGE.search(line.lower()))


def summaries(notes_files, keep_hedged: bool = False) -> list[dict]:
    out, seen = [], set()
    for path in notes_files:
        for clip in json.loads(pathlib.Path(path).read_text())["clips"]:
            clip_id = pathlib.Path(clip["clip"]).stem
            if clip_id in seen:
                raise ValueError(f"clip {clip_id} appears in more than one notes file")
            seen.add(clip_id)
            text = (clip["notes"] if keep_hedged else drop_hedged(clip["notes"])).strip()
            if text:
                out.append({"id": clip_id, "summary": text})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("notes", nargs="+", help=".notes.json files from eval/describe_clips.py")
    p.add_argument("--out", required=True, help="clip_summaries.json to write")
    p.add_argument("--keep_hedged", action="store_true", help="keep lines where the VLM hedges")
    args = p.parse_args(argv)
    rows = summaries(args.notes, args.keep_hedged)
    pathlib.Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"wrote {args.out}: {len(rows)} clip summaries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
