"""Score per-clip VLM notes against the clips' ground truth.

The clips come from record_eval_clips.py, whose private/<id>.json says what was
on screen and in the inventory on every frame. For each clip:

  wrong    the notes name a real Crafter thing the clip never showed
           (a cow when there was none, a table when there was none)
  foreign  the notes name something Crafter does not have (dog, chest, torch, axe)
  recall   share of the clip's salient things the notes name: creatures, stations,
           water / lava / ores / trees in view, night, sleep, death, and the
           items whose count changed

Matching is by keyword, so a name inside a negation ("no zombies") is skipped
and a few misses are expected; read --details for the clips behind the numbers.

    python VLM_Model/eval/score_vlm.py --gt eval_clips runs/*.notes.json [--details out.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

TOOLS = [f"{m}_{t}" for m in ("wood", "stone", "iron") for t in ("pickaxe", "sword")]

# name: (pattern, things whose presence makes the name right). "item:x" = x in the inventory.
ENTITIES = {
    "cow": (r"\bcows?\b|\bcattle\b|\bcalf\b", {"cow"}),
    "zombie": (r"\bzombies?\b", {"zombie"}),
    "skeleton": (r"\bskeletons?\b|\bskulls?\b|\bbones?\b", {"skeleton"}),
    "arrow": (r"\barrows?\b", {"arrow"}),
    "plant": (r"\bsaplings?\b|\bseedlings?\b|\bseeds?\b|\bsprouts?\b|\bcrops?\b|\bplant(s|ed|ing)?\b"
              r"|\bfruits?\b|\bberr(y|ies)\b", {"plant", "plant-ripe", "item:sapling"}),
    "water": (r"\bwater\b|\blakes?\b|\bponds?\b|\brivers?\b|\bocean\b|\bsea\b", {"water"}),
    "lava": (r"\blava\b|\bmagma\b|\bmolten\b", {"lava"}),
    "sand": (r"\bsand(y)?\b|\bbeach\b|\bdesert\b", {"sand"}),
    "tree": (r"\btrees?\b|\bforests?\b|\bbush(es)?\b", {"tree", "plant", "plant-ripe"}),
    "wood": (r"\bwood(en)?\b|\blogs?\b|\btimber\b|\blumber\b|\bplanks?\b",
             {"tree", "table", "item:wood", "item:wood_pickaxe", "item:wood_sword"}),
    "stone": (r"\bstones?\b|\brocks?\b|\bboulders?\b|\bcobble\w*",
              {"stone", "furnace", "coal", "iron", "diamond", "item:stone",
               "item:stone_pickaxe", "item:stone_sword"}),
    "coal": (r"\bcoal\b", {"coal", "item:coal"}),
    "iron": (r"\biron\b", {"iron", "item:iron", "item:iron_pickaxe", "item:iron_sword"}),
    "diamond": (r"\bdiamonds?\b|\bgems?\b|\bcrystals?\b|\bjewels?\b", {"diamond", "item:diamond"}),
    "ore": (r"\bores?\b", {"coal", "iron", "diamond", "item:coal", "item:iron", "item:diamond"}),
    "table": (r"\btables?\b|\bwork ?bench(es)?\b|\bcrafting (station|bench)s?\b", {"table"}),
    "furnace": (r"\bfurnaces?\b|\bovens?\b|\bkilns?\b|\bforges?\b|\bsmelter", {"furnace"}),
    "tunnel": (r"\btunnels?\b|\bcaves?\b|\bcaverns?\b", {"path"}),
    "pickaxe": (r"\bpick-? ?axes?\b", {f"item:{t}" for t in TOOLS if "pickaxe" in t}),
    "sword": (r"\bswords?\b|\bblades?\b", {f"item:{t}" for t in TOOLS if "sword" in t}),
    "night": (r"\bnight\w*|\bdusk\b|\bevening\b|\bdarkness\b"
              r"|\b(gets|grows|getting|growing|turns|turning|goes|going) dark", {"night", "sleeping"}),
    "sleep": (r"\bsleep(s|ing)?\b|\basleep\b|\bslept\b", {"sleeping"}),
    "death": (r"\bdie[sd]?\b|\bdying\b|\bdeath\b|\bdead\b|\brespawn\w*|\bgame over\b",
              {"died", "cow", "zombie", "skeleton"}),
}
FOREIGN = re.compile(
    r"\b(dogs?|pupp(y|ies)|wol(f|ves)|pigs?|sheep|chickens?|horses?|deer|bears?|fox(es)?|rabbits?"
    r"|bunn(y|ies)|cats?|spiders?|slimes?|creepers?|goblins?|orcs?|ghosts?|snakes?|birds?|fish"
    r"|insects?|bees?|chests?|barrels?|crates?|potions?|bottles?|torch(es)?|mushrooms?|flowers?"
    r"|coins?|gold|doors?|houses?|huts?|buildings|ruins?|fences?|bridges?|boats?|apples?|bows?"
    r"|shields?|armou?r|helmets?|axes?|hatchets?|shovels?|hoes?|hammers?|buckets?|sticks?|ropes?"
    r"|mana|xp|experience points|snow|ice|cactus|cacti|vines?|graves?|tombstones?|portals?"
    r"|altars?|statues?)\b")
NEGATION = re.compile(r"(\b(no|not|without|never|none|nor)\b|n't|absence of|lack of)[^.;:]{0,30}$"
                      r"|\b(0|zero) $")  # "0 diamonds" in an inventory list
NEGATED_LINE = re.compile(r"\b(are|is|were|was) not (visible|present|shown|seen)|\bnot (visible|present|shown|seen)\b|\bno (changes|change)\b")
HUD_WORDS = re.compile(r"drop|bar\b|meter|icon|thirst|drink|hydrat|status|hud|inventory|stat\b")
COMPILED = {k: re.compile(p) for k, (p, _) in ENTITIES.items()}

# Salient things the notes should mention, and the entity that counts as mentioning each.
SALIENT = {"cow": "cow", "zombie": "zombie", "skeleton": "skeleton", "table": "table",
           "furnace": "furnace", "water": "water", "lava": "lava", "coal": "coal", "iron": "iron",
           "diamond": "diamond", "night": "night", "sleeping": "sleep", "died": "death"}
EVENT_ENTITY = {"wood": "wood", "stone": "stone", "coal": "coal", "iron": "iron",
                "diamond": "diamond", "sapling": "plant", **{t: t.split("_")[1] for t in TOOLS}}


def truth(private: dict) -> dict:
    """What a clip showed: present (things on screen or held) and events (counts that changed)."""
    frames = private["frames"]
    present = set()
    for f in frames:
        v = f["view"]
        present |= set(v["materials"]) | {f"item:{i}" for i in v["items"]}
        present |= {"arrow" if c.startswith("arrow") else c for c in v["creatures"]}
    if min(f["daylight"] for f in frames) < 0.5:
        present.add("night")
    if any(f["sleeping"] for f in frames):
        present.add("sleeping")
    if private["died"]:
        present.add("died")
    salient = {k for k in SALIENT if k in present}
    if min(f["daylight"] for f in frames) >= 0.2:
        salient.discard("night")  # twilight: allowed, not required
    events = collections.Counter()
    for a, b in zip(frames, frames[1:]):
        for item, n in b["inventory"].items():
            if item in EVENT_ENTITY and n != a["inventory"][item]:
                events[item] += 1
    return {"present": present, "salient": salient, "events": set(events)}


HEDGE = re.compile(r"unsure|not sure|possibl|maybe|might be|may be|perhaps|resembl|looks like|appears to be|seems to be|likely")


def mentions(text: str) -> tuple[set, set, set]:
    """(entities named, of which only on hedged lines, foreign words, of which only unsure)."""
    named, sure, foreign, sure_foreign = set(), set(), set(), set()
    for line in text.lower().splitlines():
        unsure = bool(HEDGE.search(line))
        if NEGATED_LINE.search(line):  # "items like iron, diamond ... are not visible"
            continue
        for name, rx in COMPILED.items():
            for m in rx.finditer(line):
                if NEGATION.search(line[: m.start()]):
                    continue
                if name == "water" and HUD_WORDS.search(line):
                    continue
                named.add(name)
                if not unsure:
                    sure.add(name)
        for m in FOREIGN.finditer(line):
            if not NEGATION.search(line[: m.start()]):
                foreign.add(m.group(0))
                if not unsure:
                    sure_foreign.add(m.group(0))
    return named, named - sure, foreign, foreign - sure_foreign


def score_clip(notes: str, gt: dict) -> dict:
    named, unsure_only, foreign, foreign_unsure = mentions(notes)
    if "skeleton" in gt["present"]:  # the skeleton sprite holds a bow
        foreign = {f for f in foreign if not f.startswith("bow")}
        foreign_unsure = {f for f in foreign_unsure if not f.startswith("bow")}
    wrong = {n for n in named if not ENTITIES[n][1] & gt["present"]}
    hit = {s for s in gt["salient"] if SALIENT[s] in named}
    ev_hit = {e for e in gt["events"] if EVENT_ENTITY[e] in named}
    return {"wrong": sorted(wrong), "wrong_unsure": sorted(wrong & unsure_only), "foreign": sorted(foreign),
            "foreign_unsure": sorted(foreign_unsure),
            "salient": sorted(gt["salient"]), "salient_hit": sorted(hit),
            "events": sorted(gt["events"]), "events_hit": sorted(ev_hit)}


def drop_hedged(notes: str) -> str:
    """The notes without hedged lines ("possibly a torch"), as a filter before the rulebook step would."""
    return "\n".join(line for line in notes.splitlines() if not HEDGE.search(line.lower()))


def score_file(gt_dir: pathlib.Path, notes_path: pathlib.Path, no_hedged: bool = False) -> tuple[dict, list]:
    d = json.loads(notes_path.read_text())
    if no_hedged:
        d["clips"] = [{**c, "notes": drop_hedged(c["notes"])} for c in d["clips"]]
    rows = []
    for c in d["clips"]:
        private = json.loads((gt_dir / "private" / pathlib.Path(c["clip"]).with_suffix(".json").name).read_text())
        rows.append({"clip": c["clip"], **score_clip(c["notes"], truth(private)), "notes": c["notes"]})
    n = len(rows)
    errs = [len(r["wrong"]) + len(r["foreign"]) for r in rows]
    sure_errs = [len(r["wrong"]) - len(r["wrong_unsure"]) + len(r["foreign"]) - len(r["foreign_unsure"]) for r in rows]
    s_tot = sum(len(r["salient"]) for r in rows) or 1
    e_tot = sum(len(r["events"]) for r in rows) or 1
    terms = collections.Counter(t for r in rows for t in r["wrong"] + r["foreign"])
    capped, ptok = 0, []
    cache = notes_path.with_name(notes_path.name.removesuffix(".notes.json") + ".cache")
    for f in cache.glob("*.json") if cache.is_dir() else []:
        e = json.loads(f.read_text())
        if e["tag"].startswith("observe:"):  # the first-pass calls, not agree:/verify:
            capped += e["completion_tokens"] >= d.get("max_tokens", 1024)
            ptok.append(e["prompt_tokens"])
    summary = {
        "cfg": notes_path.name.removesuffix(".notes.json") + ("+nohedge" if no_hedged else ""), "clips": n,
        "err/clip": round(sum(errs) / n, 2), "sure_err/clip": round(sum(sure_errs) / n, 2),
        "clean%": round(100 * sum(e == 0 for e in errs) / n),
        "wrong/clip": round(sum(len(r["wrong"]) for r in rows) / n, 2),
        "foreign/clip": round(sum(len(r["foreign"]) for r in rows) / n, 2),
        "recall%": round(100 * sum(len(r["salient_hit"]) for r in rows) / s_tot),
        "event_recall%": round(100 * sum(len(r["events_hit"]) for r in rows) / e_tot),
        "chars/clip": round(sum(len(r["notes"]) for r in rows) / n),
        "capped": capped, "prompt_tok": round(sum(ptok) / len(ptok)) if ptok else "",
        "top_errors": ", ".join(f"{t} {k}" for t, k in terms.most_common(6)),
    }
    return summary, rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True, help="record_eval_clips.py output dir (has private/)")
    p.add_argument("notes", nargs="+", help=".notes.json files")
    p.add_argument("--details", help="write per-clip results to this JSON file")
    p.add_argument("--no_hedged", action="store_true",
                   help="also score each file with hedged lines removed (cfg+nohedge)")
    args = p.parse_args(argv)
    summaries, details = [], {}
    for path in map(pathlib.Path, args.notes):
        for no_hedged in (False, True) if args.no_hedged else (False,):
            s, rows = score_file(pathlib.Path(args.gt), path, no_hedged)
            summaries.append(s)
            details[s["cfg"]] = rows
    cols = list(summaries[0])
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for s in sorted(summaries, key=lambda s: s["err/clip"]):
        print("| " + " | ".join(str(s[c]) for c in cols) + " |")
    if args.details:
        pathlib.Path(args.details).write_text(json.dumps(details, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
