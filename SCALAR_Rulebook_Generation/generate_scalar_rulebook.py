"""
Rulebook Generation for SCALAR from Video Clip Summaries
=========================================================

Gives an LLM (Claude) text summaries of gameplay clips and has it write a
game rulebook for SCALAR (Self-supervised Composition and Learning of Skills
with LLM Planning and RL, arXiv:2603.09036), in the form described in
SCALAR/rulebooks/README.md: a plain Markdown file in SCALAR/rulebooks/ named
vlm_*.md, selected with run.rulebook=rulebooks/<file>.md.

SCALAR's LLM reads only the rulebook text and the interface spec
(SCALAR/scalar/env/interface_spec.md). From the rulebook it proposes skills
and works out each skill's requirements, consumption and gains. This script
writes the rulebook from what the clips show. Every rule records how it is
supported ("observed" in a summary, or "inferred" from several) and which
clips support it, so the rulebook can be checked against the clips.

Outputs (default: SCALAR/rulebooks/vlm_<summaries name>.md):
    vlm_<name>.md    the rulebook, laid out like rulebooks/crafter_paper.md
    vlm_<name>.json  the rules with their basis and evidence, the rulebook's
                     SHA-256 (to match a run's state.json), and run metadata

Summaries can be given as:
    - a JSON list of {"id": ..., "summary": ...} objects (other common key
      names such as "video"/"clip" and "text"/"description" also work)
    - a JSON object mapping clip ids to summaries
    - a JSONL file with one such object per line
    - a directory of .txt or .md files, one summary per file (id = file name)

Requires the Anthropic SDK (pip install anthropic) and credentials
(ANTHROPIC_API_KEY, or a profile from `ant auth login`).

Usage:
    python generate_scalar_rulebook.py --summaries clip_summaries.json
    python generate_scalar_rulebook.py --summaries summaries/ --output SCALAR/rulebooks/vlm_run2.md
    python generate_scalar_rulebook.py --summaries clip_summaries.json --print_prompt  # no API call
"""

import re
import sys
import json
import hashlib
import logging
import argparse
import datetime
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SCALAR_DIR = Path(__file__).resolve().parent / "SCALAR"
RULEBOOK_DIR = SCALAR_DIR / "rulebooks"
INTERFACE_SPEC = SCALAR_DIR / "scalar" / "env" / "interface_spec.md"


# =============================================================================
# Interface vocabulary
# =============================================================================

# Names from SCALAR's interface spec (SCALAR/scalar/env/interface_spec.md),
# lowercased. SCALAR maps a rulebook's wording onto these names, so the
# rulebook writer is asked to use them where they fit. They are API names
# only and carry no game rules.
INVENTORY_ITEMS = [
    "wood", "stone", "coal", "iron", "diamond", "sapling",
    "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword", "stone_sword", "iron_sword",
]
PLAYER_STATUS = ["health", "food", "drink", "energy", "is_sleeping", "light_level"]
BLOCK_TYPES = [
    "grass", "water", "stone", "tree", "wood", "path", "coal", "iron", "diamond",
    "crafting_table", "furnace", "sand", "lava", "plant", "ripe_plant",
]
CREATURES = ["zombie", "cow", "skeleton"]
ACHIEVEMENTS = [
    "collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink",
    "make_wood_pickaxe", "make_wood_sword", "place_plant", "defeat_zombie",
    "collect_stone", "place_stone", "eat_plant", "defeat_skeleton",
    "make_stone_pickaxe", "make_stone_sword", "wake_up", "place_furnace",
    "collect_coal", "collect_iron", "collect_diamond", "make_iron_pickaxe",
    "make_iron_sword",
]
# Crafter's actions. The interface spec has none, but naming them helps the
# rulebook describe what the player does (the stand-in rulebook lists them too).
ACTIONS = [
    "noop", "move_left", "move_right", "move_up", "move_down", "do", "sleep",
    "place_stone", "place_table", "place_furnace", "place_plant",
    "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe",
    "make_wood_sword", "make_stone_sword", "make_iron_sword",
]

# Rulebook sections, in the order of rulebooks/crafter_paper.md:
# key -> (heading, what belongs there)
SECTIONS = {
    "world": (
        "World",
        "Terrain, materials and objects, and where they are found"),
    "survival": (
        "Survival",
        "Health, food, drink and energy: what lowers and restores them"),
    "creatures": (
        "Creatures",
        "Creatures, how they behave, and fighting them"),
    "resources": (
        "Collecting resources",
        "How each resource is collected, including any tool it needs"),
    "crafting_and_placing": (
        "Crafting and placing",
        "Making tools and placing objects: what must be nearby or in the "
        "inventory, what is used up, and what is gained"),
    "plants": (
        "Plants",
        "Collecting, placing, growing and eating plants"),
    "actions": (
        "Actions and movement",
        "What the actions do, how moving and facing work, and what blocks movement"),
    "achievements": (
        "Achievements",
        "Which events unlock which achievements"),
    "episode_end": (
        "Episode end",
        "What ends an episode"),
}


def check_interface_names() -> None:
    """Warn if the names above no longer appear in SCALAR's interface spec."""
    if not INTERFACE_SPEC.exists():
        return
    spec = INTERFACE_SPEC.read_text()
    words = set(re.findall(r"[A-Za-z_]+", spec))
    expected = (INVENTORY_ITEMS + PLAYER_STATUS
                + [n.upper() for n in BLOCK_TYPES + CREATURES + ACHIEVEMENTS])
    missing = [n for n in expected if n not in words]
    if missing:
        logger.warning(f"Not in {INTERFACE_SPEC.name} (update the names in this script): "
                       f"{', '.join(missing)}")


# =============================================================================
# Prompt
# =============================================================================

SYSTEM_PROMPT = """\
You write game rulebooks for SCALAR, a system in which a language model reads a \
game's rulebook, proposes skills for a reinforcement learning agent, and works out \
each skill's requirements (what must be in the inventory or nearby for it to \
succeed), consumption (what it uses up) and gains. SCALAR usually reads a \
hand-written game manual. Here you write that manual from summaries of gameplay \
clips, so it should hold the rules the clips show, stated precisely enough that \
requirements, consumption and gains can be read straight off them."""

USER_PROMPT_TEMPLATE = """\
Below are summaries of {num_clips} short Crafter gameplay clips. Write a rulebook \
for the game based on them.

<state_names>
SCALAR maps a rulebook's wording onto these names, so use them where they fit. \
They are only names and say nothing about how the game works, so don't write a \
rule just because a name exists.

Inventory items: {inventory}
Player status: {status}
Blocks: {blocks}
Creatures: {creatures}
Actions: {actions}
Achievements: {achievements}
</state_names>

<clip_summaries>
{clips}
</clip_summaries>

Writing the rules:
- Put each rule in the section it belongs to, as one self-contained sentence that \
makes sense without the clips. Don't mention clips or summaries in the rule itself.
- For anything that uses or produces items, state what is required, what is used \
up and what is gained, with quantities where the summaries give them. Where they \
don't, say the quantity is unknown instead of guessing.
- Mark a rule "observed" if a summary describes it directly, and "inferred" if it \
follows from what the summaries show without any of them saying so. An inferred \
rule should say what is uncertain about it. In evidence, list the ids of the clips \
that support the rule.
- {grounding}
- Summaries can be wrong or disagree with each other: they may come from automatic \
captioning, or from footage imagined by a world model. Prefer rules that several \
clips agree on, and put contradictions and important unknowns in open_questions.
- Leave a section empty if the clips show nothing about it."""

SUMMARIES_ONLY = (
    "Base every rule on the summaries, not on what you know about Crafter, "
    "Minecraft or similar games: the rulebook should hold only what the clips show."
)
PRIOR_KNOWLEDGE_ALLOWED = (
    "Where the summaries leave gaps, you may fill them from your own knowledge of "
    'Crafter. Mark those rules "prior_knowledge" and leave their evidence empty.'
)


def build_user_prompt(clips: List[Tuple[str, str]], use_prior_knowledge: bool) -> str:
    """Fill the prompt template with the interface names and the clip summaries."""
    return USER_PROMPT_TEMPLATE.format(
        num_clips=len(clips),
        inventory=", ".join(INVENTORY_ITEMS),
        status=", ".join(PLAYER_STATUS),
        blocks=", ".join(BLOCK_TYPES),
        creatures=", ".join(CREATURES),
        actions=", ".join(ACTIONS),
        achievements=", ".join(ACHIEVEMENTS),
        clips="\n".join(
            f'<clip id="{clip_id}">\n{summary}\n</clip>' for clip_id, summary in clips
        ),
        grounding=PRIOR_KNOWLEDGE_ALLOWED if use_prior_knowledge else SUMMARIES_ONLY,
    )


def build_schema(use_prior_knowledge: bool) -> Dict[str, Any]:
    """JSON schema the response must follow (enforced by structured outputs)."""
    bases = ["observed", "inferred"] + (["prior_knowledge"] if use_prior_knowledge else [])
    rule = {
        "type": "object",
        "properties": {
            "rule": {
                "type": "string",
                "description": "One self-contained sentence stating the rule",
            },
            "basis": {"type": "string", "enum": bases},
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of the clips that support the rule",
            },
        },
        "required": ["rule", "basis", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "overview": {
                "type": "string",
                "description": "Two or three sentences on what the game is and what "
                               "the player works toward, as far as the clips show",
            },
            "sections": {
                "type": "object",
                "properties": {
                    key: {"type": "array", "items": rule, "description": description}
                    for key, (_, description) in SECTIONS.items()
                },
                "required": list(SECTIONS),
                "additionalProperties": False,
            },
            "open_questions": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Contradictions between clips, and important unknowns",
            },
        },
        "required": ["overview", "sections", "open_questions"],
        "additionalProperties": False,
    }


# =============================================================================
# Loading summaries
# =============================================================================

ID_KEYS = ("id", "clip_id", "clip", "name", "video", "video_path", "path")
PATH_ID_KEYS = {"video", "video_path", "path"}  # use the file name, not the whole path
SUMMARY_KEYS = ("summary", "text", "description", "caption", "response")
NESTED_LIST_KEYS = ("clips", "summaries", "videos", "data")


def _parse_item(item: Any, index: int) -> Tuple[str, str]:
    """Turn one entry of a summaries file into (clip_id, summary)."""
    if isinstance(item, str):
        return f"clip_{index}", item
    if not isinstance(item, dict):
        raise ValueError(f"entry {index} is a {type(item).__name__}, not an object or string")

    id_key = next((k for k in ID_KEYS if item.get(k)), None)
    if id_key is None:
        clip_id = f"clip_{index}"
    elif id_key in PATH_ID_KEYS:
        clip_id = Path(str(item[id_key])).stem
    else:
        clip_id = str(item[id_key])

    summary_key = next((k for k in SUMMARY_KEYS if k in item), None)
    if summary_key is None:
        raise ValueError(
            f"entry {index} ({clip_id}) has no summary; expected one of: "
            f"{', '.join(SUMMARY_KEYS)}"
        )
    return clip_id, str(item[summary_key] or "")


def load_summaries(path: str) -> List[Tuple[str, str]]:
    """Load (clip_id, summary) pairs from a JSON, JSONL or directory of text files."""
    source = Path(path)
    if source.is_dir():
        files = sorted(f for f in source.iterdir() if f.suffix in (".txt", ".md"))
        entries = [(f.stem, f.read_text()) for f in files]
    elif source.suffix == ".jsonl":
        lines = [line for line in source.read_text().splitlines() if line.strip()]
        entries = [_parse_item(json.loads(line), i) for i, line in enumerate(lines, 1)]
    else:
        data = json.loads(source.read_text())
        if isinstance(data, dict):
            nested = next((data[k] for k in NESTED_LIST_KEYS
                           if isinstance(data.get(k), list)), None)
            if nested is not None:
                data = nested
            elif all(isinstance(v, str) for v in data.values()):
                data = [{"id": k, "summary": v} for k, v in data.items()]
            else:
                raise ValueError(
                    "a JSON object must map clip ids to summaries, or hold a list "
                    f"under one of: {', '.join(NESTED_LIST_KEYS)}"
                )
        if not isinstance(data, list):
            raise ValueError("expected a JSON list or object of summaries")
        entries = [_parse_item(item, i) for i, item in enumerate(data, 1)]

    clips = []
    for clip_id, summary in entries:
        if summary.strip():
            clips.append((clip_id, summary.strip()))
        else:
            logger.warning(f"Skipping {clip_id}: empty summary")

    counts: Dict[str, int] = {}
    for clip_id, _ in clips:
        counts[clip_id] = counts.get(clip_id, 0) + 1
    duplicates = sorted(c for c, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"clip ids must be unique; repeated: {', '.join(duplicates)}")
    if not clips:
        raise ValueError(f"no summaries found in {path}")
    return clips


# =============================================================================
# LLM call
# =============================================================================

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def request_rulebook(
    client: Any,
    user_prompt: str,
    schema: Dict[str, Any],
    model: str,
    effort: str,
    max_tokens: int,
) -> Tuple[Dict[str, Any], Any]:
    """Ask the model for a rulebook; return the parsed JSON and the raw message."""
    # Streaming keeps a long generation clear of HTTP timeouts. On a policy
    # decline, fallbacks="default" retries on Anthropic's recommended model.
    with client.beta.messages.stream(
        model=model,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={
            "effort": effort,
            "format": {"type": "json_schema", "schema": schema},
        },
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    ) as stream:
        message = stream.get_final_message()

    if message.stop_reason == "refusal":
        category = getattr(message.stop_details, "category", None)
        raise RuntimeError(f"the model declined the request (category: {category})")
    if message.stop_reason == "max_tokens":
        raise RuntimeError(
            f"the response reached --max_tokens ({max_tokens}) before it finished; "
            "raise --max_tokens and try again"
        )

    # After a fallback partway through, the fallback model continues the
    # partial answer, so the full answer is all text blocks joined in order
    text = "".join(block.text for block in message.content if block.type == "text")
    try:
        return json.loads(text), message
    except json.JSONDecodeError as e:
        raise RuntimeError(f"the response was not valid JSON: {e}") from e


# =============================================================================
# Checking and rendering
# =============================================================================

def check_evidence(rulebook: Dict[str, Any], clip_ids: List[str]) -> List[str]:
    """
    Drop evidence ids that aren't real clips, and flag observed or inferred
    rules that cite no clips. Returns the warnings.
    """
    known = set(clip_ids)
    warnings = []
    for key in SECTIONS:
        for rule in rulebook["sections"][key]:
            unknown = [c for c in rule["evidence"] if c not in known]
            if unknown:
                rule["evidence"] = [c for c in rule["evidence"] if c in known]
                warnings.append(f"[{key}] removed unknown clip ids {unknown}: {rule['rule']}")
            if rule["basis"] != "prior_knowledge" and not rule["evidence"]:
                warnings.append(f"[{key}] {rule['basis']} rule cites no clips: {rule['rule']}")
    return warnings


def source_note(
    model: str, num_clips: int, summaries: str, evidence_file: str, use_prior_knowledge: bool
) -> str:
    """The '> Source:' note under the title, like the one in crafter_paper.md."""
    date = datetime.date.today().isoformat()
    if use_prior_knowledge:
        content = ("It contains what the clips show, plus rules from the writing model's "
                   "own knowledge of Crafter where the clips leave gaps.")
    else:
        content = "It was written to contain only what the clips show."
    text = (f"Source: written by {model} on {date} from {num_clips} text summaries of "
            f"gameplay clips (`{Path(summaries).name}`). {content} Where the clips don't "
            f"show a quantity, the rule says it is unknown. The clips that support each "
            f"rule are listed in `{evidence_file}`.")
    return "\n".join(f"> {line}" for line in textwrap.wrap(text, width=84))


def render_markdown(rulebook: Dict[str, Any], title: str, note: str) -> str:
    """Render the rulebook in the layout of rulebooks/crafter_paper.md."""
    lines = [f"# {title}", "", note, "", rulebook["overview"].strip(), ""]
    for key, (heading, _) in SECTIONS.items():
        rules = rulebook["sections"][key]
        if not rules:
            continue
        lines.append(f"## {heading}")
        lines += [f"- {rule['rule'].strip()}" for rule in rules]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def default_output(summaries: str) -> Path:
    """SCALAR/rulebooks/vlm_<summaries name>.md, or ./vlm_<name>.md without SCALAR."""
    name = f"vlm_{Path(summaries.rstrip('/')).stem}.md"
    if RULEBOOK_DIR.is_dir():
        return RULEBOOK_DIR / name
    logger.warning(f"{RULEBOOK_DIR} not found; writing the rulebook to the current folder")
    return Path(name)


def scalar_reference(rulebook_path: Path) -> Optional[str]:
    """The run.rulebook value that selects this file, if it is inside SCALAR/."""
    try:
        return rulebook_path.resolve().relative_to(SCALAR_DIR).as_posix()
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Generate a SCALAR rulebook from gameplay clip summaries with Claude"
    )
    parser.add_argument(
        "--summaries", type=str, required=True,
        help="JSON, JSONL, or directory of .txt/.md files with one summary per clip"
    )
    parser.add_argument(
        "--output", type=str,
        help="Rulebook path (default: SCALAR/rulebooks/vlm_<summaries name>.md); "
             "the structured rules are written next to it as .json"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace an existing rulebook (SCALAR runs record each rulebook's hash, "
             "so replacing one breaks the link to runs that used it)"
    )
    parser.add_argument(
        "--model", type=str, default="claude-opus-5-5",
        help="Claude model"
    )
    parser.add_argument(
        "--effort", type=str, default="high",
        choices=["low", "medium", "high", "xhigh", "max"],
        help="How much the model reasons before answering"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=64000,
        help="Maximum response length in tokens"
    )
    parser.add_argument(
        "--use_prior_knowledge", action="store_true",
        help="Let the model fill gaps from its own knowledge of Crafter "
             "(those rules are marked prior_knowledge)"
    )
    parser.add_argument(
        "--title", type=str,
        help="Heading of the rulebook (default: 'Crafter rulebook (VLM, from N "
             "gameplay clip summaries)')"
    )
    parser.add_argument(
        "--print_prompt", action="store_true",
        help="Print the prompt and exit without calling the API"
    )
    args = parser.parse_args()

    check_interface_names()
    try:
        clips = load_summaries(args.summaries)
    except (OSError, ValueError) as e:
        sys.exit(f"ERROR: could not load summaries from {args.summaries}: {e}")
    logger.info(f"Loaded {len(clips)} clip summaries from {args.summaries}")

    user_prompt = build_user_prompt(clips, args.use_prior_knowledge)
    schema = build_schema(args.use_prior_knowledge)
    if args.print_prompt:
        print(f"=== system ===\n{SYSTEM_PROMPT}\n\n=== user ===\n{user_prompt}")
        return

    # Check the output before paying for the API call
    output = Path(args.output) if args.output else default_output(args.summaries)
    if output.suffix != ".md":
        sys.exit(f"ERROR: --output must be a .md file (got {output})")
    if not output.name.startswith("vlm_"):
        logger.warning(f"{output.name} doesn't follow the vlm_*.md naming in "
                       "SCALAR/rulebooks/README.md")
    if output.exists() and not args.overwrite:
        sys.exit(f"ERROR: {output} already exists. SCALAR runs record each rulebook's "
                 "hash, so choose a new --output, or pass --overwrite to replace it")
    if args.use_prior_knowledge:
        logger.warning("--use_prior_knowledge: rules from the model's own Crafter knowledge "
                       "will be mixed in, so this is not a clips-only rulebook "
                       "(see 'What the LLM may see' in SCALAR/SCALAR_PLAN.md)")

    import anthropic

    logger.info(f"Asking {args.model} for a rulebook (effort={args.effort})")
    try:
        client = anthropic.Anthropic()
        rulebook, message = request_rulebook(
            client, user_prompt, schema, args.model, args.effort, args.max_tokens
        )
    except anthropic.AuthenticationError:
        sys.exit("ERROR: Anthropic credentials were rejected; check ANTHROPIC_API_KEY "
                 "or run `ant auth login`")
    except anthropic.APIStatusError as e:
        sys.exit(f"ERROR: Anthropic API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("ERROR: could not reach the Anthropic API")
    except anthropic.AnthropicError as e:
        sys.exit(f"ERROR: {e}")
    except RuntimeError as e:
        sys.exit(f"ERROR: {e}")
    except TypeError as e:
        # The SDK raises a plain TypeError when it finds no credentials at all
        if "authentication" not in str(e):
            raise
        sys.exit("ERROR: no Anthropic credentials found; set ANTHROPIC_API_KEY "
                 "or run `ant auth login`")

    warnings = check_evidence(rulebook, [clip_id for clip_id, _ in clips])
    for warning in warnings:
        logger.warning(warning)

    fallback_used = any(block.type == "fallback" for block in message.content)
    if fallback_used:
        logger.warning(f"{args.model} declined; the rulebook was written by {message.model}")

    rules = [rule for key in SECTIONS for rule in rulebook["sections"][key]]
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_suffix(".json")

    # The rulebook is written as UTF-8 bytes; its SHA-256 identifies it in SCALAR runs
    rulebook_sha256 = None
    if rules:
        title = args.title or f"Crafter rulebook (VLM, from {len(clips)} gameplay clip summaries)"
        note = source_note(message.model, len(clips), args.summaries, json_path.name,
                           args.use_prior_knowledge)
        data = render_markdown(rulebook, title, note).encode("utf-8")
        output.write_bytes(data)
        rulebook_sha256 = hashlib.sha256(data).hexdigest()
        logger.info(f"Rulebook saved to {output} (sha256 {rulebook_sha256[:12]}…)")

    with open(json_path, 'w') as f:
        json.dump({
            "rulebook": rulebook,
            "metadata": {
                "rulebook_file": output.name if rules else None,
                "rulebook_sha256": rulebook_sha256,
                "summaries": args.summaries,
                "clip_ids": [clip_id for clip_id, _ in clips],
                "model": args.model,
                "served_by": message.model,
                "fallback_used": fallback_used,
                "effort": args.effort,
                "use_prior_knowledge": args.use_prior_knowledge,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
                "warnings": warnings,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
            },
        }, f, indent=2)
    logger.info(f"Structured rules saved to {json_path}")

    if not rules:
        sys.exit(f"ERROR: the model wrote no rules, so no rulebook was saved; see {json_path}")

    # Print summary
    by_basis: Dict[str, int] = {}
    for rule in rules:
        by_basis[rule["basis"]] = by_basis.get(rule["basis"], 0) + 1
    print(f"\nWrote {len(rules)} rules "
          f"({', '.join(f'{n} {basis}' for basis, n in sorted(by_basis.items()))}), "
          f"{len(rulebook['open_questions'])} open questions, {len(warnings)} warnings")
    for key, (heading, _) in SECTIONS.items():
        print(f"  - {heading}: {len(rulebook['sections'][key])}")
    reference = scalar_reference(output)
    if reference:
        print(f"\nUse it in SCALAR with: run.rulebook={reference}")


if __name__ == "__main__":
    main()
