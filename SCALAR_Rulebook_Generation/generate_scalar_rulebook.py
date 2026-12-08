"""
Rulebook Generation for SCALAR from Video Clip Summaries
=========================================================

Gives an open-weight LLM (by default Qwen/Qwen3.8-27B) text summaries of gameplay
clips and has it write a game rulebook for SCALAR (Self-supervised Composition
and Learning of Skills with LLM Planning and RL, arXiv:2603.09036), in the form
described in SCALAR/rulebooks/README.md: a plain Markdown file in
SCALAR/rulebooks/ named vlm_*.md, selected with run.rulebook=rulebooks/<file>.md.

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

No API key is needed. The model runs in one of two ways:
    hf      (default) in this process, with Hugging Face transformers. Needs
            torch and transformers. The default model is a 56 GB download on
            first use and needs about 60 GB of GPU memory (an 80 GB GPU, or
            two 48 GB GPUs with accelerate). On a laptop, pass a small --model
            such as Qwen/Qwen3-1.7B.
    server  on an OpenAI-compatible server that is already running, such as
            vLLM (as SCALAR uses on OSCAR) or Ollama. Needs no extra packages.
            On one 48 GB GPU, serve the default's FP8 build,
            Qwen/Qwen3.8-27B-FP8.

Usage:
    python generate_scalar_rulebook.py --summaries clip_summaries.json
    python generate_scalar_rulebook.py --summaries summaries/ --output SCALAR/rulebooks/vlm_run2.md
    python generate_scalar_rulebook.py --summaries clip_summaries.json --backend server \\
        --base_url http://localhost:8000/v1 --model Qwen/Qwen3.8-27B-FP8
    python generate_scalar_rulebook.py --summaries clip_summaries.json --model Qwen/Qwen3-1.7B
    python generate_scalar_rulebook.py --summaries clip_summaries.json --print_prompt  # no model
"""

import os
import re
import sys
import json
import time
import hashlib
import logging
import argparse
import datetime
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per file during model downloads


def find_scalar_dir() -> Path:
    """
    SCALAR/ next to this script or in a folder above it, so the copy in
    SCALAR_Rulebook_Generation/ also writes to the project's SCALAR/rulebooks/
    """
    here = Path(__file__).resolve().parent
    for folder in (here, *here.parents):
        if (folder / "SCALAR" / "rulebooks").is_dir():
            return folder / "SCALAR"
    return here / "SCALAR"


SCALAR_DIR = find_scalar_dir()
RULEBOOK_DIR = SCALAR_DIR / "rulebooks"
INTERFACE_SPEC = SCALAR_DIR / "scalar" / "env" / "interface_spec.md"

# Qwen3.8-27B (Apache 2.0, not gated), a hybrid reasoning model that runs without
# its reasoning phase unless --thinking is given. Its bf16 weights are 56 GB, so
# --backend hf needs an 80 GB GPU or two 48 GB ones; on one 48 GB GPU, serve the
# official FP8 build (Qwen/Qwen3.8-27B-FP8) with vLLM and use --backend server.
# Small models for a laptop: Qwen/Qwen3-1.7B (4 GB), Qwen/Qwen3-4B-Instruct-2507 (8 GB)
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_BASE_URL = "http://localhost:8000/v1"  # SCALAR's llm.base_url (vLLM)
API_KEY_ENV = "LLM_API_KEY"  # SCALAR's llm.api_key_env; only for servers started with a key
SERVER_TIMEOUT_S = 3600  # one request returns the whole rulebook, which can take minutes

# Sampling from a model card's recommendations, used when --temperature isn't given.
# Matched against the lowercased model name, so the FP8 build is covered too. Only
# for models whose shipped generation_config.json doesn't fit both modes: Qwen3.8's
# holds its thinking settings, so without this a run without --thinking would sample
# at temperature 1.0. presence_penalty only reaches a server; transformers has none.
RECOMMENDED_SAMPLING: Dict[str, Dict[bool, Dict[str, float]]] = {
    "qwen3.8-27b": {  # model card, "Best Practices"
        True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
               "presence_penalty": 0.0},
        False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5},
    },
}


def sampling_settings(model: str, thinking: bool, temperature: Optional[float]) -> Dict[str, float]:
    """
    The sampling settings sent with each request: just --temperature if given,
    else a model card's recommendation for this mode, else none (the model's own)
    """
    if temperature is not None:
        return {"temperature": temperature}
    name = model.lower()
    for key, modes in RECOMMENDED_SAMPLING.items():
        if key in name:
            return dict(modes[thinking])
    return {}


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
- Leave a section's list empty if the clips show nothing about it.

<output_format>
Answer with one JSON object and nothing else, in this form:
{format_example}

Each rule has:
- "rule": one self-contained sentence stating the rule
- "basis": {bases}
- "evidence": a list of the ids of the clips that support the rule

The sections, and what belongs in each:
{section_list}
</output_format>"""

SUMMARIES_ONLY = (
    "Base every rule on the summaries, not on what you know about Crafter, "
    "Minecraft or similar games: the rulebook should hold only what the clips show."
)
PRIOR_KNOWLEDGE_ALLOWED = (
    "Where the summaries leave gaps, you may fill them from your own knowledge of "
    'Crafter. Mark those rules "prior_knowledge" and leave their evidence empty.'
)


def allowed_bases(use_prior_knowledge: bool) -> List[str]:
    return ["observed", "inferred"] + (["prior_knowledge"] if use_prior_knowledge else [])


def format_example() -> str:
    """A skeleton of the JSON answer, with every section key spelled out."""
    rule = '{"rule": "...", "basis": "...", "evidence": ["<clip id>", ...]}'
    lines = [
        "{",
        '  "overview": "<two or three sentences on what the game is and what the '
        'player works toward, as far as the clips show>",',
        '  "sections": {',
    ]
    keys = list(SECTIONS)
    for key in keys:
        lines.append(f'    "{key}": [{rule}, ...]' + ("," if key != keys[-1] else ""))
    lines += [
        "  },",
        '  "open_questions": ["<a contradiction between clips, or an important unknown>", ...]',
        "}",
    ]
    return "\n".join(lines)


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
        format_example=format_example(),
        bases="one of " + ", ".join(f'"{b}"' for b in allowed_bases(use_prior_knowledge)),
        section_list="\n".join(
            f'- "{key}": {description}' for key, (_, description) in SECTIONS.items()
        ),
    )


def build_schema(use_prior_knowledge: bool) -> Dict[str, Any]:
    """
    JSON schema the answer must follow. Every answer is checked against it,
    and the server backend also asks the server to enforce it while generating.
    """
    rule = {
        "type": "object",
        "properties": {
            "rule": {
                "type": "string",
                "description": "One self-contained sentence stating the rule",
            },
            "basis": {"type": "string", "enum": allowed_bases(use_prior_knowledge)},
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
# Open-weight model backends
# =============================================================================

Messages = List[Dict[str, str]]


@dataclass
class Reply:
    text: str
    truncated: bool  # stopped at the token limit before finishing
    input_tokens: int
    output_tokens: int


class HFBackend:
    """Runs an open-weight chat model in this process with Hugging Face transformers."""

    def __init__(self, model_name: str, thinking: bool, sampling: Dict[str, float],
                 seed: int):
        import torch
        import transformers
        from packaging import version
        from transformers import AutoConfig, AutoTokenizer

        transformers.set_seed(seed)
        self.thinking = thinking
        self.sampling = sampling

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
            logger.warning("No GPU found; generating on the CPU will be very slow")
        # The checkpoint's own dtype (bf16 for Qwen3), except on GPUs without bf16 (V100)
        dtype = (torch.float16 if device == "cuda" and not torch.cuda.is_bf16_supported()
                 else "auto")
        # transformers 4.56 renamed torch_dtype to dtype
        dtype_arg = ("dtype" if version.parse(transformers.__version__) >= version.parse("4.56")
                     else "torch_dtype")
        # device_map needs accelerate; without it, load onto one device instead
        try:
            import accelerate  # noqa: F401
            placement = {"device_map": "auto"}
        except ImportError:
            placement = {}

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if not self.tokenizer.chat_template:
            raise RuntimeError(f"{model_name} has no chat template; use an "
                               "instruction-tuned (chat) model")
        # Checkpoints with a vision encoder, like Qwen3.8, load with their weights
        # only through the image-text class (the text-only class leaves its layers
        # uninitialised); the prompts here are text only
        if hasattr(AutoConfig.from_pretrained(model_name), "vision_config"):
            from transformers import AutoModelForImageTextToText as AutoModel
        else:
            from transformers import AutoModelForCausalLM as AutoModel
        self.model = AutoModel.from_pretrained(
            model_name, **{dtype_arg: dtype}, **placement
        )
        if not placement:
            self.model.to(device)
        self.model.eval()

    def chat(self, messages: Messages, max_tokens: int) -> Reply:
        import torch

        # enable_thinking switches Qwen3-style reasoning on or off; templates
        # without the switch ignore it
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.thinking,
        )
        # The template already holds any special tokens the model needs
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.device)

        # Without sampling settings, use the ones the model ships with
        options: Dict[str, Any] = {"max_new_tokens": max_tokens}
        temperature = self.sampling.get("temperature")
        if temperature is not None:
            options["do_sample"] = temperature > 0
            if temperature > 0:
                options["temperature"] = temperature
                options.update({k: v for k, v in self.sampling.items()
                                if k in ("top_p", "top_k", "min_p")})
        if self.tokenizer.pad_token_id is not None:
            options["pad_token_id"] = self.tokenizer.pad_token_id

        with torch.no_grad():
            output = self.model.generate(**inputs, **options)
        num_input = inputs["input_ids"].shape[1]
        new_tokens = output[0, num_input:]

        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        truncated = len(new_tokens) >= max_tokens and new_tokens[-1].item() not in eos
        return Reply(
            text=self.tokenizer.decode(new_tokens, skip_special_tokens=True),
            truncated=truncated,
            input_tokens=num_input,
            output_tokens=len(new_tokens),
        )


class ServerBackend:
    """
    Sends the request to an OpenAI-compatible chat server, such as vLLM or
    Ollama, which is asked to keep its answer to the rulebook schema.
    """

    def __init__(self, base_url: str, model_name: str, thinking: bool,
                 sampling: Dict[str, float], seed: int, schema: Dict[str, Any]):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model_name = model_name
        self.thinking = thinking
        self.sampling = sampling
        self.seed = seed
        self.schema = schema

    def chat(self, messages: Messages, max_tokens: int) -> Reply:
        body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "seed": self.seed,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "rulebook", "schema": self.schema, "strict": True},
            },
        }
        # Without sampling settings, the server uses the model's own. vLLM takes
        # top_k and min_p as extra fields of the request
        body.update(self.sampling)
        if not self.thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}  # vLLM, Qwen3

        headers = {"Content-Type": "application/json"}
        if os.environ.get(API_KEY_ENV):
            headers["Authorization"] = f"Bearer {os.environ[API_KEY_ENV]}"
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"), headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
                data = json.load(response)
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace").strip()[:1000]
            raise RuntimeError(f"the server at {self.url} answered {e.code}: {detail}") from e
        except OSError as e:  # connection refused, unknown host, timeout
            reason = getattr(e, "reason", e)
            raise RuntimeError(
                f"could not reach a server at {self.url} ({reason}). Start one first "
                "(see README_SCALAR_RULEBOOK.md), or use --backend hf"
            ) from e
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"the server at {self.url} sent a response that isn't an "
                               f"OpenAI-style chat completion: {e!r}") from e

        usage = data.get("usage") or {}
        return Reply(
            text=text,
            truncated=choice.get("finish_reason") == "length",
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


# =============================================================================
# Reading the answer
# =============================================================================

def strip_reasoning(text: str) -> str:
    """Drop reasoning a thinking model wrote before its answer (<think>...</think>)."""
    return text.rsplit("</think>", 1)[-1].strip()


def extract_json(text: str) -> Dict[str, Any]:
    """
    The rulebook object in an answer. Models sometimes wrap it in a code fence
    or put text around it, so this takes the last complete JSON object with
    "sections" in it.
    """
    decoder = json.JSONDecoder()
    found = []
    start = text.find("{")
    while start != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict) and "sections" in obj:
            found.append(obj)
        start = text.find("{", end)
    if not found:
        raise ValueError('the answer has no complete, valid JSON object with a "sections" '
                         "key (check for trailing commas or unescaped quotes)")
    return found[-1]


def tidy(rulebook: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fix harmless departures from the schema so they don't cost a retry: add
    empty lists the model left out, drop extra keys, and turn numeric clip ids
    into strings. Section names are left alone, because rules in an unknown
    section would silently disappear from the rulebook.
    """
    rulebook = {k: v for k, v in rulebook.items()
                if k in ("overview", "sections", "open_questions")}
    rulebook.setdefault("open_questions", [])
    sections = rulebook.get("sections")
    if isinstance(sections, dict):
        for key in SECTIONS:
            if sections.get(key) is None:
                sections[key] = []
            if not isinstance(sections[key], list):
                continue
            for i, rule in enumerate(sections[key]):
                if not isinstance(rule, dict):
                    continue
                rule = {k: v for k, v in rule.items() if k in ("rule", "basis", "evidence")}
                if isinstance(rule.get("evidence"), list):
                    rule["evidence"] = [
                        str(c) if isinstance(c, int) and not isinstance(c, bool) else c
                        for c in rule["evidence"]
                    ]
                sections[key][i] = rule
    return rulebook


def schema_errors(value: Any, schema: Dict[str, Any], where: str = "answer") -> List[str]:
    """Where value breaks the schema (the subset build_schema uses)."""
    kind = schema["type"]
    if kind == "string":
        if not isinstance(value, str):
            return [f"{where} must be a string"]
        if "enum" in schema and value not in schema["enum"]:
            return [f"{where} is \"{value}\" but must be one of: {', '.join(schema['enum'])}"]
        return []
    if kind == "array":
        if not isinstance(value, list):
            return [f"{where} must be a list"]
        return [error for i, item in enumerate(value)
                for error in schema_errors(item, schema["items"], f"{where}[{i}]")]
    if not isinstance(value, dict):
        return [f"{where} must be a JSON object"]
    properties = schema["properties"]
    errors = [f'{where} is missing "{key}"' for key in schema["required"] if key not in value]
    for key, item in value.items():
        if key in properties:
            errors += schema_errors(item, properties[key], f"{where}.{key}")
        elif schema.get("additionalProperties") is False:
            errors.append(f'{where} has an unknown key "{key}"; the allowed keys are: '
                          f"{', '.join(properties)}")
    return errors


def request_rulebook(
    backend: Any,
    user_prompt: str,
    schema: Dict[str, Any],
    max_tokens: int,
    retries: int,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """
    Ask the model for a rulebook. If the answer isn't valid JSON in the
    schema, show the model what is wrong and ask again, up to `retries` times.
    Returns the rulebook and the attempt and token counts.
    """
    messages: Messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    stats = {"attempts": 0, "input_tokens": 0, "output_tokens": 0}
    errors: List[str] = []
    for attempt in range(1, retries + 2):
        started = time.time()
        reply = backend.chat(messages, max_tokens)
        stats["attempts"] = attempt
        stats["input_tokens"] += reply.input_tokens
        stats["output_tokens"] += reply.output_tokens
        logger.info(f"Attempt {attempt}: {reply.output_tokens} tokens "
                    f"in {time.time() - started:.0f} s")
        if reply.truncated:
            raise RuntimeError(
                f"the answer reached --max_tokens ({max_tokens}) before it finished; "
                "raise --max_tokens, or leave out --thinking"
            )

        answer = strip_reasoning(reply.text)
        try:
            rulebook = tidy(extract_json(answer))
            errors = schema_errors(rulebook, schema)
        except ValueError as e:
            errors = [str(e)]
        if not errors:
            return rulebook, stats

        logger.warning(f"Attempt {attempt}: the answer doesn't fit the format "
                       f"({len(errors)} problem{'s' if len(errors) > 1 else ''}, "
                       f"e.g. {errors[0]})")
        messages = messages + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Your answer has these problems:\n- "
                + "\n- ".join(errors[:20])
                + "\nReturn the complete corrected JSON object only."},
        ]
    raise RuntimeError(f"no valid rulebook after {stats['attempts']} attempts; the last "
                       f"answer had these problems: {'; '.join(errors[:5])}")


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
        description="Generate a SCALAR rulebook from gameplay clip summaries with an "
                    "open-weight LLM"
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
        "--backend", type=str, default="hf", choices=["hf", "server"],
        help="hf: run the model in this process with transformers; server: use an "
             "OpenAI-compatible server (vLLM, Ollama) that is already running"
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help="hf: Hugging Face model id or local folder of an instruction-tuned model; "
             "server: the model name the server serves"
    )
    parser.add_argument(
        "--base_url", type=str, default=DEFAULT_BASE_URL,
        help=f"Server address for --backend server (Ollama: http://localhost:11434/v1). "
             f"If the server was started with an API key, put it in {API_KEY_ENV}"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=None,
        help="Maximum answer length in tokens, including any reasoning "
             "(default: 8192, or 16384 with --thinking)"
    )
    parser.add_argument(
        "--thinking", action="store_true",
        help="Let a hybrid reasoning model (such as the default) reason before it "
             "answers: the rules may be more careful, but a run takes several times "
             "longer. Models without a reasoning phase ignore it"
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature; 0 for greedy decoding (default: the model "
             "card's settings for Qwen3.8-27B, else those the model ships with)"
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for sampling"
    )
    parser.add_argument(
        "--retries", type=int, default=2,
        help="How many times to ask again when the answer isn't valid rulebook JSON"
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
        help="Print the prompt and exit without running the model"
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

    # Check the output before loading the model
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

    thinking = args.thinking
    max_tokens = args.max_tokens or (16384 if thinking else 8192)
    sampling = sampling_settings(args.model, thinking, args.temperature)
    if sampling:
        logger.info("Sampling: " + ", ".join(f"{k}={v}" for k, v in sampling.items()))
    if args.backend == "hf":
        logger.info(f"Loading {args.model} (downloaded from Hugging Face on first use)")
        try:
            backend = HFBackend(args.model, thinking, sampling, args.seed)
        except ImportError as e:
            sys.exit(f"ERROR: {e}. --backend hf needs torch and transformers "
                     "(pip install torch transformers), or use --backend server")
        except (OSError, ValueError, RuntimeError) as e:
            # Unknown or gated model, no network, no chat template, or an
            # architecture this transformers version doesn't know
            sys.exit(f"ERROR: could not load {args.model}: {e}")
    else:
        backend = ServerBackend(args.base_url, args.model, thinking, sampling,
                                args.seed, schema)

    logger.info(f"Asking {args.model} for a rulebook "
                f"({'with' if thinking else 'without'} reasoning)")
    try:
        rulebook, stats = request_rulebook(
            backend, user_prompt, schema, max_tokens, args.retries
        )
    except RuntimeError as e:
        hint = ""
        if "out of memory" in str(e).lower():
            hint = (" (serve Qwen/Qwen3.8-27B-FP8 with vLLM and use --backend server, "
                    "try a smaller --model such as Qwen/Qwen3-1.7B, a lower --max_tokens, "
                    "or leave out --thinking)")
        sys.exit(f"ERROR: {e}{hint}")

    warnings = check_evidence(rulebook, [clip_id for clip_id, _ in clips])
    for warning in warnings:
        logger.warning(warning)

    rules = [rule for key in SECTIONS for rule in rulebook["sections"][key]]
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_suffix(".json")

    # The rulebook is written as UTF-8 bytes; its SHA-256 identifies it in SCALAR runs
    rulebook_sha256 = None
    if rules:
        title = args.title or f"Crafter rulebook (VLM, from {len(clips)} gameplay clip summaries)"
        note = source_note(args.model, len(clips), args.summaries, json_path.name,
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
                "backend": args.backend,
                "model": args.model,
                "base_url": args.base_url if args.backend == "server" else None,
                "thinking": thinking,
                "max_tokens": max_tokens,
                "temperature": args.temperature,
                "sampling": sampling,
                "seed": args.seed,
                "use_prior_knowledge": args.use_prior_knowledge,
                **stats,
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
