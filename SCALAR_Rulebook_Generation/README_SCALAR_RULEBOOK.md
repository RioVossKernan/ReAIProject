# SCALAR Rulebook Generation from Clip Summaries

`generate_scalar_rulebook.py` sends text summaries of Crafter gameplay clips to Claude and has it write a game rulebook for [SCALAR](https://arxiv.org/abs/2603.09036). In SCALAR, a language model reads a game rulebook, proposes skills for a reinforcement learning agent, and then works out what each skill requires, what it uses up, and what it gains. This script writes that rulebook from what the clips show.

The output follows [SCALAR/rulebooks/README.md](SCALAR/rulebooks/README.md): a plain Markdown file in `SCALAR/rulebooks/`, named `vlm_*.md`, that you select with `run.rulebook=rulebooks/<file>.md`. The script also records which clips support each rule, so you can check every rule against the clips.

## Prerequisites

### Dependencies

```bash
pip install "anthropic>=2.14.0"
```

The script needs only the Anthropic SDK; it doesn't use PyTorch, JAX or video libraries. Run it from the project root with the project's Python environment, not SCALAR's `.venv`. The SDK is also listed in `requirements.txt`.

### Credentials

Set an Anthropic API key, or sign in with the `ant` CLI:

```bash
export ANTHROPIC_API_KEY=...
# or
ant auth login
```

Each run makes one billed API call. To check what will be sent without calling the API, use `--print_prompt`.

### Clip summaries

The summaries are short descriptions of what happens in each clip. `llava_video_zero_shot.py` writes them with LLaVA-Video, to `clip_summaries.json` (Stage 2 in [README.md](README.md)), and this script reads that file as is. You can also write them by hand. The more concrete a summary is about inventory changes, nearby objects, and vitals, the more precise the rules can be.

## Quick Start

1. Write the summaries with `python llava_video_zero_shot.py --video_dir generated_videos`, or by hand to a file, for example `clip_summaries.json`:

   ```json
   [
     {"id": "clip_001", "summary": "The player walks up to a tree and uses do several times. Wood in the inventory goes up."},
     {"id": "clip_002", "summary": "Standing next to a table, the player makes a wood pickaxe, and some wood disappears from the inventory."},
     {"id": "clip_003", "summary": "At night a zombie walks up to the player, and the player's health drops."}
   ]
   ```

2. Check the prompt (this doesn't call the API):

   ```bash
   python generate_scalar_rulebook.py --summaries clip_summaries.json --print_prompt
   ```

3. Generate the rulebook:

   ```bash
   python generate_scalar_rulebook.py --summaries clip_summaries.json
   ```

   This writes `SCALAR/rulebooks/vlm_clip_summaries.md` (the rulebook) and `SCALAR/rulebooks/vlm_clip_summaries.json` (the rules with their evidence). It then prints how many rules ended up in each section, and the setting that selects the rulebook in SCALAR:

   ```
   Use it in SCALAR with: run.rulebook=rulebooks/vlm_clip_summaries.md
   ```

## Input Formats

`--summaries` accepts any of these:

| Format | Example |
|--------|---------|
| JSON list of objects | `[{"id": "clip_001", "summary": "..."}, ...]` |
| JSON list of strings | `["...", "..."]` (ids become `clip_1`, `clip_2`, ...) |
| JSON object mapping ids to summaries | `{"clip_001": "...", "clip_002": "..."}` |
| JSON object holding a list | `{"clips": [...]}` (also `summaries`, `videos` or `data`) |
| JSONL | one object per line |
| Directory | one `.txt` or `.md` file per clip; the file name is the clip id |

In JSON and JSONL objects, the clip id and the summary can use any of these key names:

- **Clip id:** `id`, `clip_id`, `clip`, `name`, `video`, `video_path` or `path`. For the last three, the file name without its extension is used, so `generated_videos/clip_001.mp4` becomes `clip_001`. An entry with no id gets one from its position.
- **Summary:** `summary`, `text`, `description`, `caption` or `response`.

Clip ids must be unique. Entries with an empty summary are skipped, with a warning.

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--summaries` | (required) | Summaries file or directory (see above) |
| `--output` | `SCALAR/rulebooks/vlm_<summaries name>.md` | Rulebook path; must end in `.md`. The `.json` is written next to it |
| `--overwrite` | off | Replace an existing rulebook (see [Using the Rulebook with SCALAR](#using-the-rulebook-with-scalar)) |
| `--model` | `claude-opus-5-5` | Claude model |
| `--effort` | `high` | How much the model reasons before answering: `low`, `medium`, `high`, `xhigh` or `max` |
| `--max_tokens` | 64000 | Maximum response length in tokens |
| `--use_prior_knowledge` | off | Let the model fill gaps from its own knowledge of Crafter (see the note under [How the Rules Are Written](#how-the-rules-are-written)) |
| `--title` | `Crafter rulebook (VLM, from N gameplay clip summaries)` | Heading of the rulebook |
| `--print_prompt` | off | Print the prompt and exit without calling the API |

The default rulebook name comes from the summaries file or folder: `clip_summaries.json` gives `vlm_clip_summaries.md`. If `SCALAR/rulebooks/` doesn't exist, the rulebook is written to the current folder. If you choose a name that doesn't start with `vlm_`, the script warns, because that's the naming in `SCALAR/rulebooks/README.md`.

## Outputs

### Rulebook (`.md`)

This is the text SCALAR's language model reads. It has the same layout as the stand-in rulebook `SCALAR/rulebooks/crafter_paper.md`:

- **Title:** a heading saying where the rulebook came from.
- **Source note:** a `> Source:` note giving the model that wrote the rulebook, the date, how many summaries it used, and where the evidence is.
- **Overview:** a short description of the game.
- **Rules:** one sentence per rule under these headings, in the stand-in's order: World, Survival, Creatures, Collecting resources, Crafting and placing, Plants, Actions and movement, Achievements, and Episode end. Sections with no rules are left out.

The format looks like this (the rules shown are illustrations, not real output):

```markdown
# Crafter rulebook (VLM, from 3 gameplay clip summaries)

> Source: written by claude-opus-5-5 on 2026-11-28 from 3 text summaries of gameplay
> clips (`clip_summaries.json`). It was written to contain only what the clips show.
> Where the clips don't show a quantity, the rule says it is unknown. The clips that
> support each rule are listed in `vlm_clip_summaries.json`.

A 2D survival game where the player gathers resources and crafts tools.

## Collecting resources
- Facing a tree and using do adds wood to the inventory.

## Crafting and placing
- make_wood_pickaxe needs a crafting_table nearby and uses up wood; the exact amount is unknown.
```

### Structured rules (`.json`)

The `.json` has two parts:

- **`rulebook`:** the rulebook as data.
  - `overview`: the short description of the game.
  - `sections`: each section's rules. Every rule has the text of the rule, its `basis`, and its `evidence` (the ids of the clips that support it).
  - `open_questions`: contradictions between clips and important unknowns. These are not included in the `.md`.
- **`metadata`:** details of the run:
  - `rulebook_file` and `rulebook_sha256`: the rulebook's file name and the SHA-256 of its bytes, so the record can be matched to SCALAR runs.
  - The summaries file and clip ids.
  - The model requested and the model that actually wrote the rulebook (`served_by`).
  - The effort level, and whether prior knowledge was allowed.
  - Token counts, any warnings, the time of the run, and the full prompt.

If the model writes no rules, the script saves only the `.json`, so you can inspect the response, and doesn't write a rulebook.

## How the Rules Are Written

- **Grounding:** by default, every rule must come from the summaries, not from what the model already knows about Crafter or Minecraft. This keeps to SCALAR's rule that its language model sees no game knowledge beyond the rulebook ("What the LLM may see" in `SCALAR/SCALAR_PLAN.md`).

  `--use_prior_knowledge` lets the model fill gaps from its own knowledge of Crafter. That breaks the clips-only comparison, so the script warns, the source note says so, and those rules are marked `prior_knowledge`.
- **Basis:** each rule is marked as one of:
  - `observed`: a summary describes it directly.
  - `inferred`: it follows from what the summaries show, but no summary states it. The rule itself says what is uncertain.
  - `prior_knowledge`: it comes from the model's own knowledge. This only appears with `--use_prior_knowledge`.
- **Quantities:** rules state what is required, what is used up, and what is gained. Where the summaries don't give a quantity, the rule says it is unknown rather than guessing.
- **Interface names:** the model is given the names from SCALAR's interface spec (`SCALAR/scalar/env/interface_spec.md`): inventory fields, player status, block types, creatures and achievements, plus Crafter's action names. SCALAR maps a rulebook's wording onto those names, so using them avoids mapping mistakes. The model is told these are names only, not evidence of how the game works. If a name in the script no longer appears in the interface spec, the script warns, so you can update its list.
- **Unreliable summaries:** the prompt warns the model that summaries can be wrong. They may come from automatic captioning, or from world-model-imagined videos like those in `generated_videos/`. It asks the model to prefer rules that several clips agree on.
- **Evidence checks:** after the response arrives, the script removes evidence ids that don't match any clip, and warns about `observed` or `inferred` rules that cite no clips. Warnings are printed and saved in the `.json`.

## Using the Rulebook with SCALAR

Select the rulebook with the override the script prints, for example:

```
run.rulebook=rulebooks/vlm_clip_summaries.md
```

SCALAR resolves this path relative to its own folder, whatever folder you launch it from. As `SCALAR/rulebooks/README.md` explains:

- **Wording:** no structure is required. SCALAR's language model maps the rulebook's wording onto the interface vocabulary.
- **Dropped concepts:** concepts the interface can't express are dropped at validation and logged in `runs/<run>/logs/events.jsonl`. Those logs are useful feedback for improving the summaries.
- **Hash:** every run records the rulebook's SHA-256 in `runs/<run>/state.json`. To find the generation record for a run, look for the `.json` whose `rulebook_sha256` is the same.

For that reason the script won't replace an existing rulebook unless you pass `--overwrite`. Replacing one breaks the link between the rulebook and the runs that used it. For a new version, choose a new `--output` name instead.

## Model, Cost, and Fallback

- **Model:** the default model is `claude-opus-5-5`, at `high` effort. The `--model` and `--effort` options change these.
- **Cost:** a run is billed for the prompt (roughly the length of all summaries combined, plus a fixed part) and for the response, including the model's reasoning. The `.json` records the input and output token counts of each run. For current prices, see Anthropic's pricing page.
- **Fallback:** if the model declines the request on policy grounds, the API automatically retries it on Anthropic's recommended substitute model. When that happens, the script logs a warning, the `.json` records the model that actually wrote the rulebook (`served_by`) and sets `fallback_used` to true, and the source note names that model.

## Troubleshooting

| Message | What to do |
|---------|------------|
| `no Anthropic credentials found` | Set `ANTHROPIC_API_KEY` or run `ant auth login`. |
| `Anthropic credentials were rejected` | The key or login is invalid or expired; replace it. |
| `could not load summaries from ...` | The file doesn't match a format above. The message says which entry or key is wrong. |
| `... already exists` | Choose a new `--output` name, or pass `--overwrite` if no run has used the old rulebook. |
| `--output must be a .md file` | Rulebooks are Markdown; give a path ending in `.md`. |
| `Not in interface_spec.md` | SCALAR's interface spec has changed. Update the name lists at the top of the script to match it. |
| `the response reached --max_tokens` | The answer was cut off. Run again with a larger `--max_tokens`. |
| `the model declined the request (category: ...)` | The model declined, and no fallback model took the request. Check the summaries for content unrelated to the game. |
| `the model wrote no rules` | The summaries didn't describe enough game mechanics. The `.json` is still written so you can inspect the response. |
| Warnings about rules that cite no clips | The rule has no clip evidence. Check it before relying on it, or remove it from the `.md` (and save it under a new name if a run has already used it). |
