# SCALAR Rulebook Generation from Clip Summaries

`generate_scalar_rulebook.py` gives text summaries of Crafter gameplay clips to an open-weight language model (by default `Qwen/Qwen3-1.7B`) and has it write a game rulebook for [SCALAR](https://arxiv.org/abs/2603.09036). In SCALAR, a language model reads a game rulebook, proposes skills for a reinforcement learning agent, and then works out what each skill requires, what it uses up, and what it gains. This script writes that rulebook from what the clips show.

The output follows [SCALAR/rulebooks/README.md](SCALAR/rulebooks/README.md): a plain Markdown file in `SCALAR/rulebooks/`, named `vlm_*.md`, that you select with `run.rulebook=rulebooks/<file>.md`. The script also records which clips support each rule, so you can check every rule against the clips.

## Prerequisites

### Running the model

No API key or account is needed. The model runs in one of two ways, chosen with `--backend`:

- **`hf` (default):** the script loads the model itself with Hugging Face `transformers`. This needs `torch` and `transformers` (both in `requirements.txt`; Qwen3 needs `transformers>=4.51`), and `accelerate` if the model should be spread over several GPUs. The model is downloaded from Hugging Face on first use. Qwen models are not gated, so no Hugging Face token is needed. The default model is a 4 GB download (once; later runs use the cache) and needs about 5 GB of GPU memory in bf16, so it fits most GPUs and any Apple-silicon Mac. It also runs on the CPU, but slowly. Run it from the project root with the project's Python environment, not SCALAR's `.venv`.
- **`server`:** the script sends one request to an OpenAI-compatible server that is already running, such as vLLM (which SCALAR's own `llm` settings use) or Ollama. This needs no extra Python packages, and the model's memory belongs to the server. The server is asked to keep its answer to the rulebook's JSON schema.

  ```bash
  # vLLM, in its own environment (SCALAR/requirements_llm.txt)
  vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 32768
  python generate_scalar_rulebook.py --summaries clip_summaries.json --backend server \
      --model Qwen/Qwen3-4B-Instruct-2507

  # Ollama: its default context is too short for the prompt, so raise it when starting the server
  OLLAMA_CONTEXT_LENGTH=32768 ollama serve
  ollama pull qwen3:4b-instruct
  python generate_scalar_rulebook.py --summaries clip_summaries.json --backend server \
      --base_url http://localhost:11434/v1 --model qwen3:4b-instruct
  ```

  If the server was started with an API key (`vllm serve ... --api-key`), put the key in `LLM_API_KEY`, the variable SCALAR's config also uses.

To see the prompt without running the model, use `--print_prompt`.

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

2. Check the prompt (this doesn't run the model):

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
| `--backend` | `hf` | `hf`: run the model in this process with `transformers`; `server`: use a running OpenAI-compatible server (see [Running the model](#running-the-model)) |
| `--model` | `Qwen/Qwen3-1.7B` | For `hf`, a Hugging Face model id or a local folder holding an instruction-tuned model. For `server`, the model name the server serves |
| `--base_url` | `http://localhost:8000/v1` | Server address for `--backend server` (vLLM's default; Ollama uses `http://localhost:11434/v1`) |
| `--max_tokens` | 8192 (16384 with `--thinking`) | Maximum answer length in tokens, including any reasoning |
| `--thinking` | off | Let a hybrid reasoning model, such as `Qwen/Qwen3-8B`, reason before it answers. The rules may be more careful, but a run takes several times longer. Models without a reasoning phase, like the default, ignore it |
| `--temperature` | the model's own | Sampling temperature; `0` for greedy decoding. By default the sampling settings the model ships with are used |
| `--seed` | 0 | Random seed for sampling |
| `--retries` | 2 | How many times to ask again when the answer isn't valid rulebook JSON |
| `--use_prior_knowledge` | off | Let the model fill gaps from its own knowledge of Crafter (see the note under [How the Rules Are Written](#how-the-rules-are-written)) |
| `--title` | `Crafter rulebook (VLM, from N gameplay clip summaries)` | Heading of the rulebook |
| `--print_prompt` | off | Print the prompt and exit without running the model |

The default rulebook name comes from the summaries file or folder: `clip_summaries.json` gives `vlm_clip_summaries.md`. The script looks for `SCALAR/rulebooks/` next to itself and then in each folder above it, so the copy in `SCALAR_Rulebook_Generation/` also writes to the project's `SCALAR/rulebooks/`. If it finds none, it writes the rulebook to the current folder and warns. If you choose a name that doesn't start with `vlm_`, the script warns, because that's the naming in `SCALAR/rulebooks/README.md`.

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

> Source: written by Qwen/Qwen3-1.7B on 2026-12-01 from 3 text summaries of gameplay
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
  - The backend, the model, and the server address (for `--backend server`).
  - Whether the model reasoned first (`thinking`), the token limit (`max_tokens`), the temperature and seed, and whether prior knowledge was allowed.
  - How many attempts the model needed (`attempts`), token counts summed over all attempts, any warnings, the time of the run, and the full prompt.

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
- **Format checks:** the prompt describes the JSON the answer must take, and every answer is checked against that schema. The script ignores any reasoning before the answer, and a code fence or text around it. It also fixes harmless slips: it adds sections the model left out as empty, and drops keys it doesn't use. If the answer is still not valid, for example it has broken JSON, a `basis` that isn't allowed, or a section name that doesn't exist, the model is shown the problems and asked again, up to `--retries` times.
- **Evidence checks:** after the answer arrives, the script removes evidence ids that don't match any clip, and warns about `observed` or `inferred` rules that cite no clips. Warnings are printed and saved in the `.json`.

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

## Model Choice and Speed

- **Model:** the default is `Qwen/Qwen3-1.7B`: open-weight (Apache 2.0), not gated, and chosen for a short first download (4 GB) and quick runs. A small model writes simpler rules and makes more mistakes, so check the rulebook against the evidence in the `.json`. Any instruction-tuned chat model that `transformers` can load works with `--model`. Where downloads are fast and the GPU is larger, as on OSCAR, larger models write more careful rules: `Qwen/Qwen3-4B-Instruct-2507` (8 GB), or `Qwen/Qwen3-8B` (16 GB) with `--thinking`. You can also use `--backend server` with a vLLM server.
- **Reasoning:** hybrid models such as `Qwen/Qwen3-8B` can reason before they answer. That is off by default, because the reasoning usually takes most of the answer's tokens and makes a run several times longer; `--thinking` turns it on. With `--backend server`, vLLM keeps the reasoning only if it was started with `--reasoning-parser qwen3`. Otherwise the JSON schema it enforces starts the answer straight away.
- **Context length:** the prompt grows with the number and length of the summaries. The prompt and `--max_tokens` together must fit the model's context (32,768 tokens for the default model and Qwen3-8B, 262,144 for Qwen3-4B-Instruct-2507, or the `--max-model-len` of a vLLM server). The `.json` records the token counts of each run.
- **Speed:** the first run downloads the model once (4 GB for the default), and later runs load it from the cache. With the default model, a run on 15 clip summaries took 49 s on an Apple M5 Pro, 44 s of it generating about 2,200 tokens. `--thinking` and larger models take several times longer. A vLLM server is faster.
- **Reproducibility:** runs with the same model, seed and hardware usually give the same rulebook, although GPU arithmetic isn't fully deterministic. `--temperature 0` switches to greedy decoding.

## Troubleshooting

| Message | What to do |
|---------|------------|
| `--backend hf needs torch and transformers` | Install them (`pip install -r requirements.txt`), or use `--backend server`. |
| `could not load <model>` | Check the model id and your network connection. A gated model, such as Llama, needs `huggingface-cli login` and accepted terms. `does not recognize this architecture` means `transformers` is too old: `pip install -U transformers`. |
| `has no chat template` | `--model` is a base model. Use an instruction-tuned (chat) version. |
| `out of memory` | Use a smaller `--model` (such as `Qwen/Qwen3-1.7B`), lower `--max_tokens`, or leave out `--thinking`. Or use `--backend server` with a server on a larger GPU. |
| `could not reach a server at ...` | Start the server first, or check `--base_url`. It must end in `/v1`. |
| `the server at ... answered 400` | Often the prompt plus `--max_tokens` is longer than the server's context. Lower `--max_tokens`, or restart vLLM with a larger `--max-model-len`. |
| `the server at ... answered 401` | The server was started with an API key. Put it in `LLM_API_KEY`. |
| `the server at ... answered 404` | `--model` doesn't match the model name the server serves (for vLLM, see `/v1/models`). |
| `the answer doesn't fit the format` (warning) | The model is asked again with the problems listed. This is normal now and then, especially for small models. |
| `no valid rulebook after N attempts` | Raise `--retries`, or use a larger `--model`. `--backend server` makes the server enforce the format. |
| `could not load summaries from ...` | The file doesn't match a format above. The message says which entry or key is wrong. |
| `... already exists` | Choose a new `--output` name, or pass `--overwrite` if no run has used the old rulebook. |
| `--output must be a .md file` | Rulebooks are Markdown; give a path ending in `.md`. |
| `Not in interface_spec.md` | SCALAR's interface spec has changed. Update the name lists at the top of the script to match it. |
| `the answer reached --max_tokens` | The answer was cut off, usually during the model's reasoning. Run again with a larger `--max_tokens`, or leave out `--thinking`. |
| `the model wrote no rules` | The summaries didn't describe enough game mechanics. The `.json` is still written so you can inspect the response. |
| Warnings about rules that cite no clips | The rule has no clip evidence. Check it before relying on it, or remove it from the `.md` (and save it under a new name if a run has already used it). |
