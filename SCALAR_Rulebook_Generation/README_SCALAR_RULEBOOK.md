# SCALAR Rulebook Generation from Clip Summaries

`generate_scalar_rulebook.py` gives text summaries of Crafter gameplay clips to an open-weight language model (by default [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)) and has it write a game rulebook for [SCALAR](https://arxiv.org/abs/2603.09036). In SCALAR, a language model reads a game rulebook, proposes skills for a reinforcement learning agent, and then works out what each skill requires, what it uses up, and what it gains. This script writes that rulebook from what the clips show.

The output follows [SCALAR/rulebooks/README.md](SCALAR/rulebooks/README.md): a plain Markdown file in `SCALAR/rulebooks/`, named `vlm_*.md`, that you select with `run.rulebook=rulebooks/<file>.md`. The script also records which clips support each rule, so you can check every rule against the clips.

## Prerequisites

### Running the model

No API key or account is needed. The model runs in one of two ways, chosen with `--backend`:

- **`hf` (default):** the script loads the model itself with Hugging Face `transformers`. This needs `torch` and `transformers` (both in `requirements.txt`), and `accelerate` if the model should be spread over several GPUs. The default model's architecture (`qwen3_5`) needs a recent `transformers`; it was checked with 5.7.0. The model is downloaded from Hugging Face on first use. Qwen models are not gated, so no Hugging Face token is needed. The default model is a **56 GB** download (once; later runs use the cache) and needs about 60 GB of GPU memory in bf16: an 80 GB GPU, or two 48 GB GPUs with `accelerate`. It does not fit a laptop; there, pass a small model such as `--model Qwen/Qwen3-1.7B` (4 GB, about 5 GB of memory, runs on any Apple-silicon Mac). Run it from the project root with the project's Python environment, not SCALAR's `.venv`.
- **`server`:** the script sends one request to an OpenAI-compatible server that is already running, such as vLLM (which SCALAR's own `llm` settings use) or Ollama. This needs no extra Python packages, and the model's memory belongs to the server. The server is asked to keep its answer to the rulebook's JSON schema.

  ```bash
  # vLLM, in its own environment (SCALAR/requirements_llm.txt). The FP8 build of the
  # default model fits one 48 GB GPU; the prompts are text only, so allow no images
  vllm serve Qwen/Qwen3.8-27B-FP8 --max-model-len 32768 \
      --limit-mm-per-prompt '{"image": 0, "video": 0}'
  python generate_scalar_rulebook.py --summaries clip_summaries.json --backend server \
      --model Qwen/Qwen3.8-27B-FP8

  # Ollama: its default context is too short for the prompt, so raise it when starting the server
  OLLAMA_CONTEXT_LENGTH=32768 ollama serve
  ollama pull qwen3:4b-instruct
  python generate_scalar_rulebook.py --summaries clip_summaries.json --backend server \
      --base_url http://localhost:11434/v1 --model qwen3:4b-instruct
  ```

  If the server was started with an API key (`vllm serve ... --api-key`), put the key in `LLM_API_KEY`, the variable SCALAR's config also uses.

### Running the default model on OSCAR

`oscar/vlm_job.sh` serves any model with vLLM in the job, waits until it is healthy, and runs a command against it, so it also serves the rulebook model. It uses the VLM image and the `$vlm_binds` setup from [Running the VLM](../oscar/README.md#running-the-vlm-rulebook-from-gameplay-clips). Jobs run offline, so download the weights first:

```bash
source oscar/env.sh
oscar/vlm_download.sh Qwen/Qwen3.8-27B-FP8          # about 30 GB, CPU job
REAI_BINDS=$vlm_binds oscar/submit.sh -n rulebook-llm -g 1 --gpu-type l40s -c 8 -m 64G \
  -t 01:00:00 --sif ~/reai/images/reai-vlm.sif -- \
  env VLM_MODEL=Qwen/Qwen3.8-27B-FP8 VLM_MAX_IMAGES=0 bash oscar/vlm_job.sh bash -c \
  'python3 SCALAR_Rulebook_Generation/generate_scalar_rulebook.py --summaries clip_summaries.json \
     --backend server --base_url "$VLM_BASE_URL" --model "$VLM_MODEL"'
```

Set `VLM_*` variables after `--`, with `env`, as above: the job starts the container with `--cleanenv`, so variables set before `oscar/submit.sh` don't reach it, and the job would serve the default VLM instead. The job runs in the repo checkout, so `--summaries` is relative to it (copy the summaries there first), and the rulebook is written to the checkout's `SCALAR/rulebooks/`.

The server backend needs only Python's standard library, so the script runs in the vLLM image as is. This setup has not been run on OSCAR yet; the pinned image is vLLM 0.32.0, and if its log (`vllm.log` in the run directory) says the `Qwen3_5ForConditionalGeneration` architecture is unknown, that vLLM is too old for this model. For `--thinking`, add `VLM_SERVE_ARGS="--reasoning-parser qwen3"`.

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
| `--model` | `Qwen/Qwen3.8-27B` | For `hf`, a Hugging Face model id or a local folder holding an instruction-tuned model. For `server`, the model name the server serves |
| `--base_url` | `http://localhost:8000/v1` | Server address for `--backend server` (vLLM's default; Ollama uses `http://localhost:11434/v1`) |
| `--max_tokens` | 8192 (16384 with `--thinking`) | Maximum answer length in tokens, including any reasoning |
| `--thinking` | off | Let a hybrid reasoning model, such as the default, reason before it answers. The rules may be more careful, but a run takes several times longer. Models without a reasoning phase ignore it |
| `--temperature` | the model card's | Sampling temperature; `0` for greedy decoding. Without it, Qwen3.8-27B uses its model card's settings for the mode (see [Model Choice and Speed](#model-choice-and-speed)), and other models the settings they ship with |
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

> Source: written by Qwen/Qwen3.8-27B on 2026-12-01 from 3 text summaries of gameplay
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
  - Whether the model reasoned first (`thinking`), the token limit (`max_tokens`), the temperature, the sampling settings sent (`sampling`) and seed, and whether prior knowledge was allowed.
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

- **Model:** the default is [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B): open-weight (Apache 2.0), not gated, a 27B hybrid reasoning model with a 262,144-token context. It replaced `Qwen/Qwen3-1.7B`, which was chosen for a short download rather than for careful rules. The checkpoint includes a vision encoder; the script loads it with the image-text model class, because only that class matches its weights, and sends text only. Its bf16 weights are 56 GB. The official FP8 build, `Qwen/Qwen3.8-27B-FP8`, has near-identical quality according to its card and fits one 48 GB GPU (L40S, A40, A6000) with vLLM. Any instruction-tuned chat model that `transformers` can load works with `--model`; on a laptop use `Qwen/Qwen3-1.7B` (4 GB) or `Qwen/Qwen3-4B-Instruct-2507` (8 GB). Check every rulebook against the evidence in the `.json`.
- **Sampling:** Qwen3.8's shipped settings are for its reasoning mode (temperature 1.0). Without `--temperature`, the script uses the model card's recommendations for the mode it runs in: without reasoning, temperature 0.7, top_p 0.8, top_k 20, min_p 0 and presence_penalty 1.5; with `--thinking`, temperature 1.0, top_p 0.95, top_k 20, min_p 0 and presence_penalty 0. `presence_penalty` only reaches a server, because `transformers` has no such option. `--temperature` replaces all of these.
- **Reasoning:** hybrid models such as the default can reason before they answer. That is off by default, because the reasoning usually takes most of the answer's tokens and makes a run several times longer; `--thinking` turns it on. With `--backend server`, vLLM keeps the reasoning only if it was started with `--reasoning-parser qwen3`. Otherwise the JSON schema it enforces starts the answer straight away.
- **Context length:** the prompt grows with the number and length of the summaries. The prompt and `--max_tokens` together must fit the model's context (262,144 tokens for the default model and Qwen3-4B-Instruct-2507, 32,768 for Qwen3-1.7B, or the `--max-model-len` of a vLLM server). The `.json` records the token counts of each run.
- **Speed:** the first run downloads the model once (56 GB for the default, about 30 GB for its FP8 build), and later runs load it from the cache. The default model's speed hasn't been measured yet. For comparison, `Qwen/Qwen3-1.7B` took 49 s on 15 clip summaries on an Apple M5 Pro, 44 s of it generating about 2,200 tokens; a 27B model is several times slower per token, and `--thinking` adds more. A vLLM server is faster than `--backend hf`.
- **Reproducibility:** runs with the same model, seed and hardware usually give the same rulebook, although GPU arithmetic isn't fully deterministic. `--temperature 0` switches to greedy decoding.

## Troubleshooting

| Message | What to do |
|---------|------------|
| `--backend hf needs torch and transformers` | Install them (`pip install -r requirements.txt`), or use `--backend server`. |
| `could not load <model>` | Check the model id and your network connection. A gated model, such as Llama, needs `huggingface-cli login` and accepted terms. `does not recognize this architecture` (or names `qwen3_5`) means `transformers` is too old: `pip install -U transformers`. |
| `has no chat template` | `--model` is a base model. Use an instruction-tuned (chat) version. |
| `out of memory` | The default needs about 60 GB. Serve `Qwen/Qwen3.8-27B-FP8` with vLLM and use `--backend server` (see [Running the default model on OSCAR](#running-the-default-model-on-oscar)), or use a smaller `--model` (such as `Qwen/Qwen3-1.7B`), a lower `--max_tokens`, or leave out `--thinking`. |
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
