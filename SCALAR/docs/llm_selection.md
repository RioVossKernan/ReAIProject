# LLM selection

## Decision (2026-12-03): Claude API (`claude-sonnet-5-5`), `configs/anthropic.yaml`

After three OSCAR skeleton runs we switched from the local Qwen3-14B-AWQ to the Claude API:
- **Run 3** (vLLM working, 189 calls): the 14B model's reward code for a proposed `craft_wood_pickaxe`
  failed validation four times with the error fed back each time. Partly our prompt's fault
  (its `>= n` example; fixed in 0ec6a6b), but the model also couldn't recover from specific feedback.
  Reward code is SCALAR's hardest output.
- **Infrastructure:** no vLLM server to keep working across OSCAR's mixed GPU drivers, and a run needs
  1 GPU instead of 2 (`submit.sh api`).
- **Cost** (measured on run 3: 390k input + 383k output tokens): about $5 per skeleton-sized run at
  Sonnet 5.5's $2 / $10 per 1M tokens. Every answer is cached on disk, so resumes cost nothing.
- **Settings:** adaptive thinking at `effort: high`, streamed requests, prompt caching, and server-side
  refusal fallbacks (`fallbacks: "default"`). Claude 5.x models take no sampling parameters.

The vLLM path still works (`submit.sh run`, `configs/default.yaml`) and the section below stays as
the record of the open-weight choice.


## Earlier decision (2026-11-29): `Qwen/Qwen3-14B-AWQ`

The team chose this model as SCALAR's LLM: it writes skill specs, reward code and trajectory analyses. The choice is deliberately **conservative**: it must run reliably on one **24 GB** GPU of OSCAR's `gpu` partition (RTX 3090 / RTX A5000).

**Why**
- **Official 4-bit (AWQ) build from Qwen**, not a community quantization. It's a standard dense 14.8B model (40 layers, GQA 40 Q / 8 KV heads).
- **Fits with plenty of room:** ~10 GB of weights, leaving most of a 24 GB card for a 32k-token context. Our largest prompt is ~6k tokens.
- **Mature vLLM support:** the card asks for vLLM ≥ 0.8.5. AWQ is detected automatically from the model's config.
- **Apache-2.0 licence.**
- **Hybrid thinking mode** (on by default), which helps with SCALAR's hardest output: branch-free JAX reward code.
- **Small quantization loss** reported on the card (thinking mode, BF16 vs AWQ-int4): LiveBench 71.3 → 70.0, AIME24 79.3 → 77.0. The card reports no coding benchmark. Our `llmbench` is the real check.

**Alternatives considered** (from the official Hugging Face cards, 2026-11-29)

| Model | Card's coding numbers | Why not (on 24 GB) |
|---|---|---|
| Qwen3.8-27B (Aug 2026) | LiveCodeBench v6 90.3, SWE-bench Pro 61.7 | Official weights only in BF16 / FP8 (FP8 ≈ 28 GB+); 4-bit would be a community build |
| Qwen3.5-27B-GPTQ-Int4 (Feb 2026, official 4-bit) | LiveCodeBench v6 80.7, SWE-bench Verified 72.4 | Checkpoint files total 30.3 GB despite "Int4"; newer hybrid architecture with a vision encoder; the card and the vLLM recipe disagree on the required vLLM version |
| Qwen3-Coder-30B-A3B-Instruct | none on card | No official 4-bit build; community AWQ builds are ~18–20 GB and need `--enable-expert-parallel` |

**Upgrade path:** if a 48 GB card (L40S / A40 / RTX A6000, via `--gpu-type`) is available, benchmark `Qwen/Qwen3.8-27B-FP8` against this model with `llmbench` and switch if it is clearly better. Changing models means changing `SCALAR_LLM_MODEL` and the `llm.*` sampling values in `configs/default.yaml` to that model card's recommendations.

## Settings (already the defaults)

| Where | Setting | Value | Source |
|---|---|---|---|
| `slurm/common.sh` | `SCALAR_LLM_MODEL` | `Qwen/Qwen3-14B-AWQ` | |
| | `SCALAR_LLM_MAX_LEN` (vLLM `--max-model-len`) | 32768 | native context (131k needs YaRN; not used) |
| | `SCALAR_LLM_EXTRA` | `--enable-prefix-caching` | every prompt repeats the rulebook + interface spec |
| `configs/default.yaml` | `llm.temperature` | 0.6 | card: thinking mode |
| | `llm.sampling` | top_p 0.95, top_k 20, min_p 0, presence_penalty 1.5 | card: thinking mode; presence penalty "strongly recommended" for quantized models |
| | `llm.seed` | 0 | ours: reproducible sampled answers (and every answer is cached) |
| | `llm.max_tokens` | 16384 | ours: thinking happens before the answer; capped automatically to fit `llm.max_model_len` |

The client strips `<think>…</think>` reasoning (including an unclosed block when the answer is cut off), drops it from retry history, and tells the model when an answer was truncated. No vLLM reasoning parser is needed.

**GPU:** request Ampere cards (`--gpu-type` with the RTX A5000 / RTX 3090 names from `sinfo -p gpu -o %G`), where vLLM's 4-bit kernels are best supported. Avoid the Turing Quadro RTX 6000.

## vLLM version (2026-12-02)
The first rerun crashed on node `gpu2608` with `The NVIDIA driver on your system is too old (found version 12090)`. OSCAR's GPU nodes have **different driver versions**: some only support CUDA 12.9, while `vllm/vllm-openai:latest` (v0.34.0) is built for CUDA 13. We therefore pin **`vllm/vllm-openai:v0.32.0-cu129`**, the last vLLM release built for CUDA 12.9, which runs on every node (`SCALAR_VLLM_TAG` in `slurm/common.sh`).
That image ships a torchcodec built for CUDA 13, which crashes `vllm serve` at import even for text models (vLLM issues #60406, #63121). `setup_oscar.sh` writes a stub `torchcodec` package to `~/reai/vllm-shim`, and `serve_llm.sh` puts it first on the server's `PYTHONPATH`. vLLM then disables audio input, which SCALAR doesn't use. If you upgrade vLLM later, check whether the stub is still needed.

## Still to do on OSCAR
1. `SCALAR/slurm/setup_oscar.sh` downloads this model by default (~10 GB) into `$SCALAR_HF_HOME`.
2. `SCALAR/slurm/submit.sh llmbench -n bench-qwen3-14b-awq --gpu-type <ampere-type>`
3. Record the results here: `reward_code.pass_rate`, `reward_code.first_try_rate`, `prereqs.pass_rate`, `oracle.*`, `plan.ok`, tokens/time, the number of truncated answers (`usage.truncated`), plus the exact model revision (commit hash in the HF cache) and the vLLM version (`~/reai/images/vllm-version.txt`).

| Date | Model (revision) | vLLM | GPU | reward_code pass / first-try | prereqs pass | oracle path / key F1 / qty | plan ok | truncated |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## Sources
- [Qwen/Qwen3-14B-AWQ](https://huggingface.co/Qwen/Qwen3-14B-AWQ) · [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [Qwen/Qwen3.5-27B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) · [Qwen/Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) · [vLLM recipe: Qwen3.5-27B](https://recipes.vllm.ai/Qwen/Qwen3.5-27B)
