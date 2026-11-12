# SCALAR on Craftax-Classic

A reimplementation of SCALAR (Zabounidis et al., arXiv 2603.09036). An LLM proposes skills (requirements, consumption, reward code) from a **text rulebook**, and PPO learns them in a curriculum to collect a diamond. The rulebook is pluggable: it will eventually come from a VLM watching world-model gameplay clips.

- Plan: [SCALAR_PLAN.md](SCALAR_PLAN.md)
- Progress and next steps: [STATUS.md](STATUS.md)

```
SCALAR/
  configs/         default.yaml (all hyperparameters)
  rulebooks/       text rulebooks (the only game knowledge the LLM sees)
  scalar/
    env/           abstract state z + interface spec given to the LLM
    skills/        spec, safe exprs, sandboxed codegen, validation, library, oracle
    planner/       count-aware backward chaining
    llm/           OpenAI-compatible client (vLLM), prompts, stages
    rl/            multi-head network, skill-chain executor, PPO, stage trainer
    analysis/      trajectory collection + summaries for the LLM
  tests/           pytest (python -m pytest -q -m "not slow")
```

Setup: see STATUS.md. Everything runs from this folder, with its own `.venv` and `requirements.txt`.
