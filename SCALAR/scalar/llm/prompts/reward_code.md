Write the JAX termination and reward functions for ONE skill.

# Observable state interface (functions, rules and allowed names)
{{INTERFACE}}

# Skill
{{SKILL}}

# Reward design to implement
{{DESIGN}}

# Requirements
- Define exactly `task_is_done(prev, curr, start, n)` and `task_reward(prev, curr, start, n)`.
- task_is_done returns True once the skill's gain has been obtained since `start` (for n executions, the amount given by the gain expression). Example: `return (curr.inventory.wood - start.inventory.wood) >= n`.
- task_reward = sparse + (sparse == 0.0) * dense, as a float32 scalar.
- No `if`, `for`, `while`, `and`, `or`, `not`, comprehensions, imports or Python builtins (no max/min/abs/bool/float). Use jnp.where, jnp.maximum, jnp.abs, &, |, ~ and `.astype(jnp.float32)`.
- A dense term based on distances must be 0 when either distance is BIG (not visible).

# Output
Return ONLY a JSON object: {"code": "<python source defining both functions>"}
