Write the JAX termination and reward functions for ONE skill.

# Observable state interface (functions, rules and allowed names)
{{INTERFACE}}

# Skill
{{SKILL}}

# Reward design to implement
{{DESIGN}}

# Target amounts (task_is_done must be True as soon as these are reached)
{{TARGETS}}

# Requirements
- Define exactly `task_is_done(prev, curr, start, n)` and `task_reward(prev, curr, start, n)`.
- task_is_done returns True once the skill's gain has been obtained since `start`. The amount needed is the gain expression evaluated at `n`; see "Target amounts" below. Compare against `n` only if the amount depends on `n`.
- task_reward = sparse + (sparse == 0.0) * dense, as a float32 scalar.
- No `if`, `for`, `while`, `and`, `or`, `not`, comprehensions, imports or Python builtins (no max/min/abs/bool/float). Use jnp.where, jnp.maximum, jnp.abs, &, |, ~ and `.astype(jnp.float32)`.
- For a skill that uses up materials (placing, crafting), task_is_done must detect the result itself: the placed block in front of / next to the player, the crafted item in the inventory, or the material dropping from `prev` to `curr` on that step. Never the net change in a material since `start`: the agent may collect more of it during the skill before using it.
- A dense term based on distances must be 0 when either distance is BIG (not visible).
- task_reward must be <= 0 when `prev` and `curr` are the same state (nothing happened): every dense term is a difference between `prev` and `curr`, never a function of `curr` alone. If the design above rewards being near/facing something or holding an item, rewrite that term as the change in it.

# Output
Return ONLY a JSON object: {"code": "<python source defining both functions>"}
