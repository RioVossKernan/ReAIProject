Design the reward for training a reinforcement-learning policy on ONE skill.

# Observable state interface
{{INTERFACE}}

# Skill
{{SKILL}}

# Instructions
- The SPARSE reward is given on the step where the skill makes progress toward its gain, e.g. (curr.inventory.wood - prev.inventory.wood).
- The DENSE reward is optional shaping. It guides the agent toward where progress can happen (e.g. getting closer to the relevant block or creature). Its coefficient must be at most 0.01.
- The DENSE reward must reward CHANGE, not being in a state: compute it from differences between `prev` and `curr` (e.g. `prev.block_dist[B.X] - curr.block_dist[B.X]`), so it is 0 on a step where nothing changed. Never give a bonus for being near or facing something or for holding an item (a bonus while asleep is fine: a sleeping agent can't act): the agent then earns reward every step by staying where it is, and learns to stay there instead of finishing the skill.
- The final reward will be: sparse + (sparse == 0) * dense.
- Use only fields from the interface. `prev` / `curr` are the states before / after a step, and `start` is the state when the skill began.

# Output
Return ONLY valid JSON with Python expressions (each a single `return ...` statement):
{"sparse_reward_only_function": "return <expression>", "dense_reward_function": "return <coefficient> * <expression>"}
