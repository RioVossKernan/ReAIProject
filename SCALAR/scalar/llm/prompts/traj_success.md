A skill specification is a hypothesis. We trained a policy on it, and it now succeeds sometimes. Below are summaries of SUCCESSFUL executions. Use them to correct the specification's quantities so they match what was actually needed.

# Observable state interface
{{INTERFACE}}

# Other skills (gains)
{{SKILLS}}

# Current specification
{{SKILL}}

# Successful executions (state at skill start -> events -> state at skill end)
{{TRAJECTORIES}}

# Instructions
- `requirements`: the smallest amounts that were sufficient at the skill's start across these executions. If the agent always collected a material DURING the skill before succeeding, that material was needed. If the agent started with more than needed and some was left unused, lower the requirement.
- `consumption`: what decreased ON THE STEP that produced the skill's gain (the event line where the primary gain increases). Resources spent on OTHER actions during the execution (e.g. placing a table or making another tool) belong to other skills and are NOT this skill's consumption.
- If the agent repeatedly performs another skill's action during the execution before succeeding (e.g. places a table, then crafts), that is a sign a nearby/placed requirement was not met at the start. Keep that requirement (e.g. crafting_table), and do not inflate material quantities to pay for it.
- `gain`: what actually increased.
- Tools (pickaxes, swords) are DURABLE. Keep tool requirements that the skill needs, and never consume tools.
- Keep the skill's purpose and primary gain. Only fix quantities, missing or unnecessary requirements, and consumption.
- Prefer requirement keys that existing skills provide: {{GAIN_KEYS}}
- KEY FORMAT: every key in requirements / consumption / gain is a plain lowercase name such as "wood", "crafting_table" or "place_table". Never write code here (not A.PLACE_TABLE, not z.inventory.wood).

# Output
Return ONLY valid JSON:
{"reasoning": "<short>", "changed": true|false, "requirements": {...}, "consumption": {...}, "gain": {"<key>": {"type": "...", "expression": "lambda n: ..."}}}
