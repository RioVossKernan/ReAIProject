A skill is failing during training. Its success rate is {{SUCCESS_RATE}} after {{FRAMES}} frames. Its specification is probably missing a prerequisite or has wrong quantities. Below are summaries of FAILED attempts.

# Rulebook
{{RULEBOOK}}

# Observable state interface
{{INTERFACE}}

# Other skills (gains)
{{SKILLS}}

# Current specification
{{SKILL}}

# Failed attempts
{{TRAJECTORIES}}

# Instructions
- Find why the attempts fail: a missing tool or material? a needed nearby block? quantities too low? Or did the agent die (health 0) or run out of time?
- Add missing prerequisites preferring keys that existing skills provide: {{GAIN_KEYS}}
- If the agent died because food, drink or energy ran out, add the item requirements that make the skill faster (e.g. materials it otherwise wastes time collecting). Do not add achievement requirements for this.
- Do not add requirements on health, food, drink or energy: the planner cannot provide them (survival skills interrupt the plan when they run low), so they are ignored.
- Tools are durable and never consumed.
- Keep the skill's purpose and primary gain.
- KEY FORMAT: every key in requirements / consumption / gain is a plain lowercase name such as "wood", "crafting_table" or "place_table". Never write code here (not A.PLACE_TABLE, not z.inventory.wood).

# Output
Return ONLY valid JSON:
{"reasoning": "<short>", "changed": true|false, "requirements": {...}, "consumption": {...}, "gain": {"<key>": {"type": "...", "expression": "lambda n: ..."}}}
