Infer the prerequisites and consumption of ONE skill.

# Rulebook
{{RULEBOOK}}

# Observable state interface
{{INTERFACE}}

# All skills (gains only)
{{SKILLS}}

# Skill to analyze
{{SKILL}}

# Instructions
Step 0, understand the skill: what does it produce?
Step 1, extract from the rulebook everything needed to perform it.
Step 2, requirements vs consumption:
  - `requirements`: what must be in the inventory, nearby, or unlocked BEFORE executing the skill n times. Requirements are a SUPERSET of consumption.
  - `consumption`: what executing the skill n times uses up.
  - Only DIRECT requirements. If a pickaxe is needed, list the pickaxe, not the materials used to make it.
  - Tools (pickaxes, swords) are durable. They may be required ("lambda n: 1") but are NEVER consumed.
  - A block that must be nearby (e.g. a crafting table) is a requirement with "lambda n: 1" under its placed name, and is never consumed.
  - Prefer requirement keys that existing skills provide: {{GAIN_KEYS}}. Any other key must be a valid interface name (inventory field, placed block, achievement).
  - Values are lambdas of n, e.g. "lambda n: 2*n". If the rulebook gives no exact quantity, give your best estimate. Inventory counts never exceed 9.
Step 3, `ephemeral`: true if the skill's effect is a block placed in the world rather than an inventory item.
- KEY FORMAT: every key in requirements / consumption / gain is a plain lowercase name such as "wood", "crafting_table" or "place_table". Never write code here (not A.PLACE_TABLE, not z.inventory.wood).

# Output
Return ONLY valid JSON:
{"skill_name": "{{SKILL_NAME}}", "reasoning": "<one or two sentences>", "requirements": {"<key>": "lambda n: ..."}, "consumption": {"<key>": "lambda n: ..."}, "ephemeral": false}
