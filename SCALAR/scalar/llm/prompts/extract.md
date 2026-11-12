Convert the game rulebook below into a structured knowledge base of SKILLS that an agent could learn.

# Rulebook
{{RULEBOOK}}

# Observable state interface
Skills must be expressed in this vocabulary:
{{INTERFACE}}

# Instructions
- Each skill has ONE primary goal. Put the primary gain first in `gain`.
- Every gain key must come from the interface vocabulary:
  - type "inventory": an inventory field ({{INVENTORY_FIELDS}})
  - type "achievement": a lowercase achievement name ({{ACHIEVEMENTS}})
  - type "intrinsic": one of health, food, drink, energy
  - type "placed": a block the player puts in the world ({{PLACEABLE}})
- `expression` is a Python lambda giving the amount gained when the skill is executed n times (e.g. "lambda n: n"). Tools are binary: "lambda n: 1".
- Cover everything the rulebook describes an agent doing: progression (collecting, crafting, placing) and survival (drinking, eating, sleeping, fighting).
- Do NOT include prerequisites or requirements. They are inferred in a later step.
- Use only what the rulebook states or clearly implies.
- skill_name is snake_case and describes the action, e.g. "collect_wood", "make_wood_pickaxe", "place_table".

# Output
Return ONLY valid JSON:
{"skills": [{"skill_name": "...", "description": "...", "gain": {"<key>": {"type": "inventory|achievement|intrinsic|placed", "expression": "lambda n: ...", "description": "optional"}}}]}
