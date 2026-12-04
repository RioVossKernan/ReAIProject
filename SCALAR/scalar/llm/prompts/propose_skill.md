Planning failed: {{PROBLEM}}
Propose ONE new skill that provides the key "{{KEY}}", using the rulebook.

# Rulebook
{{RULEBOOK}}

# Observable state interface
{{INTERFACE}}

# Existing skills
{{SKILLS}}

# Instructions
- The new skill's primary gain must be "{{KEY}}". Gain types and key vocabulary are as in the interface.
- Requirements and consumption follow the same rules: requirements are a superset of consumption, list only direct requirements, and tools are durable. Prefer requirement keys that existing skills provide: {{GAIN_KEYS}}
- Do not duplicate an existing skill.
- KEY FORMAT: every key in requirements / consumption / gain is a plain lowercase name such as "wood", "crafting_table" or "place_table". Never write code here (not A.PLACE_TABLE, not z.inventory.wood).

# Output
Return ONLY valid JSON:
{"skill_name": "...", "description": "...", "gain": {"{{KEY}}": {"type": "...", "expression": "lambda n: ..."}}, "requirements": {...}, "consumption": {...}, "ephemeral": false}
