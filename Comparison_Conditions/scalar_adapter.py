"""Launch the shared SCALAR loop with evaluation-only achievement flags."""
import ast
import re
import sys
from unittest.mock import patch


def main(argv):
    from scalar.llm import stages
    from scalar.loop import main as run_scalar
    from scalar.skills import codegen, spec

    render = stages.render
    static_check = codegen.static_check
    interface = re.sub(r"(?ms)^## Achievements\n.*?(?=^## |\Z)", "", stages.INTERFACE)
    interface = interface.replace("`A`, ", "")

    def render_without_achievements(name, **values):
        # Supply the interface through SCALAR's own template renderer. Filter
        # the template text while preserving model-provided rulebook verbatim.
        rulebook = values.pop("RULEBOOK", None)
        if rulebook is not None:
            values["RULEBOOK"] = "{{RULEBOOK}}"
        prompt = render(name, INTERFACE=interface, ACHIEVEMENTS="", **values)
        prompt = "\n".join(line for line in prompt.splitlines() if 'type "achievement"' not in line)
        prompt = (prompt.replace("|achievement", "").replace(", achievement)", ")")
                  .replace("nearby, or unlocked", "or nearby"))
        return prompt.replace("{{RULEBOOK}}", rulebook) if rulebook is not None else prompt

    def check_reward(source):
        tree = static_check(source)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and node.id == "A") or (
                isinstance(node, ast.Attribute) and node.attr == "achievements"
            ) or (isinstance(node, ast.Constant) and node.value == "achievements"):
                raise codegen.CodegenError("Achievement flags are reserved for evaluation")
        return tree

    with (
        patch.object(stages, "render", render_without_achievements),
        patch.object(spec, "ACHIEVEMENT_NAMES", ()),
        patch.object(spec, "GAIN_TYPES", tuple(kind for kind in spec.GAIN_TYPES if kind != "achievement")),
        patch.object(codegen, "_ALLOWED_NAMES", codegen._ALLOWED_NAMES - {"A"}),
        patch.object(codegen, "static_check", check_reward),
    ):
        return run_scalar(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
