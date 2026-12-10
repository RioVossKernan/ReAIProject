"""Launch the shared SCALAR loop with evaluation-only achievement flags."""
import ast
import re
import sys
from pathlib import Path

from .artifacts import atomic, save
from unittest.mock import patch


def main(argv):
    from scalar.analysis import trajectories
    from scalar.llm import stages
    from scalar import loop
    from flax import serialization
    from scalar.skills import codegen, spec

    native = "--native-prompts" in argv
    argv = [arg for arg in argv if arg != "--native-prompts"]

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

    compact = trajectories._compact

    def compact_without_achievements(state):
        values = compact(state)
        start = trajectories.NI + trajectories.NT
        return values.at[start:start + trajectories.NA].set(0)

    native_train = loop.Run.do_train
    native_stage = loop.train_stage

    def do_train(run):
        settings = set(run.cfg.get("comparison_checkpoints", []))
        in_stage = int(run.state["stage_frames"])
        cursor = int(run.state.get("comparison_frames", 0))
        offset = cursor - in_stage

        def capture(runner, frames):
            total = offset + frames
            run.state["comparison_frames"] = total
            if total not in settings:
                return
            target = Path(run.dir) / "comparison_checkpoints" / str(total)
            if (target / "ready.json").exists():
                return
            native_cfg = run.cfg.to_dict()
            native_cfg["run"]["dir"] = str(target)
            save(target / "config.json", native_cfg)
            save(target / "library/latest.json", run.lib.to_dict())
            survival = run.survival_ready() if native else run.state.get("survival_ready", {})
            save(target / "state.json", {"survival_ready": survival})
            atomic(target / "ckpt/params.msgpack",
                   lambda stream: stream.write(serialization.to_bytes(runner.params)))
            save(target / "ready.json", {"rl_steps": total})

        def train_stage(stage, runner, **kwargs):
            original = kwargs["checkpoint"]
            every = kwargs["ckpt_every"]
            done = kwargs["frames_done"]

            def checkpoint(current, frames):
                capture(current, frames)
                if ((frames - done) // stage.frames_per_update) % every == 0:
                    original(current, frames)

            current, result = native_stage(
                stage, runner, **{**kwargs, "checkpoint": checkpoint, "ckpt_every": 1}
            )
            capture(current, result.frames)
            return current, result

        with patch.object(loop, "train_stage", train_stage):
            return native_train(run)

    if native:
        with patch.object(loop.Run, "do_train", do_train):
            return loop.main(argv)

    with (
        patch.object(loop.Run, "do_train", do_train),
        patch.object(trajectories, "_compact", compact_without_achievements),
        patch.object(stages, "render", render_without_achievements),
        patch.object(spec, "ACHIEVEMENT_NAMES", ()),
        patch.object(spec, "GAIN_TYPES", tuple(kind for kind in spec.GAIN_TYPES if kind != "achievement")),
        patch.object(codegen, "_ALLOWED_NAMES", codegen._ALLOWED_NAMES - {"A"}),
        patch.object(codegen, "static_check", check_reward),
    ):
        return loop.main(argv)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--eval"]:
        from scalar import eval as evaluator
        from scalar.planner.planner import PlanError

        try:
            sys.exit(evaluator.main(sys.argv[2:]))
        except PlanError as error:
            print(f"Checkpoint has no evaluable goal plan: {error}", file=sys.stderr)
            sys.exit(6)
    sys.exit(main(sys.argv[1:]))
