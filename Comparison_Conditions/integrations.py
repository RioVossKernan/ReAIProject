"""Contributor-owned service entry points."""
import importlib


def rulebook_pending(*, examples, settings):
    raise RuntimeError(
        "The shared VLM rulebook adapter has not been provided. Set rulebook.adapter "
        "to its module:function entry point. See Comparison_Conditions/README.md."
    )


def generate_rulebook(examples, settings):
    module, name = settings["adapter"].split(":", 1)
    generate = getattr(importlib.import_module(module), name)
    result = generate(examples=examples, settings=settings["inference"])
    if (not isinstance(result, dict) or not isinstance(result.get("rulebook"), str)
            or not result["rulebook"].strip() or not isinstance(result.get("calls"), list)
            or not result["calls"]
            or any(not {"prompt", "response"} <= call.keys() for call in result["calls"])):
        raise ValueError("Rulebook adapter must return nonempty rulebook text and prompt/response records")
    return result
