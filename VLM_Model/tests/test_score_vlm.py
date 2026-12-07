import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
import score_vlm  # noqa: E402


def frame(materials, creatures=None, items=("health",), wood=0, daylight=1.0):
    inv = {"health": 9, "food": 9, "drink": 9, "energy": 9, "wood": wood}
    return {"inventory": inv, "daylight": daylight, "sleeping": False,
            "view": {"materials": materials, "creatures": creatures or {}, "items": list(items)}}


PRIVATE = {"died": False, "frames": [
    frame(["grass", "tree"], {"zombie": 1}, daylight=0.1),
    frame(["grass", "tree", "table"], {"zombie": 1}, items=("health", "wood"), wood=1, daylight=0.1),
]}


def test_truth():
    gt = score_vlm.truth(PRIVATE)
    assert {"zombie", "table", "tree", "night", "item:wood"} <= gt["present"]
    assert gt["salient"] == {"zombie", "table", "night"}
    assert gt["events"] == {"wood"}


def test_score_clip():
    notes = ("- It is night.\n- A zombie walks up; there are no cows.\n"
             "- A cow grazes.\n- The player opens a chest (unsure).\n"
             "- The drink bar shows a water drop.\n- The player collects wood from a tree.")
    r = score_vlm.score_clip(notes, score_vlm.truth(PRIVATE))
    assert r["wrong"] == ["cow"]          # "no cows" is skipped, "a cow grazes" is not
    assert r["foreign"] == ["chest"] and r["foreign_unsure"] == ["chest"]
    assert "water" not in r["wrong"]      # the drink icon is not water on screen
    assert r["salient_hit"] == ["night", "zombie"]
    assert r["events_hit"] == ["wood"]
