import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from notes_to_summaries import summaries  # noqa: E402


def test_summaries(tmp_path):
    notes = {"clips": [
        {"clip": "a_00000.mp4", "notes": "- A cow walks.\n- Player holds a yellow object (possibly a torch)."},
        {"clip": "a_00001.mp4", "notes": "- A creature resembling a skeleton stands still."},
    ]}
    f = tmp_path / "x.notes.json"
    f.write_text(json.dumps(notes))
    assert summaries([f]) == [{"id": "a_00000", "summary": "- A cow walks."}]
    assert len(summaries([f], keep_hedged=True)) == 2
