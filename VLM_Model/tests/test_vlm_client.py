"""Tests for the VLM client side, against a stub OpenAI-compatible server (no GPU).

    python -m pytest -q VLM_Model/tests
"""
import json
import pathlib
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import vlm_client  # noqa: E402
from vlm_client import VLMClient, VLMError, read_clip, sample_frame_indices  # noqa: E402

MODEL = "stub/vlm"


class _Stub(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._send({"object": "list", "data": [{"id": MODEL, "object": "model", "created": 0,
                                                    "owned_by": "stub"}]})
        else:
            self._send({}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.requests.append(req)
        content = req["messages"][-1]["content"]
        n_images = sum(1 for c in content if isinstance(c, dict) and c.get("type") == "image_url") \
            if isinstance(content, list) else 0
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": MODEL,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant",
                                             "content": f"saw {n_images} images\nSKILL: collect_wood\n"
                                                        "DESCRIPTION: hit trees\n---"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


@pytest.fixture
def server():
    _Stub.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.fixture
def clip(tmp_path):
    """60-frame clip whose frame i is filled with value 4*i, so sampled frames are identifiable."""
    import imageio
    path = tmp_path / "clip.mp4"
    frames = [np.full((64, 64, 3), 4 * i, np.uint8) for i in range(60)]
    imageio.mimsave(path, frames, fps=10, macro_block_size=1)
    return path


def test_indices_are_even_and_span_the_clip():
    assert sample_frame_indices(200, 5) == [0, 50, 100, 149, 199]
    assert sample_frame_indices(3, 16) == [0, 1, 2]
    idx = sample_frame_indices(1000, 32)
    assert idx[0] == 0 and idx[-1] == 999 and len(idx) == 32
    gaps = np.diff(idx)
    assert gaps.max() - gaps.min() <= 1


def test_read_clip_samples_whole_clip_not_first_frames(clip):
    frames = read_clip(clip, 6)
    assert frames.shape == (6, 64, 64, 3) and frames.dtype == np.uint8
    means = frames.reshape(6, -1).mean(1)
    # Last sampled frame comes from the end of the clip (value ~236), not frame 5 (value 20).
    assert means[0] < 10 and means[-1] > 200
    assert np.all(np.diff(means) > 0)


def test_read_clip_raises_on_missing_file(tmp_path):
    with pytest.raises(Exception):
        read_clip(tmp_path / "nope.mp4", 4)


def test_describe_clip_sends_frames_and_caches(server, clip, tmp_path):
    c = VLMClient(base_url=server, model=MODEL, cache_dir=tmp_path / "cache", retries=1)
    c.check_server()
    frames = read_clip(clip, 8)
    out = c.describe_clip(frames, "what happens?", system="sys", frame_size=128, tag="t")
    assert out.startswith("saw 8 images")
    req = _Stub.requests[-1]
    assert req["model"] == MODEL and req["temperature"] == 0.0
    user = req["messages"][-1]["content"]
    assert [p["type"] for p in user] == ["image_url"] * 8 + ["text"]
    assert user[0]["image_url"]["url"].startswith("data:image/png;base64,")
    # Second identical call is served from the cache.
    assert c.describe_clip(frames, "what happens?", system="sys", frame_size=128) == out
    assert len(_Stub.requests) == 1 and c.usage["cached"] == 1


def test_fails_loudly_without_server():
    c = VLMClient(base_url="http://127.0.0.1:9/v1", model=MODEL, retries=1, timeout_s=2)
    with pytest.raises(VLMError):
        c.check_server()
    with pytest.raises(VLMError):
        c.chat([{"role": "user", "content": "hi"}])


def test_wrong_model_is_rejected(server):
    with pytest.raises(VLMError, match="not 'other/model'"):
        VLMClient(base_url=server, model="other/model", retries=1).check_server()


def test_write_rulebook_end_to_end(server, clip, tmp_path):
    import write_rulebook
    out = tmp_path / "vlm_test.md"
    rc = write_rulebook.main(["--clips", str(clip.parent), "--name", "test", "--out", str(out),
                              "--base_url", server, "--vlm_model", MODEL, "--num_frames", "4"])
    assert rc == 0
    text = out.read_text()
    assert text.startswith(f"# Crafter rulebook (VLM: {MODEL})")
    notes = json.loads(out.with_suffix(".notes.json").read_text())
    assert notes["clips"][0]["notes"].startswith("saw 4 images")
    assert _Stub.requests[-1]["messages"][-1]["content"].startswith("Below are notes")


def test_write_rulebook_exits_nonzero_without_server(clip, tmp_path):
    import write_rulebook
    rc = write_rulebook.main(["--clips", str(clip.parent), "--name", "x", "--out", str(tmp_path / "x.md"),
                              "--base_url", "http://127.0.0.1:9/v1", "--vlm_model", MODEL])
    assert rc == 1 and not (tmp_path / "x.md").exists()


def test_proposer_uses_client_and_refuses_without_vlm(server, clip):
    pytest.importorskip("torch")
    from skill_reward_proposer import SkillRewardProposer
    p = SkillRewardProposer(vlm_client=VLMClient(base_url=server, model=MODEL, retries=1), num_frames=4)
    assert p.load_model()
    skills = p.parse_skills_from_analysis(p.analyze_video(str(clip)))
    assert [s.name for s in skills] == ["collect_wood"]

    with pytest.raises(RuntimeError):
        SkillRewardProposer().load_model()
    with pytest.raises(RuntimeError):
        SkillRewardProposer().analyze_video(str(clip))
    assert SkillRewardProposer(mock=True).analyze_video(str(clip)).count("SKILL:") == 3


def test_defaults_point_at_onevision():
    assert vlm_client.DEFAULT_MODEL == "llava-hf/llava-onevision-qwen2-7b-ov-hf"


def test_read_clip_falls_back_to_opencv(clip, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "imageio", None)  # import imageio -> ImportError
    frames = read_clip(clip, 6)
    assert frames.shape == (6, 64, 64, 3) and frames.dtype == np.uint8
    means = frames.reshape(6, -1).mean(1)
    assert means[0] < 10 and means[-1] > 200 and np.all(np.diff(means) > 0)
