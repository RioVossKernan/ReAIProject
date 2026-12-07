"""Client for a video VLM served by vLLM's OpenAI-compatible API, plus clip reading.

The VLM runs as a server (see oscar/vlm_job.sh); this module only talks HTTP, so it
needs `openai`, `numpy`, `imageio` and `pillow`, not torch or vllm.

- Frames are sampled evenly across the whole clip and sent as a sequence of images
  in one chat message (multi-image input, supported by LLaVA-OneVision and
  Qwen2.5-VL in vLLM).
- temperature 0 plus a disk cache keyed by (model, messages, params) makes runs
  replayable, mirroring SCALAR/scalar/llm/client.py.
- Failures raise VLMError. There is no silent fallback: a missing server must not
  turn into made-up skills.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import time
from typing import Callable, Optional, Sequence

import numpy as np

DEFAULT_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
DEFAULT_BASE_URL = "http://localhost:8000/v1"

Messages = list[dict]


class VLMError(Exception):
    """The VLM server is unreachable or a request failed after retries."""


# ---------------------------------------------------------------- frames
def sample_frame_indices(num_total: int, num_frames: int) -> list[int]:
    """`num_frames` indices spread evenly over [0, num_total - 1], first and last included."""
    if num_total <= 0:
        raise ValueError("clip has no frames")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if num_frames >= num_total:
        return list(range(num_total))
    return np.linspace(0, num_total - 1, num_frames).round().astype(int).tolist()


def read_clip(path: str | os.PathLike, num_frames: int) -> np.ndarray:
    """Read a video and return `num_frames` evenly spaced frames as uint8 [T, H, W, 3].

    Raises on unreadable or empty files instead of substituting blank frames.
    Decodes with imageio when it is installed, else OpenCV (a vLLM dependency, so
    the official vLLM container can run the clients without extra packages).
    """
    if not pathlib.Path(path).is_file():
        raise FileNotFoundError(path)
    try:
        import imageio
    except ImportError:
        imageio = None
    if imageio is not None:
        reader = imageio.get_reader(str(path))
        try:
            frames = [np.asarray(f) for f in reader]
        finally:
            reader.close()
    else:
        import cv2

        cap = cv2.VideoCapture(str(path))
        frames = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(bgr[..., ::-1])  # BGR -> RGB
        finally:
            cap.release()
    if not frames:
        raise ValueError(f"no frames in {path}")
    idx = sample_frame_indices(len(frames), num_frames)
    out = np.stack([frames[i] for i in idx])
    if out.ndim == 3:  # grayscale
        out = np.repeat(out[..., None], 3, axis=-1)
    return out[..., :3].astype(np.uint8)


def frame_to_data_url(frame: np.ndarray, size: Optional[int] = None) -> str:
    """PNG data URL for one frame, optionally resized (nearest, keeps pixel art crisp)."""
    from PIL import Image

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    if size and img.size != (size, size):
        img = img.resize((size, size), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def clip_message(frames: Sequence[np.ndarray], text: str, frame_size: Optional[int] = None) -> dict:
    """One user message: the frames in order, then the instruction."""
    content: list[dict] = [{"type": "image_url", "image_url": {"url": frame_to_data_url(f, frame_size)}}
                           for f in frames]
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


# ---------------------------------------------------------------- client
def _key(model: str, messages: Messages, params: dict) -> str:
    blob = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class VLMClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 api_key_env: str = "VLM_API_KEY", cache_dir: str | os.PathLike | None = None,
                 temperature: float = 0.0, max_tokens: int = 1024, timeout_s: float = 600.0,
                 retries: int = 3, retry_wait_s: float = 5.0,
                 log: Callable[[dict], None] | None = None):
        self.base_url = base_url
        self.model = model
        self.api_key_env = api_key_env
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.params = {"temperature": float(temperature), "max_tokens": int(max_tokens)}
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)
        self.retry_wait_s = float(retry_wait_s)
        self.log = log
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._client = None

    def _openai(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url,
                                  api_key=os.environ.get(self.api_key_env, "EMPTY"),
                                  timeout=self.timeout_s, max_retries=0)
        return self._client

    def check_server(self) -> None:
        """Raise VLMError unless the server is up and serves `self.model`."""
        try:
            served = [m.id for m in self._openai().models.list().data]
        except Exception as e:
            raise VLMError(f"VLM server not reachable at {self.base_url}: {e}") from e
        if self.model not in served:
            raise VLMError(f"server at {self.base_url} serves {served}, not {self.model!r}")

    def chat(self, messages: Messages, tag: str = "") -> str:
        key = _key(self.model, messages, self.params)
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            self.usage["cached"] += 1
            return json.loads(path.read_text())["response"]
        t0 = time.time()
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self._openai().chat.completions.create(model=self.model, messages=messages,
                                                              **self.params)
                break
            except Exception as e:  # network / server errors
                last = e
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_wait_s * (attempt + 1))
        else:
            raise VLMError(f"VLM call {tag!r} failed after {self.retries} attempts: {last}") from last
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        pt, ct = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += pt
        self.usage["completion_tokens"] += ct
        seconds = round(time.time() - t0, 1)
        if path:
            # Store the response and the text parts only; the frames are in the key.
            text_parts = [c.get("text", "<image>") if isinstance(c, dict) else c
                          for m in messages for c in (m["content"] if isinstance(m["content"], list)
                                                      else [m["content"]])]
            path.write_text(json.dumps({"tag": tag, "model": self.model, "prompt": text_parts,
                                        "response": text, "prompt_tokens": pt,
                                        "completion_tokens": ct, "seconds": seconds}, indent=1))
        if self.log:
            self.log({"event": "vlm_call", "tag": tag, "prompt_tokens": pt,
                      "completion_tokens": ct, "seconds": seconds})
        return text

    def describe_clip(self, frames: Sequence[np.ndarray], instruction: str, *, system: str | None = None,
                      frame_size: Optional[int] = None, tag: str = "") -> str:
        messages: Messages = [{"role": "system", "content": system}] if system else []
        messages.append(clip_message(frames, instruction, frame_size))
        return self.chat(messages, tag=tag)


def add_client_args(parser) -> None:
    """Shared CLI flags for scripts that talk to the VLM server."""
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", DEFAULT_BASE_URL),
                        help="OpenAI-compatible endpoint of the vLLM server [$VLM_BASE_URL]")
    parser.add_argument("--vlm_model", default=os.environ.get("VLM_MODEL", DEFAULT_MODEL),
                        help="model name served by vLLM [$VLM_MODEL]")
    parser.add_argument("--num_frames", type=int, default=16,
                        help="frames sampled evenly across each clip")
    parser.add_argument("--frame_size", type=int, default=256,
                        help="frames are resized (nearest) to this square size before sending")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--cache_dir", default=None,
                        help="response cache directory (reruns with the same inputs make no calls)")


def client_from_args(args) -> VLMClient:
    return VLMClient(base_url=args.base_url, model=args.vlm_model, cache_dir=args.cache_dir,
                     max_tokens=args.max_tokens)
