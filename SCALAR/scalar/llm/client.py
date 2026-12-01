"""LLM client: OpenAI-compatible chat API (vLLM on OSCAR), with a disk cache.

- temperature 0 and caching by (model, messages, params) make runs replayable;
  a cached run makes no network calls
- `stop_on_cache_miss` supports staged mode: the loop exits instead of calling
  the LLM, so a separate job with the vLLM server can resume it
- `FakeLLM` returns scripted responses for tests
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import time
from typing import Callable

Messages = list[dict]


class LLMCacheMiss(Exception):
    pass


class LLMError(Exception):
    pass


# Parameters the OpenAI chat API accepts directly; anything else in llm.sampling
# (e.g. top_k, min_p for vLLM) goes in extra_body.
_STANDARD_PARAMS = {"top_p", "presence_penalty", "frequency_penalty", "seed", "stop"}


def estimate_tokens(messages: Messages) -> int:
    """Conservative token estimate (~3 chars/token plus per-message overhead)."""
    return sum(len(m.get("content") or "") for m in messages) // 3 + 8 * len(messages)


def _key(model: str, messages: Messages, params: dict) -> str:
    blob = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class LLMClient:
    def __init__(self, cfg_llm, cache_dir: str | pathlib.Path | None, stop_on_cache_miss: bool = False,
                 log: Callable[[dict], None] | None = None):
        self.cfg = cfg_llm
        self.model = cfg_llm.model
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stop_on_cache_miss = stop_on_cache_miss
        self.log = log
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "truncated": 0}
        self.last_finish_reason = None
        self._client = None

    def request_params(self, messages: Messages) -> dict:
        """Sampling parameters for one request. max_tokens is capped so prompt + answer
        fit in llm.max_model_len (vLLM rejects requests that don't)."""
        max_tokens = int(self.cfg.max_tokens)
        max_len = self.cfg.get("max_model_len")
        if max_len:
            room = int(max_len) - estimate_tokens(messages) - 256
            max_tokens = max(512, min(max_tokens, room))
        params = {"temperature": float(self.cfg.temperature), "max_tokens": max_tokens}
        extra = {}
        for k, v in dict(self.cfg.get("sampling") or {}).items():
            (params if k in _STANDARD_PARAMS else extra).__setitem__(k, v)
        if self.cfg.get("seed") is not None:
            params["seed"] = int(self.cfg.seed)
        if extra:
            params["extra_body"] = extra
        return params

    def _openai(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.cfg.base_url,
                                  api_key=os.environ.get(self.cfg.api_key_env, "EMPTY"),
                                  timeout=float(self.cfg.timeout_s))
        return self._client

    def chat(self, messages: Messages, tag: str = "") -> str:
        params = self.request_params(messages)
        key = _key(self.model, messages, params)
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and self.cfg.get("cache", True) and path.exists():
            self.usage["cached"] += 1
            rec = json.loads(path.read_text())
            self.last_finish_reason = rec.get("finish_reason")
            return rec["response"]
        if self.stop_on_cache_miss:
            raise LLMCacheMiss(tag)
        t0 = time.time()
        last = None
        for attempt in range(3):
            try:
                resp = self._openai().chat.completions.create(model=self.model, messages=messages, **params)
                break
            except Exception as e:  # network / server errors
                last = e
                time.sleep(5 * (attempt + 1))
        else:
            raise LLMError(f"LLM call failed after retries: {last}")
        text = resp.choices[0].message.content or ""
        self.last_finish_reason = getattr(resp.choices[0], "finish_reason", None)
        if self.last_finish_reason == "length":
            self.usage["truncated"] += 1
        u = getattr(resp, "usage", None)
        pt, ct = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += pt
        self.usage["completion_tokens"] += ct
        rec = {"tag": tag, "model": self.model, "messages": messages, "params": params, "response": text,
               "finish_reason": self.last_finish_reason,
               "prompt_tokens": pt, "completion_tokens": ct, "seconds": round(time.time() - t0, 1)}
        if path:
            path.write_text(json.dumps(rec, indent=1))
        if self.log:
            self.log({"event": "llm_call", "tag": tag, "prompt_tokens": pt, "completion_tokens": ct,
                      "finish_reason": self.last_finish_reason, "seconds": rec["seconds"]})
        return text


class FakeLLM:
    """Scripted LLM for tests. `responder(tag, messages) -> str`."""

    def __init__(self, responder: Callable[[str, Messages], str]):
        self.responder = responder
        self.calls: list[tuple[str, Messages]] = []
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "truncated": 0}
        self.last_finish_reason = None

    def chat(self, messages: Messages, tag: str = "") -> str:
        self.calls.append((tag, messages))
        self.usage["calls"] += 1
        return self.responder(tag, messages)


# ---------------------------------------------------------------- parsing
_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)  # also an unclosed (truncated) block


def extract_json(text: str):
    """Parse the JSON object in an LLM response (handles fences, reasoning tags, prose)."""
    text = _THINK.sub("", text).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidates = [m.group(1)] if m else []
    candidates.append(text)
    for cand in candidates:
        cand = cand.strip()
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            if start < 0:
                continue
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        blob = cand[start:i + 1]
                        try:
                            return json.loads(blob)
                        except json.JSONDecodeError:
                            try:
                                return json.loads(re.sub(r",\s*([}\]])", r"\1", blob))
                            except json.JSONDecodeError:
                                break
    raise ValueError("no valid JSON object found in the response")


def ask_json(llm, system: str, user: str, *, tag: str, validate: Callable[[object], list[str]] | None = None,
             max_retries: int = 3):
    """Ask for JSON; on parse/validation errors, feed the errors back and retry.
    Returns (parsed, errors). errors is empty on success."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    errors: list[str] = []
    for attempt in range(max_retries + 1):
        text = llm.chat(messages, tag=f"{tag}#{attempt}")
        try:
            obj = extract_json(text)
            errors = validate(obj) if validate else []
        except ValueError as e:
            obj, errors = None, [str(e)]
        if not errors:
            return obj, []
        feedback = "Your answer has these problems:\n- " + "\n- ".join(errors)
        if getattr(llm, "last_finish_reason", None) == "length":
            feedback = ("Your answer was cut off because it reached the length limit before the JSON was "
                        "complete. Think more briefly and keep the answer short.\n") + feedback
        messages = messages + [
            # drop the reasoning from the history: it is long and not needed to fix the answer
            {"role": "assistant", "content": _THINK.sub("", text).strip() or "(no answer)"},
            {"role": "user", "content": feedback + "\nReturn the complete corrected JSON only."},
        ]
    return obj, errors
