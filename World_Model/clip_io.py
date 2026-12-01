"""Helpers shared by the clip recorders. Imports neither DreamerV3 nor JAX."""

import datetime
import json
import os
import pathlib
import socket
import subprocess
import uuid

import av
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _git(*args):
  try:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True,
                          text=True, timeout=10, check=True).stdout.strip()
  except (OSError, subprocess.SubprocessError):
    return None


def write_batch_info(out, recorder, args, passthrough=(), **fields):
  """Write out/batch.json, which names this run for the clip store, and return it.

  A folder keeps the batch_id from its first run, so use one folder per run.
  """
  path = pathlib.Path(out) / "batch.json"
  if path.exists():
    return json.loads(path.read_text())
  commit = _git("rev-parse", "HEAD")
  status = _git("status", "--porcelain", "--untracked-files=no")
  info = {
      "batch_id": str(uuid.uuid4()),
      "recorder": recorder,
      "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "args": {**vars(args), "passthrough": list(passthrough)},
      "git_commit": commit,
      "git_dirty": None if status is None else bool(status),
      "host": socket.gethostname(),
      "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
      **fields,
  }
  path.write_text(json.dumps(info, indent=1))
  return info


def upscale(frame, scale):
  """Nearest-neighbour upscale of an HxWx3 frame by an integer factor."""
  return np.repeat(np.repeat(frame, scale, 0), scale, 1)


def write_mp4(path, frames, fps):
  """Encode a list of HxWx3 uint8 RGB frames as H.264 (yuv420p)."""
  container = av.open(str(path), mode="w")
  stream = container.add_stream("libx264", rate=fps)
  stream.width = frames[0].shape[1]
  stream.height = frames[0].shape[0]
  stream.pix_fmt = "yuv420p"
  for frame in frames:
    for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
      container.mux(packet)
  for packet in stream.encode():
    container.mux(packet)
  container.close()
