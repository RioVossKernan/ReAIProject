"""Video helpers shared by the clip recorders. Imports neither DreamerV3 nor JAX."""

import av
import numpy as np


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
