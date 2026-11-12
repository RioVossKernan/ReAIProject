"""Shared-trunk, per-skill-head actor-critic (SCALAR-FC, §4.3 / App. D).

    obs ──► Dense(trunk_width) ──tanh──► h ──► head[skill] ──► (logits, value)

Head parameters are stored *stacked* by stable skill id: every leaf has a leading
axis of size max_skills. During a training stage only the skills in the current
plan are active. Their heads are gathered into "slots" (static count per stage)
and evaluated together; each sample then selects its own slot. Gradients flow
back into the gathered ids only, so inactive heads are untouched.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _orth(key, shape, scale):
    return jax.nn.initializers.orthogonal(scale)(key, shape, jnp.float32)


def _init_mlp(key, sizes, out_scale):
    layers = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        scale = out_scale if i == len(sizes) - 2 else np.sqrt(2)
        layers.append({"w": _orth(keys[i], (a, b), scale), "b": jnp.zeros((b,), jnp.float32)})
    return layers


def init_head(key, trunk_width: int, head_width: int, head_layers: int, num_actions: int):
    ka, kc = jax.random.split(key)
    hidden = [head_width] * (head_layers - 1)
    return {
        "actor": _init_mlp(ka, [trunk_width] + hidden + [num_actions], 0.01),
        "critic": _init_mlp(kc, [trunk_width] + hidden + [1], 1.0),
    }


def init_params(key, obs_dim: int, num_actions: int, max_skills: int,
                trunk_width: int = 512, head_width: int = 256, head_layers: int = 3):
    kt, kh = jax.random.split(key)
    trunk = _init_mlp(kt, [obs_dim, trunk_width], np.sqrt(2))[0]
    head_keys = jax.random.split(kh, max_skills)
    heads = jax.vmap(lambda k: init_head(k, trunk_width, head_width, head_layers, num_actions))(head_keys)
    return {"trunk": trunk, "heads": heads}


def reset_head(params, skill_id: int, key, trunk_width: int, head_width: int, head_layers: int, num_actions: int):
    fresh = init_head(key, trunk_width, head_width, head_layers, num_actions)
    heads = jax.tree_util.tree_map(lambda stacked, new: stacked.at[skill_id].set(new), params["heads"], fresh)
    return {**params, "heads": heads}


def _mlp_slots(layers, h):
    """h: (B, D) -> (B, S, out), applying S stacked MLPs (leading axis S on weights)."""
    x = jnp.einsum("bd,sdo->bso", h, layers[0]["w"]) + layers[0]["b"][None]
    for layer in layers[1:]:
        x = jnp.tanh(x)
        x = jnp.einsum("bsd,sdo->bso", x, layer["w"]) + layer["b"][None]
    return x


def apply(params, obs, slot, slot_ids):
    """
    obs:      (B, obs_dim) float
    slot:     (B,) int — which active slot each sample uses
    slot_ids: (S,) int — skill id of each active slot (static length per stage)
    returns logits (B, A), value (B,)
    """
    h = jnp.tanh(obs @ params["trunk"]["w"] + params["trunk"]["b"])
    heads = jax.tree_util.tree_map(lambda x: x[slot_ids], params["heads"])
    logits_all = _mlp_slots(heads["actor"], h)  # (B, S, A)
    value_all = _mlp_slots(heads["critic"], h)[..., 0]  # (B, S)
    onehot = jax.nn.one_hot(slot, slot_ids.shape[0], dtype=h.dtype)
    logits = jnp.einsum("bsa,bs->ba", logits_all, onehot)
    value = jnp.einsum("bs,bs->b", value_all, onehot)
    return logits, value
