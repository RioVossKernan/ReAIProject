import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scalar.config import load_config
from scalar.planner.planner import Plan, PlanStep
from scalar.rl import networks
from scalar.rl.executor import Executor, NUM_ACTIONS
from scalar.rl.ppo import make_optimizer, reset_head_opt_state
from scalar.rl.trainer import SuccessWindow, build_stage, train_stage
from scalar.skills.oracle import oracle_library


def _always(prev, curr, start, n):
    return jnp.array(True)


def _never(prev, curr, start, n):
    return jnp.array(False)


def _zero(prev, curr, start, n):
    return jnp.float32(0.0)


def _one(prev, curr, start, n):
    return jnp.float32(1.0)


def test_executor_chain_advance_timeout_and_frontier():
    # skill 0 finishes immediately; skill 1 (target) never finishes -> times out
    ex = Executor(step_slot=[0, 1], step_n=[1, 1], reward_fns=[_one, _zero], done_fns=[_always, _never],
                  skill_timeout=3, frontier_enabled=True, restore_prob=1.0, reset_ratio=1)
    carry, obs = ex.init(jax.random.PRNGKey(0), 4)
    assert obs.shape == (4, ex.obs_dim)
    step = jax.jit(ex.step)
    acts = jnp.zeros((4,), jnp.int32)
    carry, obs, info = step(carry, acts, jax.random.PRNGKey(1))
    assert np.all(np.asarray(info.advanced)) and np.all(np.asarray(info.reward) == 1.0)
    assert np.all(np.asarray(carry.pos) == 1) and np.all(np.asarray(carry.fr_valid))
    frontier_pos = np.asarray(carry.state.player_position)
    for i in range(3):
        carry, obs, info = step(carry, acts, jax.random.PRNGKey(2 + i))
    # third step on the target hits the timeout -> attempt ends, restored from frontier
    assert np.all(np.asarray(info.timeout)) and np.all(np.asarray(info.attempt_end))
    assert not np.any(np.asarray(info.success))
    assert np.all(np.asarray(carry.pos) == 1) and np.all(np.asarray(carry.from_frontier))
    assert np.array_equal(np.asarray(carry.state.player_position), frontier_pos)
    assert np.all(np.asarray(carry.skill_t) == 0)


def test_executor_success_resets_fresh_without_frontier():
    ex = Executor(step_slot=[0], step_n=[1], reward_fns=[_one], done_fns=[_always],
                  frontier_enabled=True, restore_prob=1.0, reset_ratio=1)
    carry, _ = ex.init(jax.random.PRNGKey(0), 3)
    carry, _, info = jax.jit(ex.step)(carry, jnp.zeros((3,), jnp.int32), jax.random.PRNGKey(1))
    assert np.all(np.asarray(info.success)) and np.all(np.asarray(info.ep_end))
    assert not np.any(np.asarray(carry.from_frontier))  # target is the first step: no frontier
    assert np.all(np.asarray(carry.state.timestep) == 0)


def test_network_slots_and_head_reset():
    params = networks.init_params(jax.random.PRNGKey(0), 10, NUM_ACTIONS, max_skills=5, trunk_width=16, head_width=8)
    obs = jax.random.normal(jax.random.PRNGKey(1), (6, 10))
    slot_ids = jnp.array([3, 1])
    slot = jnp.array([0, 1, 0, 1, 0, 1])
    logits, value = networks.apply(params, obs, slot, slot_ids)
    # matches evaluating each head alone
    l3, v3 = networks.apply(params, obs, jnp.zeros(6, jnp.int32), jnp.array([3]))
    assert np.allclose(logits[slot == 0], l3[slot == 0], atol=1e-5)
    p2 = networks.reset_head(params, 1, jax.random.PRNGKey(9), 16, 8, 3, NUM_ACTIONS)
    l2, _ = networks.apply(p2, obs, slot, slot_ids)
    assert np.allclose(l2[slot == 0], logits[slot == 0])  # head 3 untouched
    assert not np.allclose(l2[slot == 1], logits[slot == 1])  # head 1 changed
    # optimizer moment reset only touches that head
    cfg = load_config()
    tx = make_optimizer(cfg.ppo)
    st = tx.init(params)
    st = jax.tree_util.tree_map(lambda x: x + 1 if hasattr(x, "dtype") and x.dtype == jnp.float32 and x.ndim > 0 else x, st)
    st2 = reset_head_opt_state(st, 1)
    mu = st2[1].inner_state[0].mu["heads"]["actor"][0]["w"]
    assert float(jnp.abs(mu[1]).sum()) == 0 and float(jnp.abs(mu[3]).sum()) > 0
    assert float(jnp.abs(st2[1].inner_state[0].mu["trunk"]["w"]).sum()) > 0


def test_success_window():
    w = SuccessWindow(100)
    for _ in range(10):
        w.add(0, 50)
    w.add(50, 50)
    w.add(50, 50)
    assert w.att <= 150 and w.rate > 0.6


@pytest.mark.slow
def test_m1_collect_wood_learns_on_cpu():
    """Milestone M1: oracle collect_wood is learned within a small CPU budget."""
    cfg = load_config(None, ["ppo.num_envs=64", "ppo.num_steps=64", "ppo.num_minibatches=4"])
    lib = oracle_library()
    prefix = Plan([PlanStep("collect_wood", 1)], goal_key="wood")
    stage = build_stage(cfg, lib, prefix, budget_frames=300_000)
    params = networks.init_params(jax.random.PRNGKey(0), stage.executor.obs_dim, NUM_ACTIONS, cfg.skills.max_skills,
                                  cfg.ppo.trunk_width, cfg.ppo.head_width, cfg.ppo.head_layers)
    rs = stage.init_runner(jax.random.PRNGKey(1), params)
    rs, res = train_stage(stage, rs, budget_frames=300_000, threshold=0.8, min_attempts=200, window=1000,
                          stop_on_first_success=False)
    assert res.status == "graduated", res.success_rate
