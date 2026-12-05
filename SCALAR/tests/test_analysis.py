import copy
import json
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scalar.analysis.revise import apply_revision
from scalar.analysis.trajectories import NA, NI, NT, Segment, collect_segments, summarize, summarize_many
from scalar.config import load_config
from scalar.llm import stages
from scalar.llm.client import FakeLLM
from scalar.planner.planner import plan
from scalar.rl import networks
from scalar.rl.executor import Executor, NUM_ACTIONS
from scalar.rl.ppo import PPOStage
from scalar.rl.trainer import build_stage, train_stage
from scalar.skills.oracle import oracle_library
from scalar.skills.spec import Gain, is_durable

D = NI + NT + NA + 3


def _vec(**kw):
    v = np.zeros(D, np.int8)
    from scalar.env.abstract_state import INVENTORY_FIELDS, INTRINSIC_FIELDS
    for k, x in kw.items():
        if k in INVENTORY_FIELDS:
            v[INVENTORY_FIELDS.index(k)] = x
        elif k in INTRINSIC_FIELDS:
            v[NI + INTRINSIC_FIELDS.index(k)] = x
    return v


def test_summarize_synthetic_segment():
    s0 = _vec(wood=3, health=9, food=9, drink=9, energy=9)
    s1 = _vec(wood=2, wood_pickaxe=1, health=9, food=9, drink=9, energy=9)
    seg = Segment(outcome="success", start=s0, end=s1, steps=[(0, s0, s0, 3), (1, s0, s1, 11)])
    txt = summarize(seg, 1)
    assert "Execution 1 (success, 2 steps)" in txt
    assert "start: inventory {wood=3}" in txt
    assert "t=1 [make_wood_pickaxe]: wood -1; wood_pickaxe +1" in txt
    assert "end: inventory {wood=2, wood_pickaxe=1}" in txt


def test_apply_revision():
    lib = oracle_library()
    old = lib["make_wood_pickaxe"]
    # unchanged spec -> verified, no change
    r = apply_revision(lib, old, copy.deepcopy(old))
    assert not r.changed and lib["make_wood_pickaxe"].verified
    # quantity change keeps the reward code
    new = copy.deepcopy(old)
    new.requirements["wood"] = "lambda n: 3"
    r = apply_revision(lib, old, new)
    assert r.changed and not r.gain_changed and r.skill.reward_code == old.reward_code
    assert r.diff == ["requirements.wood: lambda n: 1 -> lambda n: 3"] and r.skill.revision == 1
    # gain change drops the code so it gets regenerated
    new2 = copy.deepcopy(lib["make_wood_pickaxe"])
    new2.gain["wood_sword"] = Gain("inventory", "lambda n: 1")
    r = apply_revision(lib, lib["make_wood_pickaxe"], new2)
    assert r.gain_changed and r.skill.reward_code is None


def test_apply_revision_ignores_intrinsic_requirements():
    """OSCAR M6 run 2: failure analysis added food/drink/energy/health requirements to
    collect_diamond three times; the planner ignores them, so each 'fix' only restarted training."""
    lib = oracle_library()
    old = lib["collect_diamond"]
    new = copy.deepcopy(old)
    new.requirements.update({"food": "lambda n: 6", "drink": "lambda n: 6", "health": "lambda n: 9"})
    r = apply_revision(lib, old, new)
    assert not r.changed and "food" not in lib["collect_diamond"].requirements
    assert r.ignored == ["requirements.drink: - -> lambda n: 6", "requirements.food: - -> lambda n: 6",
                         "requirements.health: - -> lambda n: 9"]
    new.requirements["stone"] = "lambda n: 3"  # a real change still goes through, without the intrinsics
    r = apply_revision(lib, lib["collect_diamond"], new)
    assert r.changed and r.diff == ["requirements.stone: - -> lambda n: 3"]


def _always(prev, curr, start, n):
    return jnp.array(True)


def _never(prev, curr, start, n):
    return jnp.array(False)


def _zero(prev, curr, start, n):
    return jnp.float32(0.0)


def test_collect_segments_segmentation():
    ex = Executor(step_slot=[0, 1], step_n=[1, 1], reward_fns=[_zero, _zero], done_fns=[_always, _never],
                  skill_timeout=3, restore_prob=0.0, reset_ratio=1)
    cfg = load_config(None, ["ppo.num_envs=4", "ppo.num_steps=8", "ppo.num_minibatches=1"])
    st = PPOStage(executor=ex, slot_ids=jnp.array([0, 1]), cfg_ppo=cfg.ppo, budget_frames=1000)
    params = networks.init_params(jax.random.PRNGKey(0), ex.obs_dim, NUM_ACTIONS, 4, 32, 16, 3)
    segs = collect_segments(st, params, jax.random.PRNGKey(1), num_envs=4, num_steps=17)
    # each episode: 1 prerequisite step, then 3 target steps -> timeout; 17 steps = 4 full episodes + 1 step
    assert len(segs) == 4 * 4
    assert all(s.outcome == "timeout" and s.length == 3 for s in segs)


# ---------------------------------------------------------------- M4
_INV = re.compile(r"(\w+)=(\d+)")


def _parse_inv(line: str) -> dict:
    inside = line.split("{", 1)[1].split("}", 1)[0]
    return {k: int(v) for k, v in _INV.findall(inside)}


def rule_based_analyst(current_spec_getter):
    """A deterministic stand-in for the LLM in trajectory analysis: reads the
    summaries in the prompt and sets consumption/requirements from what actually
    decreased between skill start and end."""

    def respond(tag, msgs):
        prompt = msgs[1]["content"]
        name = tag.split(":", 1)[1].split("#", 1)[0]
        spec = current_spec_getter(name)
        traj = prompt.split("# Successful executions", 1)[1]
        # follow the prompt's rule: consumption = what decreased on the step that
        # produced the primary gain (not what other actions spent during the skill)
        gain_key = spec.primary_gain()
        used = {}
        for block in traj.split("Execution ")[1:]:
            if "(success" not in block:
                continue
            for line in block.splitlines():
                if re.search(rf"\b{gain_key} \+\d", line):
                    for k, d in re.findall(r"(\w+) -(\d+)", line):
                        used[k] = max(used.get(k, 0), int(d))
                    break
        req = {k: v for k, v in spec.requirements.items() if is_durable(k)}
        req.update({k: f"lambda n: {v}" for k, v in used.items()})
        cons = {k: f"lambda n: {v}" for k, v in used.items()}
        return json.dumps({"reasoning": "from trajectories", "changed": True, "requirements": req,
                           "consumption": cons,
                           "gain": {k: {"type": g.type, "expression": g.expression} for k, g in spec.gain.items()}})

    return respond


@pytest.mark.slow
def test_m4_fault_injection_corrected_by_trajectory_analysis():
    """Milestone M4: make_wood_pickaxe is corrupted to need/consume 5 wood (truth: 1).
    After training, trajectory analysis must bring it back to 1 wood."""
    cfg = load_config(None, ["ppo.num_envs=64", "ppo.num_steps=64", "ppo.num_minibatches=4"])
    lib = oracle_library()
    bad = copy.deepcopy(lib["make_wood_pickaxe"])
    bad.requirements["wood"] = "lambda n: 5"
    bad.consumption["wood"] = "lambda n: 5"
    lib.replace(bad)
    full = plan(lib, "wood_pickaxe")
    assert any(s.skill == "collect_wood" and s.n == 5 for s in full.steps)

    params, opt = None, None
    stage = None
    for target in full.unique_skills():
        prefix = full.prefix_until(target)
        stage = build_stage(cfg, lib, prefix, budget_frames=800_000)
        if params is None:
            params = networks.init_params(jax.random.PRNGKey(0), stage.executor.obs_dim, NUM_ACTIONS,
                                          cfg.skills.max_skills, cfg.ppo.trunk_width, cfg.ppo.head_width, cfg.ppo.head_layers)
        rs = stage.init_runner(jax.random.PRNGKey(1), params, opt)
        rs, res = train_stage(stage, rs, budget_frames=800_000, threshold=0.5, min_attempts=200, window=1000,
                              stop_on_first_success=False)
        assert res.status == "graduated", (target, res.success_rate)
        params, opt = rs.params, rs.opt_state

    segs = collect_segments(stage, params, jax.random.PRNGKey(7), num_envs=64, num_steps=400)
    wins = [s for s in segs if s.outcome == "success"]
    assert len(wins) >= 3
    text = summarize_many(wins, 10)
    llm = FakeLLM(rule_based_analyst(lambda n: lib[n]))
    new, errs = stages.analyze_success(llm, lib["make_wood_pickaxe"], lib, text)
    assert errs == []
    r = apply_revision(lib, lib["make_wood_pickaxe"], new)
    assert r.changed and lib["make_wood_pickaxe"].requirements["wood"] == "lambda n: 1", r.diff
    assert lib["make_wood_pickaxe"].requirements["crafting_table"] == "lambda n: 1"
    # the replanned chain no longer over-collects wood
    assert max(s.n for s in plan(lib, "wood_pickaxe").steps if s.skill == "collect_wood") <= 2
