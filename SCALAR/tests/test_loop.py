import json

import pytest

from scalar.config import load_config
from scalar.llm.client import FakeLLM
from scalar.loop import EXIT_CACHE_MISS, EXIT_DONE, EXIT_STOPPED, Run
from scalar.skills.oracle import oracle_library
from tests.helpers import oracle_responder

TINY = [
    "ppo.num_envs=64", "ppo.num_steps=64", "ppo.num_minibatches=4",
    "training.frames_per_skill=800000", "training.goal_extra_frames=0",
    "training.grad_threshold=0.5", "training.goal_threshold=0.5",
    "training.min_attempts=200", "training.success_window=1000",
    "training.log_every_updates=50", "training.ckpt_every_updates=10",
    "analysis.collect_envs=32", "analysis.collect_steps=300",
]


def _events(run):
    return [json.loads(l) for l in (run.dir / "logs" / "events.jsonl").read_text().splitlines()]


def test_staged_mode_exits_on_cache_miss(tmp_path):
    cfg = load_config(None, [f"run.dir={tmp_path}", "run.stop_on_llm_cache_miss=true"])
    run = Run(cfg)
    assert run.run() == EXIT_CACHE_MISS
    assert run.state["stage"] == "extract"
    assert json.loads((tmp_path / "state.json").read_text())["stage"] == "extract"


def test_plan_gap_triggers_proposal(tmp_path):
    """Library without a coal provider: the loop proposes collect_coal, generates its code, and plans."""
    lib = oracle_library()
    lib.remove("collect_coal")
    lib.save(tmp_path / "lib_src", bump=False)
    cfg = load_config(None, [f"run.dir={tmp_path / 'run'}", f"run.library={tmp_path / 'lib_src' / 'latest.json'}"])
    llm = FakeLLM(oracle_responder())
    run = Run(cfg, llm=llm)
    # extract(load) -> rewards (none pending) -> plan (gap) -> rewards (new skill) -> plan -> train
    for _ in range(5):
        run.step()
    assert "collect_coal" in run.lib and run.lib["collect_coal"].origin == "proposal"
    assert run.state["stage"] == "train"
    ev = [e["event"] for e in _events(run)]
    assert "plan_error" in ev and "proposal" in ev
    assert any(t.startswith("propose:coal") for t, _ in llm.calls)


@pytest.mark.slow
def test_walking_skeleton_rulebook_to_trained_agent_with_resume(tmp_path):
    """M3 with a scripted (oracle) LLM: rulebook -> skills -> code -> plan -> train ->
    trajectory analysis -> goal graduated. Interrupted mid-way and resumed from disk."""
    overrides = TINY + [f"run.dir={tmp_path}", "run.goal_key=wood_pickaxe"]
    cfg = load_config(None, overrides)
    run = Run(cfg, llm=FakeLLM(oracle_responder()))
    # extract, prereqs, rewards, plan, train(collect_wood -> first success), analyze
    assert run.run(max_iterations=6) == EXIT_STOPPED

    # resume in a fresh process-like object from disk only
    run2 = Run(load_config(None, overrides), llm=FakeLLM(oracle_responder()))
    assert run2.state["iterations"] == 6
    code = run2.run()
    assert code == EXIT_DONE, run2.state
    st = run2.state["skills"]
    for name in ("collect_wood", "place_table", "make_wood_pickaxe"):
        assert st[name]["status"] == "graduated", (name, st[name])
    ev = [e["event"] for e in _events(run2)]
    assert ev.count("spec_confirmed") >= 2  # trajectory analysis ran and confirmed the oracle specs
    assert "done" in ev
    assert (tmp_path / "ckpt" / "params.msgpack").exists()

    # evaluation from disk: full chain from fresh worlds, no frontier restores
    from scalar.eval import evaluate, load_run
    cfg_r, lib_r, params_r = load_run(tmp_path)
    res = evaluate(cfg_r, lib_r, params_r, episodes=64, max_steps=3000)
    assert res["goal_success"] > 0.2, res
    assert res["achievements"]["make_wood_pickaxe"] > 20.0
    done = list(res["completed"].values())
    assert done[0] > 0.5 and done == sorted(done, reverse=True)


@pytest.mark.slow
def test_staged_mode_handoff(tmp_path):
    """RL job (no LLM) trains until trajectory analysis needs the LLM, saves the
    summaries and exits 3; the LLM job reuses them (no GPU work) and exits 5 before training."""
    from scalar.loop import EXIT_STAGE_REACHED
    overrides = TINY + [f"run.dir={tmp_path}", "run.goal_key=wood_pickaxe", "run.library=oracle"]
    # oracle skills are pre-verified; un-verify collect_wood so analysis runs
    rl = Run(load_config(None, overrides + ["run.stop_on_llm_cache_miss=true"]))
    rl.step(); rl.step()  # extract(load) -> rewards
    rl.lib["collect_wood"].verified = False
    rl.save_library("test: unverify")
    assert rl.run() == EXIT_CACHE_MISS
    assert rl.state["stage"] == "analyze_success"
    summaries = list((tmp_path / "analysis").glob("success_collect_wood_*.txt"))
    assert summaries and "Execution 1 (success" in summaries[0].read_text()

    llm = FakeLLM(oracle_responder())
    job = Run(load_config(None, overrides), llm=llm)
    job._collect = lambda name: (_ for _ in ()).throw(AssertionError("LLM job must not collect"))
    assert job.run(stop_before="train") == EXIT_STAGE_REACHED
    assert any(t.startswith("traj_success:collect_wood") for t, _ in llm.calls)
    assert job.lib["collect_wood"].verified
