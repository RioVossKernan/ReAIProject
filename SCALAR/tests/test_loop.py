import json

import pytest

from scalar.config import load_config
from scalar.llm.client import FakeLLM
from scalar.loop import EXIT_CACHE_MISS, EXIT_DONE, EXIT_STOPPED, Run
from scalar.planner.planner import plan
from scalar.skills.oracle import oracle_library
from tests.helpers import oracle_responder

TINY = [
    "ppo.num_envs=64", "ppo.num_steps=64", "ppo.num_minibatches=4",
    "training.frames_per_skill=800000", "training.goal_extra_frames=0",
    "training.grad_threshold=0.5", "training.goal_threshold=0.5",
    "training.min_attempts=200", "training.success_window=1000",
    "training.log_every_updates=50", "training.ckpt_every_updates=10",
    "analysis.collect_envs=32", "analysis.collect_steps=300",
    "survival.enabled=false",  # survival has its own tests below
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
    cfg_r, lib_r, params_r, surv_r = load_run(tmp_path)
    res = evaluate(cfg_r, lib_r, params_r, episodes=64, max_steps=3000, survival=surv_r)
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


# ---------------------------------------------------------------- survival
def _oracle_run(tmp_path, extra=(), lib=None, llm=None):
    if lib is not None:
        lib.save(tmp_path / "lib_src", bump=False)
        src = str(tmp_path / "lib_src" / "latest.json")
    else:
        src = "oracle"
    cfg = load_config(None, [f"run.dir={tmp_path / 'run'}", f"run.library={src}", *extra])
    return Run(cfg, llm=llm or FakeLLM(oracle_responder()))


def test_survival_skills_trained_first(tmp_path):
    run = _oracle_run(tmp_path)
    for _ in range(3):  # extract(load) -> rewards -> plan
        run.step()
    assert run.state["stage"] == "train"
    assert run.state["current"] == "collect_drink" and run.state["train_survival_key"] == "drink"
    assert run.survival_providers() == {"drink": "collect_drink", "food": "eat_cow", "energy": "sleep"}
    assert run.survival_ready() == {}


def test_missing_survival_skill_is_proposed(tmp_path):
    lib = oracle_library()
    lib.remove("sleep")
    llm = FakeLLM(oracle_responder())
    run = _oracle_run(tmp_path, lib=lib, llm=llm)
    for _ in range(5):  # extract -> rewards -> plan (propose energy skill) -> rewards -> plan
        run.step()
    assert "sleep" in run.lib and run.lib["sleep"].origin == "proposal"
    assert any(t.startswith("propose:energy") for t, _ in llm.calls)
    assert run.state["stage"] == "train" and run.state["current"] == "collect_drink"
    assert any(e.get("for") == "survival:energy" for e in _events(run))


def test_unlearnable_survival_skill_is_abandoned_not_stuck(tmp_path):
    run = _oracle_run(tmp_path, extra=["ppo.num_envs=16", "ppo.num_steps=16", "ppo.num_minibatches=2",
                                       "survival.frames_per_skill=256", "training.grad_threshold=1.01",
                                       "analysis.enabled=false"])
    for _ in range(4):  # extract -> rewards -> plan -> train(collect_drink, budget spent)
        run.step()
    assert run.skill_state("collect_drink")["status"] == "abandoned"
    assert run.state["stage"] == "plan" and run.state["train_survival_key"] is None
    run.step()  # plan -> next survival skill
    assert run.state["current"] == "eat_cow" and "drink" not in run.survival_providers()


@pytest.mark.slow
def test_survival_drink_learns_and_interrupts_prevent_thirst(tmp_path):
    """The drink skill learns in its survival stage (drink lowered at reset). Then, with
    it as an interrupt during an unrelated long-running skill, drink no longer hits 0."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scalar.planner.planner import Plan, PlanStep
    from scalar.rl import networks
    from scalar.rl.executor import NUM_ACTIONS
    from scalar.rl.trainer import build_stage, train_stage

    cfg = load_config(None, ["ppo.num_envs=64", "ppo.num_steps=64", "ppo.num_minibatches=4",
                             "training.skill_timeout=5000", "frontier.enabled=false"])
    lib = oracle_library()
    stage = build_stage(cfg, lib, Plan([PlanStep("collect_drink", 1)], goal_key="drink"), 1_500_000,
                        train_survival_key="drink")
    params = networks.init_params(jax.random.PRNGKey(0), stage.executor.obs_dim, NUM_ACTIONS, cfg.skills.max_skills,
                                  cfg.ppo.trunk_width, cfg.ppo.head_width, cfg.ppo.head_layers)
    rs = stage.init_runner(jax.random.PRNGKey(1), params)
    rs, res = train_stage(stage, rs, budget_frames=1_500_000, threshold=0.6, min_attempts=200, window=1000,
                          stop_on_first_success=False)
    assert res.status == "graduated", res.success_rate

    def thirst_fraction(survival):
        # collect_diamond never finishes for an untrained head: the agent just wanders for a long time
        import dataclasses
        st = build_stage(cfg, lib, Plan([PlanStep("collect_diamond", 1)], goal_key="diamond"), 1, survival=survival)
        ex = dataclasses.replace(st.executor, reset_low_key=2, reset_low_max=3)  # start thirsty

        @jax.jit
        def run(params, key):
            carry, obs = ex.init(key, 64)

            def body(c, k):
                carry, obs = c
                ka, ke = jax.random.split(k)
                logits, _ = networks.apply(params, obs, ex.slot_of(carry), st.slot_ids)
                a = jax.random.categorical(ka, logits)
                carry, obs, info = ex.step(carry, a, ke)
                return (carry, obs), (carry.z.drink == 0, info.interrupt)

            _, (dry, ints) = jax.lax.scan(body, (carry, obs), jax.random.split(key, 200))
            return dry.mean(), ints.sum()

        dry, ints = run(rs.params, jax.random.PRNGKey(5))
        return float(dry), int(ints)

    dry_off, _ = thirst_fraction(None)
    dry_on, n_int = thirst_fraction({"drink": "collect_drink"})
    assert n_int > 0
    print("fraction of steps with drink == 0: without interrupts", dry_off, "with", dry_on)
    assert dry_off > 0.2, dry_off            # without interrupts the agent runs dry
    assert dry_on < dry_off / 3, (dry_on, dry_off)


def test_proposal_retry_includes_previous_errors(tmp_path):
    """OSCAR run 1: identical retries were answered from the cache with the same bad
    proposal. A retry must carry the earlier rejection reasons (so it is a new request)."""
    lib = oracle_library()
    lib.remove("collect_coal")
    bad = json.dumps({"skill_name": "collect_coal", "description": "", "gain": {"coal": {"type": "inventory", "expression": "lambda n: n"}},
                      "requirements": {"M.ZOMBIE": "lambda n: 1"}, "consumption": {}, "ephemeral": False})
    calls = []

    def responder(tag, msgs):
        calls.append((tag, msgs))
        if tag.startswith("propose:"):
            return bad
        return oracle_responder()(tag, msgs)

    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "llm.max_retries=0"], lib=lib, llm=FakeLLM(responder))
    run.step(); run.step()          # extract(load) -> rewards -> plan
    run.step()                      # plan: gap -> proposal 1 fails
    run.step()                      # plan: gap -> proposal 2 (with errors)
    props = [m for t, m in calls if t.startswith("propose:coal")]
    assert len(props) == 2
    assert "failed because" not in props[0][1]["content"]
    assert "failed because" in props[1][1]["content"] and "'zombie'" in props[1][1]["content"]


def test_reward_targets_spell_out_constant_amounts():
    """OSCAR run 3: tool gains are `lambda n: 1`; the prompt must not suggest `>= n` for them."""
    from scalar.llm.stages import reward_targets
    lib = oracle_library()
    t = reward_targets(lib["make_wood_pickaxe"])
    assert "do NOT compare against n" in t and ">= 1" in t
    assert ">= n" in reward_targets(lib["collect_wood"])


def test_dropped_proposal_makes_next_proposal_a_new_request(tmp_path):
    """OSCAR run 3: the proposal was valid but its reward code always failed; the next
    proposals were identical cached requests, so the run got stuck within a second."""
    lib = oracle_library()
    lib.remove("make_wood_pickaxe")
    bad_code = ("def task_is_done(prev, curr, start, n):\n"
                "    return (curr.inventory.wood_pickaxe - start.inventory.wood_pickaxe) >= n\n"
                "def task_reward(prev, curr, start, n):\n"
                "    return (curr.inventory.wood_pickaxe - prev.inventory.wood_pickaxe).astype(jnp.float32)\n")
    calls, base = [], oracle_responder()

    def responder(tag, msgs):
        calls.append((tag, msgs))
        if tag.startswith("reward_code:make_wood_pickaxe"):
            return json.dumps({"code": bad_code})
        return base(tag, msgs)

    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "run.goal_key=wood_pickaxe"], lib=lib,
                      llm=FakeLLM(responder))
    for _ in range(5):  # extract -> rewards -> plan (propose) -> rewards (fails, dropped) -> plan (propose again)
        run.step()
    props = [m for t, m in calls if t.startswith("propose:wood_pickaxe")]
    assert len(props) >= 2
    assert "was dropped" in props[-1][1]["content"] and "lambda n: 1" in props[-1][1]["content"]
    rc = [m for t, m in calls if t.startswith("reward_code:make_wood_pickaxe")]
    assert "do NOT compare against n" in rc[0][1]["content"]


# OSCAR run 4: collect_wood's code required the COLLECT_WOOD achievement to be newly
# unlocked, so the second collect_wood in the plan never finished; the target was never
# reached and failure analysis of the target had nothing to look at.
RUN4_COLLECT_WOOD = """
def task_is_done(prev, curr, start, n):
    wood_ok = (curr.inventory.wood - start.inventory.wood) >= n
    ach = curr.achievements[A.COLLECT_WOOD] & (~start.achievements[A.COLLECT_WOOD])
    return jnp.logical_and(wood_ok, ach)

def task_reward(prev, curr, start, n):
    return (curr.inventory.wood - prev.inventory.wood).astype(jnp.float32)
"""


def test_validation_rejects_skill_that_cannot_repeat():
    from scalar.skills.validate import validate_skill
    s = oracle_library()["collect_wood"]
    s.gain = {**s.gain, "collect_wood": type(s.gain["wood"])("achievement", "lambda n: 1")}
    s.reward_code = RUN4_COLLECT_WOOD
    _, errs = validate_skill(s)
    assert any("executed a second time" in e for e in errs), errs
    for sk in oracle_library():  # the oracle's code is unaffected
        assert validate_skill(sk)[1] == [], sk.name


PLACE_NEAR_TABLE = '''
def task_is_done(prev, curr, start, n):
    return curr.near_block[B.CRAFTING_TABLE] & ~start.near_block[B.CRAFTING_TABLE] & (curr.inventory.wood < prev.inventory.wood)

def task_reward(prev, curr, start, n):
    return task_is_done(prev, curr, start, n).astype(jnp.float32)
'''
PLACE_NEAR_TABLE_NET_WOOD = PLACE_NEAR_TABLE.replace("(curr.inventory.wood < prev.inventory.wood)",
                                                     "(curr.inventory.wood <= start.inventory.wood - 2)")
PLACE_NEEDS_ACHIEVEMENT = '''
def task_is_done(prev, curr, start, n):
    return curr.near_block[B.CRAFTING_TABLE] & curr.achievements[A.PLACE_TABLE] & ~start.achievements[A.PLACE_TABLE]

def task_reward(prev, curr, start, n):
    return task_is_done(prev, curr, start, n).astype(jnp.float32)
'''
PLACE_PLANT_FACING = '''
def task_is_done(prev, curr, start, n):
    return (curr.facing_block == B.PLANT) & (prev.facing_block != B.PLANT) & curr.achievements[A.PLACE_PLANT]

def task_reward(prev, curr, start, n):
    return task_is_done(prev, curr, start, n).astype(jnp.float32)
'''


def test_validation_synthesizes_placed_gains():
    """OSCAR run 5 dropped place_table/place_furnace/place_stone/place_plant: 'placed' gains were
    not put into the synthetic states, so correct code looked like it never finished."""
    from scalar.skills.spec import Gain
    from scalar.skills.validate import validate_skill
    lib = oracle_library()
    s = lib["place_table"]
    s.gain = {"crafting_table": Gain("placed", "lambda n: 1"), "place_table": Gain("achievement", "lambda n: 1")}
    s.reward_code = PLACE_NEAR_TABLE
    assert validate_skill(s)[1] == []
    s.reward_code = PLACE_NEAR_TABLE_NET_WOOD  # net wood since start: misses "collected more wood first"
    assert [e for e in validate_skill(s)[1] if "collected one more wood" in e]
    s.reward_code = PLACE_NEEDS_ACHIEVEMENT
    assert any("executed a second time" in e for e in validate_skill(s)[1])
    p = lib["place_table"]
    p.name, p.requirements, p.consumption = "place_plant", {"sapling": "lambda n: 1"}, {"sapling": "lambda n: 1"}
    p.gain = {"plant": Gain("placed", "lambda n: 1"), "place_plant": Gain("achievement", "lambda n: 1")}
    p.reward_code = PLACE_PLANT_FACING
    errs = validate_skill(p)[1]
    assert not any("declared gain was obtained" in e for e in errs), errs


def test_reward_targets_say_not_to_use_achievements_for_repeatable_skills():
    from scalar.llm.stages import reward_targets
    s = oracle_library()["collect_wood"]
    s.gain = {**s.gain, "collect_wood": type(s.gain["wood"])("achievement", "lambda n: 1")}
    assert "do NOT use it in task_is_done" in reward_targets(s)
    z = oracle_library()["collect_wood"]
    z.gain = {"defeat_zombie": type(s.gain["wood"])("achievement", "lambda n: 1")}
    assert "Ignore n" in reward_targets(z)


def test_stall_before_target_regenerates_failing_prefix_code(tmp_path):
    from types import SimpleNamespace
    lib = oracle_library()
    lib["collect_wood"].reward_code = RUN4_COLLECT_WOOD
    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "run.goal_key=wood_pickaxe"], lib=lib)
    run.step(); run.step()  # extract(load) -> rewards -> plan
    p = plan(run.lib, "wood_pickaxe")
    res = SimpleNamespace(total_attempts=0, max_pos=2, frames=1000)
    run._handle_stall("make_wood_pickaxe", p, res)
    assert run.state["stage"] == "rewards" and run.state["pending"] == ["collect_wood"]
    ev = [e for e in _events(run) if e["event"] in ("target_never_reached", "revalidation_failed")]
    assert ev[0]["stalled_skill"] == "collect_wood" and ev[1]["skill"] == "collect_wood"


def test_archive_run_copies_small_files_and_writes_provenance(tmp_path, monkeypatch):
    import gzip
    from scalar.tools import archive_run
    run = tmp_path / "oracle-diamond_x"
    (run / "logs").mkdir(parents=True)
    (run / "library").mkdir()
    (run / "ckpt").mkdir()
    (run / "llm_cache").mkdir()
    (run / "state.json").write_text('{"stage": "done"}')
    (run / "config.json").write_text("{}")
    (run / "library" / "latest.json").write_text("{}")
    (run / "ckpt" / "params.msgpack").write_bytes(b"x" * 10)
    (run / "llm_cache" / "a.json").write_text("{}")
    (run / "logs" / "events.jsonl").write_text(
        json.dumps({"event": "train_end", "skill": "collect_wood", "status": "graduated", "success_rate": 0.9, "frames": 100}) + "\n"
        + json.dumps({"event": "done", "goal_skill": "collect_wood"}) + "\n")
    (run / "logs" / "metrics.jsonl").write_text("x" * (archive_run.GZIP_OVER + 1))
    (run / "eval_seed123.json").write_text(json.dumps({"episodes": 256, "goal_success": 0.703125, "deaths": 0.3046875,
                                                        "completed": {"0:collect_wood(1)": 1.0}}))
    (run / "slurm-rl-10018257.out").write_text("== repo abc1234 | run dir x\n")
    monkeypatch.setattr(archive_run, "RESULTS", tmp_path / "results")
    out = archive_run.archive(run, "m5_oracle")
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["git_commits"] == ["abc1234"] and prov["slurm_jobs"] == ["rl:10018257"]
    assert "logs/metrics.jsonl.gz" in prov["files"] and gzip.open(out / "logs/metrics.jsonl.gz").read(1) == b"x"
    assert not (out / "ckpt").exists() and not (out / "llm_cache").exists()
    md = (out / "summary.md").read_text()
    assert "70.3%" in md and "64.4% – 75.6%" in md and "| collect_wood | graduated |" in md
    with pytest.raises(SystemExit):
        archive_run.archive(run, "m5_oracle")
    assert prov["rulebook"]["status"] == "not_recorded" and "Rulebook: not recorded" in md


def test_archive_run_copies_the_rulebook_only_when_its_hash_matches(tmp_path, monkeypatch):
    """Comparing rulebooks needs the exact text each run used. The archive copies the rulebook
    from the checkout only if it still has the hash the run recorded; --add-rulebook backfills."""
    import hashlib
    from scalar.tools import archive_run
    root = tmp_path / "scalar"
    (root / "rulebooks").mkdir(parents=True)
    rb = root / "rulebooks" / "vlm_a.md"
    rb.write_text("# Rulebook A\n- trees give wood\n")
    sha = hashlib.sha256(rb.read_text().encode()).hexdigest()
    monkeypatch.setattr(archive_run, "SCALAR_ROOT", root)
    monkeypatch.setattr(archive_run, "RESULTS", root / "results")
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"run": {"rulebook": "rulebooks/vlm_a.md"}}))
    (run / "state.json").write_text(json.dumps({"stage": "done", "rulebook_sha256": sha}))

    out = archive_run.archive(run, "a")
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["rulebook"] == {"path": "rulebooks/vlm_a.md", "sha256": sha, "file": "rulebook/vlm_a.md", "status": "copied"}
    assert (out / "rulebook" / "vlm_a.md").read_text() == rb.read_text() and "rulebook/vlm_a.md" in prov["files"]
    assert f"Rulebook: `rulebooks/vlm_a.md` (SHA-256 `{sha}`)" in (out / "summary.md").read_text()

    rb.write_text("# Rulebook A, regenerated\n")  # same name, different text
    out = archive_run.archive(run, "a", force=True)
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["rulebook"]["status"] == "hash_mismatch" and not (out / "rulebook").exists()
    assert "**Not copied:**" in (out / "summary.md").read_text()

    rb.write_text("# Rulebook A\n- trees give wood\n")  # restored: backfill the old archive
    (out / "summary.md").write_text("old summary")
    assert archive_run.add_rulebook(out)["status"] == "copied"
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["files"].count("rulebook/vlm_a.md") == 1 and (out / "rulebook" / "vlm_a.md").exists()
    assert "Rulebook: `rulebooks/vlm_a.md`" in (out / "summary.md").read_text()


def test_trajectory_collection_starts_from_saved_frontier(tmp_path):
    """OSCAR run 6: collect_diamond's failure analysis got 0 segments, because collection began
    in fresh worlds and none finished the 13-step prefix in time. Training's frontier states
    are now saved and collection starts there."""
    import jax
    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "run.goal_key=wood_pickaxe", "ppo.num_envs=8",
                                       "analysis.collect_envs=8", "analysis.collect_steps=40",
                                       "training.skill_timeout=10"])
    run.step(); run.step()  # extract(load) -> rewards -> plan
    name = "make_wood_pickaxe"
    stage, p = run._stage_for(name, 1000)
    carry, _ = stage.executor.init(jax.random.PRNGKey(1), 8)
    assert run._load_frontier(name, p, stage.executor) is None
    run._save_frontier(name, p, carry)  # nothing reached the frontier: no file
    assert not run._frontier_path().exists()
    carry = carry.replace(fr_valid=carry.fr_valid.at[:3].set(True))
    run._save_frontier(name, p, carry)
    fr = run._load_frontier(name, p, stage.executor)
    assert fr is not None and jax.tree_util.tree_leaves(fr[1])[0].shape[0] == 3
    assert run._load_frontier("collect_wood", p, stage.executor) is None  # other skill: ignored
    segs = run._collect(name)
    assert segs and segs[0].from_frontier and all(s.outcome in ("success", "death", "timeout") for s in segs)


def test_eval_reports_death_causes():
    import jax
    import jax.numpy as jnp
    from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset
    from scalar.env.abstract_state import M, abstract_state
    from scalar.eval import DEATH_CAUSES, LAVA, death_cause, evaluate
    from scalar.rl import networks
    from scalar.rl.executor import NUM_ACTIONS
    from scalar.rl.trainer import build_stage
    env = CraftaxClassicSymbolicEnvNoAutoReset()
    _, s = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    z = abstract_state(s)
    far = z.replace(mob_dist=jnp.full_like(z.mob_dist, 99), food=jnp.int32(5), drink=jnp.int32(5), energy=jnp.int32(5))
    cause = lambda pre, st: DEATH_CAUSES[int(death_cause(pre, st))]
    assert cause(far, s) == "other"
    assert cause(far.replace(drink=jnp.int32(0)), s) == "starvation"
    assert cause(far.replace(mob_dist=far.mob_dist.at[M.ZOMBIE].set(1)), s) == "zombie"
    assert cause(far.replace(mob_dist=far.mob_dist.at[M.SKELETON].set(3)), s) == "skeleton"
    p = s.player_position
    assert cause(far.replace(drink=jnp.int32(0)), s.replace(map=s.map.at[p[0], p[1]].set(LAVA))) == "lava"

    cfg = load_config(None, ["survival.enabled=false", "run.goal_key=wood_pickaxe", "training.skill_timeout=50"])
    lib = oracle_library()
    obs_dim = build_stage(cfg, lib, plan(lib, "wood_pickaxe"), 1).executor.obs_dim
    c = cfg.ppo
    params = networks.init_params(jax.random.PRNGKey(0), obs_dim, NUM_ACTIONS, int(cfg.skills.max_skills),
                                  int(c.trunk_width), int(c.head_width), int(c.head_layers))
    res = evaluate(cfg, lib, params, episodes=16, max_steps=200)
    assert isinstance(res["stalled_with_achievement"], dict)
    d = res["death_causes"]
    assert set(d["causes"]) == set(DEATH_CAUSES) and 0.0 <= d["during_survival_interrupt"] <= 1.0
    if res["deaths"] > 0:
        assert abs(sum(d["causes"].values()) - 1.0) < 1e-6 and abs(sum(d["at_step"].values()) - 1.0) < 1e-6


# Reward code Claude wrote in OSCAR M6 run 1 (abridged to the shaping terms that mattered)
M6_PLACE_FURNACE = '''
def task_is_done(prev, curr, start, n):
    consumed = start.inventory.stone - curr.inventory.stone
    return (consumed >= n) & (curr.facing_block == B.FURNACE)

def task_reward(prev, curr, start, n):
    sparse = ((prev.inventory.stone > curr.inventory.stone) & (curr.facing_block == B.FURNACE) & (prev.facing_block != B.FURNACE)).astype(jnp.float32)
    table_dist = curr.block_dist[B.CRAFTING_TABLE]
    stone_dist = curr.block_dist[B.STONE]
    table_vis = (table_dist < BIG).astype(jnp.float32)
    stone_vis = (stone_dist < BIG).astype(jnp.float32)
    near_table = curr.near_block[B.CRAFTING_TABLE].astype(jnp.float32)
    table_term = table_vis * (1.0 / (1.0 + table_dist.astype(jnp.float32)) + 0.5 * near_table)
    stone_term = stone_vis * (0.5 / (1.0 + stone_dist.astype(jnp.float32)))
    dense = 0.01 * jnp.where(curr.inventory.stone >= n, table_term, stone_term)
    return sparse + (sparse == 0.0).astype(jnp.float32) * dense
'''
M6_COLLECT_DRINK = '''
def task_is_done(prev, curr, start, n):
    gain = curr.drink - start.drink
    target = jnp.maximum(jnp.minimum(n, 9 - start.drink), 1)
    return (gain >= target) | ((curr.drink > prev.drink) & (curr.drink >= 9))

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.drink - prev.drink, 0).astype(jnp.float32)
    d = curr.block_dist[B.WATER]
    dist_term = jnp.where(d < BIG, 1.0 / (1.0 + d.astype(jnp.float32)), 0.0)
    face_term = (curr.facing_block == B.WATER).astype(jnp.float32)
    dense = 0.01 * (dist_term + face_term)
    return (sparse + (sparse == 0.0).astype(jnp.float32) * dense).astype(jnp.float32)
'''
M6_COLLECT_IRON = '''
def task_is_done(prev, curr, start, n):
    return (curr.inventory.iron - start.inventory.iron) >= n

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.inventory.iron - prev.inventory.iron, 0).astype(jnp.float32)
    both_visible = (prev.block_dist[B.IRON] < BIG) & (curr.block_dist[B.IRON] < BIG)
    delta = jnp.clip(prev.block_dist[B.IRON] - curr.block_dist[B.IRON], -1, 1).astype(jnp.float32) * both_visible.astype(jnp.float32)
    facing = (curr.facing_block == B.IRON).astype(jnp.float32)
    has_pick = (curr.inventory.stone_pickaxe > 0).astype(jnp.float32)
    dense = 0.01 * has_pick * (delta + 0.5 * facing)
    return (sparse + (sparse == 0.0).astype(jnp.float32) * dense).astype(jnp.float32)
'''
M6_COLLECT_DIAMOND = '''
def task_is_done(prev, curr, start, n):
    return (curr.inventory.diamond - start.inventory.diamond) >= n

def task_reward(prev, curr, start, n):
    sparse = (curr.inventory.diamond - prev.inventory.diamond).astype(jnp.float32)
    pd = prev.block_dist[B.DIAMOND]
    cd = curr.block_dist[B.DIAMOND]
    visible = (pd < BIG) & (cd < BIG)
    progress = jnp.clip((pd - cd).astype(jnp.float32), -1.0, 1.0)
    closeness = 0.1 * (99.0 - cd.astype(jnp.float32)) / 99.0
    facing = 0.5 * (curr.facing_block == B.DIAMOND).astype(jnp.float32)
    dense = 0.01 * (curr.inventory.iron_pickaxe > 0).astype(jnp.float32) * visible.astype(jnp.float32) * (progress + closeness + facing)
    return (sparse + (sparse == 0.0).astype(jnp.float32) * dense).astype(jnp.float32)
'''
M6_SLEEP = '''
def task_is_done(prev, curr, start, n):
    return (curr.energy - start.energy) >= n

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.energy - prev.energy, 0).astype(jnp.float32)
    dense = 0.01 * (curr.is_sleeping.astype(jnp.float32) + 0.25 * jnp.minimum(curr.inventory.stone, 4).astype(jnp.float32) / 4.0)
    return (sparse + (sparse == 0.0).astype(jnp.float32) * dense).astype(jnp.float32)
'''
M6_EAT_COW = '''
def task_is_done(prev, curr, start, n):
    return (curr.food - start.food) >= n

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.food - prev.food, 0).astype(jnp.float32)
    dense = 0.01 * jnp.where((prev.mob_dist[M.COW] < BIG) & (curr.mob_dist[M.COW] < BIG), jnp.clip(prev.mob_dist[M.COW] - curr.mob_dist[M.COW], -1, 1), 0).astype(jnp.float32)
    return (sparse + (sparse == 0.0).astype(jnp.float32) * dense).astype(jnp.float32)
'''


def test_validation_rejects_reward_for_standing_still():
    """OSCAR M6 run 1: shaping that pays for being near/facing something made 'stay here'
    as good as finishing (place_furnace 30% in eval, 92% of deaths during survival skills)."""
    from scalar.skills.validate import validate_skill
    lib = oracle_library()
    cases = {"place_furnace": M6_PLACE_FURNACE, "collect_drink": M6_COLLECT_DRINK, "collect_iron": M6_COLLECT_IRON,
             "collect_diamond": M6_COLLECT_DIAMOND, "sleep": M6_SLEEP}
    for name, code in cases.items():
        s = lib[name]
        s.reward_code = code
        assert any("nothing changed" in e for e in validate_skill(s)[1]), name
    s = lib["eat_cow"]
    s.reward_code = M6_EAT_COW  # pure differences: fine
    assert validate_skill(s)[1] == []


# place_furnace as Claude wrote it in OSCAR M6 run 3 (verbatim)
M6_RUN3_PLACE_FURNACE = '''
def task_is_done(prev, curr, start, n):
    used = (start.inventory.stone - curr.inventory.stone) >= n
    return used & curr.near_block[B.FURNACE]


def task_reward(prev, curr, start, n):
    placed = (curr.facing_block == B.FURNACE) & (prev.facing_block != B.FURNACE) & (curr.inventory.stone < prev.inventory.stone)
    ach = curr.achievements[A.PLACE_FURNACE] & ~prev.achievements[A.PLACE_FURNACE]
    sparse = jnp.where(placed | ach, 1.0, 0.0).astype(jnp.float32)
    pd = prev.block_dist[B.CRAFTING_TABLE]
    cd = curr.block_dist[B.CRAFTING_TABLE]
    visible = (pd < BIG) & (cd < BIG)
    dist_term = jnp.where(visible, jnp.clip((pd - cd).astype(jnp.float32), -1.0, 1.0), 0.0)
    stone_term = jnp.clip((curr.inventory.stone - prev.inventory.stone).astype(jnp.float32), 0.0, 1.0)
    dense = 0.01 * jnp.where(curr.inventory.stone >= n, dist_term, stone_term)
    return (sparse + (sparse == 0.0).astype(jnp.float32) * dense).astype(jnp.float32)
'''


def test_validation_rejects_done_check_on_net_material_change():
    """OSCAR M6 run 3: place_furnace was done only when stone had dropped since `start`. Agents
    that mined one more stone before placing the furnace never finished the step: every eval
    episode placed a furnace, but only 35% completed place_furnace, and none reached a diamond."""
    from scalar.skills.validate import validate_skill
    lib = oracle_library()
    for s in lib:  # oracle place_furnace: a furnace appears and stone drops on that step
        assert validate_skill(s)[1] == [], s.name
    s = lib["place_furnace"]
    s.reward_code = M6_RUN3_PLACE_FURNACE
    errs = validate_skill(s, n_values=(1,))[1]
    assert len(errs) == 1 and "collected one more stone" in errs[0], errs


def test_budget_end_above_failure_floor_graduates_without_analysis(tmp_path, monkeypatch):
    """OSCAR M6 run 2: collect_diamond ended its budget at 75% (goal threshold 90%) and was sent
    to failure analysis; the revisions restarted it down to 1%. Paper E.5: analysis below 2% only."""
    from types import SimpleNamespace
    import scalar.loop as loop_mod
    from scalar.rl.trainer import StageResult
    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "run.goal_key=wood_pickaxe"])
    run.step(); run.step()  # extract(load) -> rewards -> plan
    run.step()  # plan -> train collect_wood
    assert run.state["stage"] == "train"
    name = run.state["current"]
    run.lib[name].verified = True

    def fake_train(stage, rs, budget_frames, **kw):
        return SimpleNamespace(params=rs.params, opt_state=rs.opt_state, carry=rs.carry), \
            StageResult(status="budget", success_rate=0.75, frames=budget_frames, total_successes=10, total_attempts=100)
    monkeypatch.setattr(loop_mod, "train_stage", fake_train)
    run.step()
    assert run.state["stage"] == "plan" and run.skill_state(name)["status"] == "graduated"
    assert any(e["event"] == "graduated_below_threshold" for e in _events(run))

    def fake_train_fail(stage, rs, budget_frames, **kw):
        return SimpleNamespace(params=rs.params, opt_state=rs.opt_state, carry=rs.carry), \
            StageResult(status="budget", success_rate=0.01, frames=budget_frames, total_successes=1, total_attempts=100)
    monkeypatch.setattr(loop_mod, "train_stage", fake_train_fail)
    run.step()  # plan -> train next skill
    run.lib[run.state["current"]].verified = True
    run.step()
    assert run.state["stage"] == "analyze_failure"


def test_warns_when_fresh_episodes_rarely_reach_the_target(tmp_path, monkeypatch):
    """OSCAR M6 run 3: collect_diamond trained to 66% from frontier restores while ~0.1% of
    fresh-world episodes reached it; nothing flagged it until the eval (0%)."""
    from types import SimpleNamespace
    import scalar.loop as loop_mod
    from scalar.rl.trainer import StageResult
    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "run.goal_key=wood_pickaxe"])
    run.step(); run.step(); run.step()  # extract(load) -> rewards -> plan -> train collect_wood
    reach = {"att": 0}

    def fake_train(stage, rs, budget_frames, **kw):
        return SimpleNamespace(params=rs.params, opt_state=rs.opt_state, carry=rs.carry), \
            StageResult(status="graduated", success_rate=0.9, frames=budget_frames, total_successes=90,
                        total_attempts=100, fresh_episodes=1000, fresh_attempts=reach["att"], fresh_successes=0)
    monkeypatch.setattr(loop_mod, "train_stage", fake_train)
    run.lib[run.state["current"]].verified = True
    run.step()  # collect_wood: single-step prefix, no warning
    assert not any(e["event"] == "fresh_chain_weak" for e in _events(run))
    run.step()  # plan -> place_table (prefix of 2)
    run.lib[run.state["current"]].verified = True
    reach["att"] = 50
    run.step()
    assert not any(e["event"] == "fresh_chain_weak" for e in _events(run))
    end = [e for e in _events(run) if e["event"] == "train_end"][-1]
    assert end["fresh_reach"] == 0.05 and end["fresh_episodes"] == 1000
    run.step()  # plan -> make_wood_pickaxe
    run.lib[run.state["current"]].verified = True
    reach["att"] = 1
    run.step()
    w = [e for e in _events(run) if e["event"] == "fresh_chain_weak"]
    assert len(w) == 1 and w[0]["fresh_reach"] == 0.001


def test_eval_flags_steps_stalled_after_their_achievement():
    import numpy as np
    from scalar.env.abstract_state import ACHIEVEMENT_NAMES
    from scalar.eval import stalled_with_achievement, step_achievements
    lib = oracle_library()
    p = plan(lib, "wood_pickaxe")
    steps = [s.skill for s in p.steps]
    m = step_achievements(lib, p)
    i = steps.index("place_table")
    assert ACHIEVEMENT_NAMES.index("place_table") in m[i]
    assert steps.index("collect_wood", steps.index("collect_wood") + 1) not in m  # repeated step: skipped
    ach = np.zeros((4, len(ACHIEVEMENT_NAMES)), bool)
    ach[:3, ACHIEVEMENT_NAMES.index("place_table")] = True
    max_pos = np.array([i, i, i + 1, i])  # 2 ended on place_table with the table placed; 1 without
    assert stalled_with_achievement(lib, p, max_pos, ach) == {f"{i}:place_table": 0.5}


def test_requirement_only_revision_keeps_the_policy_head(tmp_path):
    import copy
    from scalar.skills.spec import Gain
    run = _oracle_run(tmp_path, extra=["survival.enabled=false", "run.goal_key=wood_pickaxe"])
    run.step(); run.step()
    run._stage_for("make_wood_pickaxe", 1000)  # creates params
    new = copy.deepcopy(run.lib["make_wood_pickaxe"])
    new.requirements["wood"] = "lambda n: 3"
    run._apply("make_wood_pickaxe", new, "test")
    assert not any(e["event"] == "head_reset" for e in _events(run))
    new = copy.deepcopy(run.lib["make_wood_pickaxe"])
    new.gain["wood_sword"] = Gain("inventory", "lambda n: 1")
    run._apply("make_wood_pickaxe", new, "test")
    assert any(e["event"] == "head_reset" and e["skill"] == "make_wood_pickaxe" for e in _events(run))
