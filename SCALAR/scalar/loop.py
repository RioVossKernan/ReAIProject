"""SCALAR main loop (paper Algorithms 1 & 2) as a resumable state machine.

    EXTRACT -> PREREQS -> REWARDS -> PLAN -> TRAIN(skill) -+-> PLAN (graduated)
                 ^          ^         |                    +-> ANALYZE_SUCCESS (first success)
                 |          |         +-> propose_skill    +-> ANALYZE_FAILURE (budget spent)
                 +----------+---- (revisions / proposals) ----+
    ... until the goal skill graduates (DONE) or a skill can't be fixed (STUCK).

Everything is persisted in run.dir:
    state.json                loop state (saved after every transition)
    library/vNNN.json         skill library versions (latest.json = current)
    ckpt/params.msgpack, ckpt/opt.msgpack
    logs/events.jsonl         what happened and why
    logs/metrics.jsonl        training metrics
    llm_cache/                every LLM request/response

Exit codes: 0 done · 2 stuck (needs a human) · 3 LLM cache miss in staged mode · 4 stopped by signal
            · 5 reached --stop-before stage (staged mode: LLM job stops before training).

Usage:
    python -m scalar.loop --config configs/default.yaml run.dir=runs/myrun llm.model=...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import signal
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from scalar.analysis.revise import apply_revision
from scalar.analysis.trajectories import collect_segments, summarize_many
from scalar.config import Config, load_config, resolve_path
from scalar.llm import stages
from scalar.llm.client import LLMCacheMiss, LLMClient
from scalar.planner.planner import Plan, PlanError, PlanStep, plan
from scalar.rl import networks
from scalar.rl.executor import NUM_ACTIONS
from scalar.rl.ppo import make_optimizer, reset_head_opt_state
from scalar.rl.trainer import build_stage, train_stage
from scalar.skills.library import SkillLibrary
from scalar.skills.oracle import oracle_library
from scalar.skills.validate import validate_skill

EXIT_DONE, EXIT_STUCK, EXIT_CACHE_MISS, EXIT_STOPPED, EXIT_STAGE_REACHED = 0, 2, 3, 4, 5
MAX_PROPOSALS_PER_KEY = 3


class Stuck(Exception):
    pass


class Run:
    def __init__(self, cfg: Config, llm=None):
        self.cfg = cfg
        self.dir = resolve_path(cfg.run.dir)
        for sub in ("library", "ckpt", "logs", "llm_cache"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        self.rulebook = resolve_path(cfg.run.rulebook).read_text()
        self.llm = llm or LLMClient(cfg.llm, self.dir / "llm_cache",
                                    stop_on_cache_miss=bool(cfg.run.stop_on_llm_cache_miss), log=self.event)
        self.state = self._load_state()
        self.lib = SkillLibrary.load(self.dir / "library") if (self.dir / "library" / "latest.json").exists() else None
        self.params = None
        self.opt_state = None
        self.stop_requested = False

    # ------------------------------------------------------------ persistence
    def _load_state(self) -> dict:
        p = self.dir / "state.json"
        if p.exists():
            return json.loads(p.read_text())
        return {
            "stage": "extract", "goal_key": self.cfg.run.goal_key,
            "rulebook_sha256": hashlib.sha256(self.rulebook.encode()).hexdigest(),
            "skills": {}, "current": None, "stage_frames": 0, "total_frames": 0,
            "pending": [], "proposals": {}, "iterations": 0,
        }

    def save_state(self):
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.dir / "state.json")

    def save_library(self, why: str):
        path = self.lib.save(self.dir / "library")
        self.event({"event": "library_saved", "version": self.lib.version, "why": why, "path": path.name})

    def event(self, rec: dict):
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
        with open(self.dir / "logs" / "events.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("[scalar]", json.dumps(rec)[:400], flush=True)

    def metric(self, rec: dict):
        with open(self.dir / "logs" / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        keys = ("frames", "success_rate", "window_attempts", "fresh_reach", "deaths", "target_frame_frac", "fps")
        print("   ", self.state.get("current"), {k: round(rec[k], 3) for k in keys if k in rec}, flush=True)

    def _warn_fresh_chain(self, name: str, prefix, res) -> None:
        """Warn when episodes starting in a fresh world almost never get through the prefix to
        the target skill. The success rate can't show this: it is dominated by attempts restored
        from frontier checkpoints (OSCAR M6 run 3: collect_diamond at 66% while ~0.1% of fresh
        episodes reached it, because place_furnace never registered as done; eval 0%)."""
        tc = self.cfg.training
        warn_below = float(tc.get("fresh_reach_warn", 0.0) or 0.0)
        if len(prefix.steps) < 2 or res.fresh_episodes < int(tc.get("fresh_warn_min_episodes", 200)):
            return
        if res.fresh_reach >= warn_below:
            return
        self.event({"event": "fresh_chain_weak", "skill": name, "fresh_reach": round(res.fresh_reach, 4),
                    "fresh_episodes": res.fresh_episodes, "warn_below": warn_below,
                    "note": "fresh-world episodes rarely reach this skill; the plan may break at an earlier step "
                            "(check the eval's `completed` and `stalled_with_achievement`)"})

    def skill_state(self, name: str) -> dict:
        return self.state["skills"].setdefault(name, {"status": "untrained", "frames": 0, "revisions": 0,
                                                      "success_rate": 0.0})

    # ------------------------------------------------------------ params
    def _ensure_params(self, obs_dim: int):
        if self.params is not None:
            return
        c = self.cfg.ppo
        params = networks.init_params(jax.random.PRNGKey(int(self.cfg.run.seed)), obs_dim, NUM_ACTIONS,
                                      int(self.cfg.skills.max_skills), int(c.trunk_width), int(c.head_width),
                                      int(c.head_layers))
        opt_state = make_optimizer(c).init(params)
        pp, op = self.dir / "ckpt" / "params.msgpack", self.dir / "ckpt" / "opt.msgpack"
        if pp.exists():
            params = serialization.from_bytes(params, pp.read_bytes())
            if op.exists():
                opt_state = serialization.from_bytes(opt_state, op.read_bytes())
        self.params, self.opt_state = params, opt_state

    def save_params(self):
        if self.params is None:
            return
        (self.dir / "ckpt" / "params.msgpack").write_bytes(serialization.to_bytes(self.params))
        (self.dir / "ckpt" / "opt.msgpack").write_bytes(serialization.to_bytes(self.opt_state))

    def reset_skill_head(self, name: str):
        sid = self.lib.ids[name]
        if self.params is None:
            pp = self.dir / "ckpt" / "params.msgpack"
            if not pp.exists():
                return
            # need a template; obs_dim comes from any executor
            from scalar.rl.executor import Executor
            self._ensure_params(Executor([0], [1], [lambda *a: 0.0], [lambda *a: False]).obs_dim)
        c = self.cfg.ppo
        key = jax.random.PRNGKey(int(self.cfg.run.seed) * 1000 + sid + 17 * self.skill_state(name)["revisions"])
        self.params = networks.reset_head(self.params, sid, key, int(c.trunk_width), int(c.head_width),
                                          int(c.head_layers), NUM_ACTIONS)
        self.opt_state = reset_head_opt_state(self.opt_state, sid)
        self.save_params()
        self.event({"event": "head_reset", "skill": name, "id": sid})

    # ------------------------------------------------------------ stages
    def go(self, stage: str, **kw):
        self.state["stage"] = stage
        self.state.update(kw)
        self.save_state()

    def do_extract(self):
        src = self.cfg.run.library
        if src:
            self.lib = oracle_library() if src == "oracle" else SkillLibrary.load(resolve_path(src))
            self.event({"event": "library_loaded", "source": src, "skills": list(self.lib.skills)})
            self.save_library(f"loaded {src}")
            return self.go("rewards", pending=[s.name for s in self.lib if not s.reward_code])
        self.lib = stages.extract_skills(self.llm, self.rulebook, max_retries=int(self.cfg.llm.max_retries),
                                         log=self.event)
        self.event({"event": "extracted", "skills": list(self.lib.skills)})
        self.save_library("extract")
        self.go("prereqs", pending=list(self.lib.skills))

    def do_prereqs(self):
        while self.state["pending"]:
            name = self.state["pending"][0]
            if name in self.lib:
                s, errs = stages.infer_prereqs(self.llm, self.rulebook, self.lib, name,
                                               max_retries=int(self.cfg.llm.max_retries))
                if errs:
                    self.event({"event": "prereqs_failed_dropping_skill", "skill": name, "errors": errs})
                    self.lib.remove(name)
                else:
                    self.lib.replace(s)
                    self.event({"event": "prereqs", "skill": name, "requirements": s.requirements,
                                "consumption": s.consumption})
                self.save_library(f"prereqs {name}")
            self.state["pending"].pop(0)
            self.save_state()
        self.go("rewards", pending=[s.name for s in self.lib if not s.reward_code])

    def do_rewards(self):
        while self.state["pending"]:
            name = self.state["pending"][0]
            if name in self.lib:
                s, errs = stages.generate_reward(self.llm, self.lib[name], attempts=int(self.cfg.skills.codegen_attempts),
                                                 validate_n=tuple(self.cfg.skills.validate_n))
                if errs:
                    self.event({"event": "reward_codegen_failed_dropping_skill", "skill": name, "errors": errs})
                    # A later proposal for these keys must not be the same (cached) request:
                    # tell it why this skill was dropped (OSCAR run 3 looped on a cached proposal).
                    pe = self.state.setdefault("proposal_errors", {})
                    for k in self.lib[name].gain:
                        pe[k] = [f"skill {name!r} was dropped: no valid reward code could be written for it: " + e
                                 for e in errs[:3]]
                    self.lib.remove(name)
                else:
                    self.lib.replace(s)
                    self.event({"event": "reward_code", "skill": name})
                self.save_library(f"reward {name}")
            self.state["pending"].pop(0)
            self.save_state()
        self.go("plan")

    # ------------------------------------------------------------ survival
    def survival_providers(self) -> dict[str, str]:
        """intrinsic key -> skill restoring it (library intrinsic gains), excluding abandoned ones."""
        out = {}
        sc = self.cfg.get("survival", {}) or {}
        for key in sc.get("keys", []) if sc.get("enabled") else []:
            for s in self.lib.providers(key):
                g = s.gain.get(key)
                if g and g.type == "intrinsic" and s.reward_code and \
                        self.skill_state(s.name)["status"] not in ("abandoned", "stuck"):
                    out[key] = s.name
                    break
        return out

    def survival_ready(self) -> dict[str, str]:
        return {k: v for k, v in self.survival_providers().items() if self.skill_state(v)["status"] == "graduated"}

    def _survival_step(self):
        """Returns True if it moved the loop to a survival-related stage."""
        sc = self.cfg.get("survival", {}) or {}
        if not sc.get("enabled"):
            return False
        prov = self.survival_providers()
        for key in sc.get("keys", []):
            if key in prov or not sc.get("propose_missing", True):
                continue
            tries = self.state["proposals"].get(key, 0)
            if tries >= 1:
                continue
            self.state["proposals"][key] = tries + 1
            self.save_state()
            s, errs = stages.propose_skill(self.llm, self.rulebook, self.lib, key, f"no skill restores {key!r}",
                                           max_retries=int(self.cfg.llm.max_retries))
            if s is None:
                self.event({"event": "survival_proposal_failed", "key": key, "errors": errs})
                continue
            self.lib.add(s)
            self.event({"event": "proposal", "skill": s.name, "gain": list(s.gain), "for": f"survival:{key}"})
            self.save_library(f"survival proposal {s.name}")
            self.go("rewards", pending=[s.name])
            return True
        if sc.get("train_first", True):
            for key, name in prov.items():
                if self.skill_state(name)["status"] in ("graduated", "abandoned", "stuck"):
                    continue
                if self.state.get("current") != name or self.state.get("train_survival_key") != key:
                    self.state["stage_frames"] = 0
                self.go("train", current=name, train_survival_key=key)
                return True
        return False

    def _give_up(self, name: str, reason: str):
        """A survival skill that can't be learned is abandoned (the run continues without
        that interrupt); any other skill makes the run stuck."""
        st = self.skill_state(name)
        if self.state.get("train_survival_key"):
            st["status"] = "abandoned"
            self.event({"event": "survival_skill_abandoned", "skill": name, "reason": reason})
            return self.go("plan", stage_frames=0, train_survival_key=None)
        st["status"] = "stuck"
        self.save_state()
        raise Stuck(reason)

    def do_plan(self):
        goal = self.state["goal_key"]
        try:
            p = plan(self.lib, goal)
        except PlanError as e:
            return self._handle_plan_error(e)
        self.event({"event": "plan", "plan": str(p), "warnings": p.warnings[:5]})
        goal_skill = p.steps[-1].skill
        self.state["goal_skill"] = goal_skill
        if self._survival_step():
            return
        self.state["survival_ready"] = self.survival_ready()
        for name in p.unique_skills():
            st = self.skill_state(name)
            if st["status"] == "graduated":
                continue
            if st["status"] in ("stuck", "abandoned"):
                raise Stuck(f"skill {name} is on the plan but marked {st['status']}")
            if self.state.get("current") != name or self.state.get("train_survival_key"):
                self.state["stage_frames"] = 0
            return self.go("train", current=name, goal_skill=goal_skill, train_survival_key=None)
        self.event({"event": "done", "goal_skill": goal_skill, "total_frames": self.state["total_frames"]})
        self.go("done")

    def _handle_plan_error(self, e: PlanError):
        self.event({"event": "plan_error", "error": str(e), "missing_key": e.missing_key, "skill": e.skill})
        providers = self.lib.providers(e.missing_key) if e.missing_key else []
        if e.missing_key and not providers:
            n = self.state["proposals"].get(e.missing_key, 0)
            if n >= MAX_PROPOSALS_PER_KEY:
                raise Stuck(f"could not obtain a skill providing {e.missing_key!r}")
            self.state["proposals"][e.missing_key] = n + 1
            self.save_state()
            problem = str(e)
            prev = self.state.setdefault("proposal_errors", {}).get(e.missing_key)
            if prev:  # a retry must differ from the last (cached) attempt, and say what went wrong
                problem += ("\nAn earlier attempt to get a skill for this key failed because:\n- " + "\n- ".join(prev[:5])
                            + f"\n(attempt {n + 1} of {MAX_PROPOSALS_PER_KEY})")
            s, errs = stages.propose_skill(self.llm, self.rulebook, self.lib, e.missing_key, problem,
                                           max_retries=int(self.cfg.llm.max_retries))
            if s is None:
                self.state["proposal_errors"][e.missing_key] = errs
                self.event({"event": "proposal_failed", "key": e.missing_key, "errors": errs})
                return self.go("plan")
            self.lib.add(s)
            self.event({"event": "proposal", "skill": s.name, "gain": list(s.gain), "requirements": s.requirements})
            self.save_library(f"proposal {s.name}")
            return self.go("rewards", pending=[s.name])
        if e.skill and e.skill in self.lib:
            # e.g. a requirement above inventory capacity: ask for a corrected spec
            return self._revise_from_failure(e.skill, f"Planning error (no training yet): {e}", 0.0, 0)
        raise Stuck(f"unrecoverable planning error: {e}")

    # ------------------------------------------------------------ training
    def _stage_for(self, name: str, budget: int):
        key = self.state.get("train_survival_key")
        if key:
            p = Plan([PlanStep(name, 1)], goal_key=key)
            stage = build_stage(self.cfg, self.lib, p, budget_frames=budget, train_survival_key=key)
        else:
            p = plan(self.lib, self.state["goal_key"]).prefix_until(name)
            stage = build_stage(self.cfg, self.lib, p, budget_frames=budget, survival=self.survival_ready())
        self._ensure_params(stage.executor.obs_dim)
        return stage, p

    def _budget(self, name: str) -> tuple[int, float]:
        t = self.cfg.training
        if self.state.get("train_survival_key"):
            return int(self.cfg.survival.frames_per_skill), float(t.grad_threshold)
        is_goal = name == self.state.get("goal_skill")
        budget = int(t.frames_per_skill) + (int(t.goal_extra_frames) if is_goal else 0)
        return budget, float(t.goal_threshold if is_goal else t.grad_threshold)

    def do_train(self):
        name = self.state["current"]
        st = self.skill_state(name)
        budget, threshold = self._budget(name)
        stage, prefix = self._stage_for(name, budget)
        verified = self.lib[name].verified or not self.cfg.analysis.enabled
        self.event({"event": "train_start", "skill": name, "prefix": str(prefix), "budget": budget,
                    "survival_training": self.state.get("train_survival_key"),
                    "interrupts": [] if self.state.get("train_survival_key") else sorted(self.survival_ready().values()),
                    "threshold": threshold, "resume_frames": self.state["stage_frames"], "verified": verified})
        key = jax.random.PRNGKey(int(self.cfg.run.seed) * 7919 + self.state["iterations"])
        rs = stage.init_runner(key, self.params, self.opt_state)
        rs = rs.replace(frames=jax.numpy.asarray(self.state["stage_frames"], jax.numpy.int32))
        start_frames = self.state["stage_frames"]

        def checkpoint(rs_, frames):
            self.params, self.opt_state = rs_.params, rs_.opt_state
            self.save_params()
            self.state["stage_frames"] = frames
            self.save_state()

        rs, res = train_stage(
            stage, rs, budget_frames=budget, threshold=threshold, min_attempts=int(self.cfg.training.min_attempts),
            window=int(self.cfg.training.success_window), stop_on_first_success=not verified,
            frames_done=start_frames, log_every=int(self.cfg.training.log_every_updates),
            logger=lambda r: self.metric({"skill": name, **r}), checkpoint=checkpoint,
            ckpt_every=int(self.cfg.training.ckpt_every_updates), should_stop=lambda: self.stop_requested)
        self.params, self.opt_state = rs.params, rs.opt_state
        self.save_params()
        self._save_frontier(name, prefix, rs.carry)
        used = res.frames - start_frames
        st["frames"] += used
        st["success_rate"] = res.success_rate
        self.state["total_frames"] += used
        self.state["stage_frames"] = res.frames
        ev = {"event": "train_end", "skill": name, "status": res.status, "success_rate": round(res.success_rate, 4),
              "frames": res.frames}
        if len(prefix.steps) > 1:
            ev.update(fresh_episodes=res.fresh_episodes, fresh_reach=round(res.fresh_reach, 4),
                      fresh_success=round(res.fresh_successes / max(res.fresh_attempts, 1), 4))
        self.event(ev)
        self._warn_fresh_chain(name, prefix, res)
        if res.status == "stopped":
            self.save_state()
            raise KeyboardInterrupt
        if res.status == "first_success":
            return self.go("analyze_success")
        if res.status == "graduated":
            st["status"] = "graduated"
            return self.go("plan", stage_frames=0, train_survival_key=None)
        # budget exhausted
        if res.total_attempts == 0 and len(prefix.steps) > 1 and not self.state.get("train_survival_key"):
            return self._handle_stall(name, prefix, res)
        # Learned, but not to the threshold within the budget. Failure analysis is for skills that
        # (almost) never succeed (paper E.5: below 2%); above that, the spec works and revising it
        # only restarts training (OSCAR M6 run 2: collect_diamond at 75% was revised down to 1%).
        floor = float(self.cfg.analysis.failure_success_threshold)
        if res.success_rate >= floor:
            st["status"] = "graduated"
            st["below_threshold"] = True
            self.event({"event": "graduated_below_threshold", "skill": name, "success_rate": round(res.success_rate, 4),
                        "threshold": threshold, "failure_analysis_below": floor})
            return self.go("plan", stage_frames=0, train_survival_key=None)
        if self.cfg.analysis.enabled and st["revisions"] < int(self.cfg.analysis.max_revisions_per_skill):
            return self.go("analyze_failure")
        return self._give_up(name, f"skill {name} did not reach {threshold:.0%} (got {res.success_rate:.1%}) and has no revisions left")

    def _handle_stall(self, name, prefix, res):
        """The target was never attempted: every env stalled at an earlier plan step, so
        analysing the target's (non-existent) trajectories can't help (OSCAR run 4).
        Re-check the earlier skills' code with the current validator and regenerate
        any that fail; otherwise stop with a reason that names the stalled step."""
        stall = prefix.steps[min(res.max_pos, len(prefix.steps) - 1)].skill
        self.event({"event": "target_never_reached", "skill": name, "stalled_at_step": res.max_pos,
                    "stalled_skill": stall, "frames": res.frames})
        bad = {}
        for s in dict.fromkeys(st.skill for st in prefix.steps[:-1]):
            _, errs = validate_skill(self.lib[s], n_values=tuple(self.cfg.skills.validate_n))
            if errs:
                bad[s] = errs
        if not bad:
            st = self.skill_state(stall)
            st["status"] = "stuck"
            raise Stuck(f"plan step {res.max_pos} ({stall}) never completed while training {name}; "
                        "its code passes validation, so this needs a closer look")
        for s, errs in bad.items():
            self.event({"event": "revalidation_failed", "skill": s, "errors": errs[:3]})
            self.lib[s].reward_code = None
            self.skill_state(s)["status"] = "untrained"
            self.reset_skill_head(s)
        self.save_library("revalidation: " + ", ".join(bad))
        return self.go("rewards", pending=list(bad), stage_frames=0)

    def _frontier_path(self):
        return self.dir / "ckpt" / "frontier.npz"

    def _save_frontier(self, name: str, prefix, carry):
        """Keep some of training's frontier states (envs that got through the whole prefix) so
        trajectory analysis can start there. Without them, a long prefix that fresh worlds
        rarely finish gives no target attempts to analyze (OSCAR run 6, collect_diamond)."""
        path = self._frontier_path()
        valid = np.flatnonzero(np.asarray(jax.device_get(carry.fr_valid)))
        if len(prefix.steps) < 2 or len(valid) == 0:
            path.unlink(missing_ok=True)
            return
        idx = valid[: int(self.cfg.analysis.collect_envs)]
        leaves = [np.asarray(jax.device_get(x))[idx] for x in jax.tree_util.tree_leaves((carry.fr_state, carry.fr_z))]
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, *leaves, skill=np.array(name), prefix=np.array(str(prefix)))
        tmp.replace(path)

    def _load_frontier(self, name: str, prefix, executor):
        path = self._frontier_path()
        if not path.exists():
            return None
        with np.load(path) as f:
            if str(f["skill"]) != name or str(f["prefix"]) != str(prefix):
                return None
            carry, _ = executor.init(jax.random.PRNGKey(0), 1)
            treedef = jax.tree_util.tree_structure((carry.fr_state, carry.fr_z))
            leaves = [jnp.asarray(f[f"arr_{i}"]) for i in range(treedef.num_leaves)]
        return jax.tree_util.tree_unflatten(treedef, leaves)

    def _collect(self, name: str):
        budget, _ = self._budget(name)
        stage, p = self._stage_for(name, budget)
        a = self.cfg.analysis
        key = jax.random.PRNGKey(int(self.cfg.run.seed) * 31 + self.state["iterations"])
        frontier = self._load_frontier(name, p, stage.executor)
        self._collected_from_frontier = frontier is not None
        return collect_segments(stage, self.params, key, int(a.collect_envs), int(a.collect_steps), frontier=frontier)

    def _analysis_text(self, kind: str, name: str) -> str:
        """Trajectory summaries for the LLM, cached on disk so that in staged mode
        the RL job (GPU) collects them and the LLM job only reads them."""
        st = self.skill_state(name)
        path = self.dir / "analysis" / f"{kind}_{name}_rev{st['revisions']}_f{self.state['stage_frames']}.txt"
        if path.exists():
            return path.read_text()
        segs = self._collect(name)
        wins = [s for s in segs if s.outcome == "success"]
        fails = [s for s in segs if s.outcome != "success"]
        self.event({"event": "trajectories", "skill": name, "kind": kind, "segments": len(segs), "successes": len(wins),
                    "from_frontier": getattr(self, "_collected_from_frontier", False)})
        if kind == "success":
            text = summarize_many(wins, int(self.cfg.analysis.num_trajectories))
        else:
            text = summarize_many(fails, int(self.cfg.analysis.max_failure_trajectories))
            if wins:
                text += "\n\nFor comparison, successful executions:\n" + summarize_many(wins, 3)
            text = text or "(no attempts reached the target skill)"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        return text

    def do_analyze_success(self):
        name = self.state["current"]
        text = self._analysis_text("success", name)
        if not text:
            # too rare to sample right now; keep training and try again at graduation
            self.lib[name].verified = True
            self.save_library(f"verify {name} (no samples)")
            return self.go("train")
        new, errs = stages.analyze_success(self.llm, self.lib[name], self.lib, text,
                                           max_retries=int(self.cfg.llm.max_retries))
        if errs:
            self.event({"event": "analysis_failed", "skill": name, "errors": errs})
        self._apply(name, new, "success analysis")

    def do_analyze_failure(self):
        name = self.state["current"]
        text = self._analysis_text("failure", name)
        st = self.skill_state(name)
        self._revise_from_failure(name, text, st["success_rate"], self.state["stage_frames"])

    def _revise_from_failure(self, name, text, rate, frames):
        st = self.skill_state(name)
        if st["revisions"] >= int(self.cfg.analysis.max_revisions_per_skill):
            return self._give_up(name, f"skill {name} exhausted its revisions")
        new, errs = stages.analyze_failure(self.llm, self.rulebook, self.lib[name], self.lib, text, rate, frames,
                                           max_retries=int(self.cfg.llm.max_retries))
        if errs:
            self.event({"event": "analysis_failed", "skill": name, "errors": errs})
        changed = self._apply(name, new, "failure analysis")
        if not changed:
            return self._give_up(name, f"failure analysis for {name} proposed no change")

    def _apply(self, name, new, why) -> bool:
        old = self.lib[name]
        r = apply_revision(self.lib, old, new)
        st = self.skill_state(name)
        if r.ignored:
            self.event({"event": "revision_ignored", "skill": name, "why": why, "diff": r.ignored,
                        "reason": "intrinsic requirements are not planned for (survival interrupts handle them)"})
        if not r.changed:
            self.event({"event": "spec_confirmed", "skill": name, "why": why})
            self.save_library(f"verify {name}")
            self.go("train")
            return False
        st["revisions"] += 1
        st["status"] = "untrained"
        self.event({"event": "spec_revised", "skill": name, "why": why, "diff": r.diff, "gain_changed": r.gain_changed})
        self.save_library(f"revise {name}")
        if r.gain_changed:  # new reward code; otherwise the learned policy still fits the skill
            self.reset_skill_head(name)
        if r.gain_changed:
            self.go("rewards", pending=[name], stage_frames=0)
        else:
            self.go("plan", stage_frames=0)
        return True

    # ------------------------------------------------------------ driver
    def step(self):
        stage = self.state["stage"]
        self.state["iterations"] += 1
        getattr(self, f"do_{stage}")()

    def run(self, max_iterations: int | None = None, stop_before: str | None = None) -> int:
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGUSR1, self._on_signal)  # Slurm --signal=USR1@<secs>
        try:
            n = 0
            while self.state["stage"] not in ("done", "stuck"):
                if max_iterations is not None and n >= max_iterations:
                    return EXIT_STOPPED
                if stop_before and self.state["stage"] == stop_before:
                    self.event({"event": "stop_before", "stage": stop_before})
                    return EXIT_STAGE_REACHED
                if self.lib is None and self.state["stage"] != "extract":
                    raise Stuck("library missing for a resumed run")
                self.step()
                n += 1
            return EXIT_DONE if self.state["stage"] == "done" else EXIT_STUCK
        except LLMCacheMiss as e:
            self.event({"event": "llm_cache_miss_exit", "tag": str(e), "stage": self.state["stage"]})
            self.save_state()  # trajectory summaries (if any) were written before the LLM call
            return EXIT_CACHE_MISS
        except Stuck as e:
            self.event({"event": "stuck", "reason": str(e)})
            self.state["stuck_reason"] = str(e)
            self.go("stuck")
            return EXIT_STUCK
        except KeyboardInterrupt:
            self.event({"event": "stopped", "stage": self.state["stage"]})
            self.save_params()
            self.save_state()
            return EXIT_STOPPED

    def _on_signal(self, signum, frame):
        self.event({"event": "signal", "signum": signum})
        self.stop_requested = True
        if self.state["stage"] != "train":
            raise KeyboardInterrupt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-iterations", type=int, default=None)
    ap.add_argument("--stop-before", default=None, help="exit (code 5) when this stage is reached, e.g. train")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. ppo.num_envs=64")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    run = Run(cfg)
    code = run.run(args.max_iterations, stop_before=args.stop_before)
    run.event({"event": "exit", "code": code, "stage": run.state["stage"], "llm_usage": getattr(run.llm, "usage", {})})
    return code


if __name__ == "__main__":
    sys.exit(main())
