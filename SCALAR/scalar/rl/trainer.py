"""One curriculum stage: train the target skill (last step of a plan prefix),
with its prerequisite skills executing (and still training) before it.
"""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from scalar.planner.planner import Plan
from scalar.rl.executor import INTRINSIC_INDEX, Executor, NUM_ACTIONS, n_table
from scalar.rl.ppo import PPOStage, RunnerState
from scalar.skills.codegen import compile_skill_code
from scalar.skills.library import SkillLibrary


def build_stage(cfg, lib: SkillLibrary, prefix: Plan, budget_frames: int,
                survival: dict[str, str] | None = None, train_survival_key: str | None = None) -> PPOStage:
    """survival: intrinsic key -> name of a (graduated) skill that restores it; those
    skills interrupt the plan when the intrinsic runs low. train_survival_key: this
    stage trains the single-step prefix as the survival skill for that key."""
    slots = prefix.unique_skills()
    surv_items = [] if train_survival_key else [(k, v) for k, v in (survival or {}).items() if v in lib]
    for _, name in surv_items:
        if name not in slots:
            slots.append(name)
    fns = [compile_skill_code(lib[name].reward_code) for name in slots]

    def table(name, key):
        return n_table(lambda n: lib[name].gained(n).get(key, 0))

    sc = cfg.get("survival", {}) or {}
    kw = {}
    if train_survival_key:
        assert len(prefix.steps) == 1, "survival training stages have a single step"
        k = INTRINSIC_INDEX[train_survival_key]
        kw.update(step_refill_key=[k], step_n_tables=[table(prefix.steps[0].skill, train_survival_key)],
                  reset_low_key=k, reset_low_max=int(sc.get("low", 3)))
    ex = Executor(
        step_slot=[slots.index(s.skill) for s in prefix.steps],
        step_n=[s.n for s in prefix.steps],
        reward_fns=[f.reward for f in fns],
        done_fns=[f.is_done for f in fns],
        skill_timeout=int(cfg.training.skill_timeout),
        frontier_enabled=bool(cfg.frontier.enabled),
        restore_prob=float(cfg.frontier.restore_prob),
        sense_radius=cfg.env.sense_radius,
        max_timesteps=int(cfg.env.max_timesteps),
        surv_slots=[slots.index(n) for _, n in surv_items],
        surv_keys=[INTRINSIC_INDEX[k] for k, _ in surv_items],
        surv_n_tables=[table(n, k) for k, n in surv_items],
        surv_low=int(sc.get("low", 3)), surv_refill_to=int(sc.get("refill_to", 8)),
        surv_timeout=int(sc.get("timeout", 300)), surv_cooldown=int(sc.get("cooldown", 50)),
        **kw,
    )
    slot_ids = jnp.asarray([lib.ids[s] for s in slots], jnp.int32)
    if int(slot_ids.max()) >= int(cfg.skills.max_skills):
        raise ValueError("skill id exceeds skills.max_skills; increase it")
    return PPOStage(executor=ex, slot_ids=slot_ids, cfg_ppo=cfg.ppo, budget_frames=budget_frames)


class SuccessWindow:
    """Rolling success rate over roughly the last `window` target attempts."""

    def __init__(self, window: int):
        self.window = window
        self.buf = collections.deque()
        self.att = 0
        self.succ = 0
        self.total_succ = 0

    def add(self, succ: int, att: int):
        self.buf.append((succ, att))
        self.succ += succ
        self.att += att
        self.total_succ += succ
        while self.buf and self.att - self.buf[0][1] >= self.window:
            s, a = self.buf.popleft()
            self.succ -= s
            self.att -= a

    @property
    def rate(self) -> float:
        return self.succ / self.att if self.att else 0.0


@dataclass
class StageResult:
    status: str  # graduated | first_success | budget | stopped
    success_rate: float
    frames: int
    total_successes: int
    history: list = field(default_factory=list)
    total_attempts: int = 0  # attempts at the target skill over this call
    max_pos: int = 0         # furthest plan step any env reached (target = last step)
    # episodes that started in a fresh world (not restored from a frontier checkpoint) over this
    # call, how many of them reached the target skill, and how many finished it
    fresh_episodes: int = 0
    fresh_attempts: int = 0
    fresh_successes: int = 0

    @property
    def fresh_reach(self) -> float:
        """Share of fresh-world episodes that got through the whole prefix to the target skill.
        The success rate is dominated by frontier restores, so this is what shows whether the
        chain still works from scratch (OSCAR M6 run 3: 66% success rate, fresh reach ~0.1%)."""
        return self.fresh_attempts / self.fresh_episodes if self.fresh_episodes else 0.0


def train_stage(
    stage: PPOStage,
    rs: RunnerState,
    *,
    budget_frames: int,
    threshold: float,
    min_attempts: int,
    window: int,
    stop_on_first_success: bool,
    frames_done: int = 0,
    log_every: int = 10,
    logger: Callable[[dict], None] | None = None,
    checkpoint: Callable[[RunnerState, int], None] | None = None,
    ckpt_every: int = 50,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[RunnerState, StageResult]:
    win = SuccessWindow(window)
    frames = frames_done
    it = 0
    t0 = time.time()
    hist = []
    status = "budget"
    total_att, max_pos = 0, 0
    fresh = [0, 0, 0]  # episodes, attempts, successes from fresh worlds
    recent = collections.deque(maxlen=50)  # (fresh episodes, fresh attempts) per update
    while frames < budget_frames:
        rs, m = stage.update(rs)
        m = jax.device_get(m)
        it += 1
        frames += stage.frames_per_update
        win.add(int(m["successes"]), int(m["attempts"]))
        total_att += int(m["attempts"])
        max_pos = max(max_pos, int(m.get("max_pos", 0)))
        fe, fa = int(m.get("episodes_fresh", 0)), int(m.get("attempts_fresh", 0))
        fresh[0] += fe; fresh[1] += fa; fresh[2] += int(m.get("successes_fresh", 0))
        recent.append((fe, fa))
        re_, ra = sum(e for e, _ in recent), sum(a for _, a in recent)
        rec = {k: float(v) for k, v in m.items()}
        rec.update(frames=frames, success_rate=win.rate, window_attempts=win.att,
                   fresh_reach=ra / re_ if re_ else 0.0,
                   fps=(frames - frames_done) / max(time.time() - t0, 1e-6))
        hist.append(rec)
        if logger and (it % log_every == 0):
            logger(rec)
        if checkpoint and it % ckpt_every == 0:
            checkpoint(rs, frames)
        if stop_on_first_success and win.total_succ > 0:
            status = "first_success"
            break
        if win.att >= min_attempts and win.rate >= threshold:
            status = "graduated"
            break
        if should_stop and should_stop():
            status = "stopped"
            break
    if logger and hist:
        logger(hist[-1])
    return rs, StageResult(status=status, success_rate=win.rate, frames=frames,
                           total_successes=win.total_succ, history=hist, total_attempts=total_att, max_pos=max_pos,
                           fresh_episodes=fresh[0], fresh_attempts=fresh[1], fresh_successes=fresh[2])
