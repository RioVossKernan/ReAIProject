"""Smoke test: run one short Crafter episode with a random agent."""

import crafter
import numpy as np

env = crafter.Env(seed=0)
env.reset()
rng = np.random.default_rng(0)

total_reward = 0.0
for step in range(200):
    action = int(rng.integers(len(env.action_names)))
    _, reward, done, info = env.step(action)
    total_reward += reward
    if done:
        break

unlocked = [name for name, count in info["achievements"].items() if count > 0]
print(f"steps: {step + 1}, reward: {total_reward:.1f}")
print(f"achievements unlocked: {unlocked}")
