"""Paired evaluation. Traffic, random actions, and training each own an RNG."""
import numpy as np

from environment.traffic_env import TrafficNetworkEnv
from evaluation.baselines import baseline_action
from evaluation.actions import ActionCounts
from utils.config_loader import SEED_SPLIT

SCORES = ("average_waiting_time", "average_queue_length", "max_queue_length",
          "vehicles_exited", "total_waiting_time", "phase_changes")


def evaluate(cfg, policy, scenarios, episodes, first_seed, label, epoch=0, checkpoint="",
             stop=None):
    if episodes < 1 or first_seed < 0 or first_seed + episodes > SEED_SPLIT:
        raise ValueError("Use positive evaluation counts and seeds below 2**31.")
    env = TrafficNetworkEnv(cfg)
    rows = []
    try:
        for scenario in scenarios:
            for seed in range(first_seed, first_seed + episodes):
                obs, _ = env.reset(seed=seed, options={"scenario": scenario})
                rng = np.random.default_rng([seed, 13])
                counts = ActionCounts()
                if not isinstance(policy, str):
                    from agent.policy import PolicyClock
                    clock = PolicyClock(policy)
                for _ in range(cfg["max_steps"]):
                    if stop is not None:
                        stop()
                    if isinstance(policy, str):
                        action = baseline_action(policy, env.network, rng)
                    else:
                        action = clock.step(env.network)
                    if isinstance(policy, str) or clock.decided:
                        counts.decision(env.network, action)
                    obs, _, _, done, info = env.step(action)
                    counts.tick(env.network)
                    if done:
                        break
                row = dict(controller=label, epoch=epoch, checkpoint=checkpoint,
                           scenario=scenario, seed=seed)
                row.update({k: info[k] for k in SCORES})
                row.update({k: info[k] for k in ("generated", "pending", "in_network", "steps")})
                row.update(counts.fields())
                rows.append(row)
    finally:
        env.close()
    return rows


def summary(rows):
    result = []
    for controller in dict.fromkeys(row["controller"] for row in rows):
        group = [row for row in rows if row["controller"] == controller]
        entry = {"controller": controller, "episodes": len(group)}
        for key in SCORES:
            entry[key] = float(np.mean([row[key] for row in group]))
        result.append(entry)
    return result
