"""Interactive simulation and playback plus reproducible evaluation reports."""
import json
from pathlib import Path

import numpy as np

from environment.network import Network
from evaluation.baselines import baseline_action, decode
from utils.config_loader import SEED_SPLIT, scenario_names
from utils.logger import append_rows, new_directory, write_json


def selection(cfg, scenario, seed):
    return dict(scenario_index=scenario_names(cfg).index(scenario), seed=seed, model_index=0)


def simulate(cfg, scenario, seed, policy, render):
    names = scenario_names(cfg)

    def factory(choice):
        name = names[choice["scenario_index"] % len(names)]
        net = Network(cfg, choice["seed"], name)
        rng = np.random.default_rng([choice["seed"], 13])

        def step():
            net.advance(decode(baseline_action(policy, net, rng)))

        return net, step, policy, lambda: None

    choice = selection(cfg, scenario, seed)
    if render:
        from visualization.pygame_renderer import run_screen
        result = run_screen(cfg, factory, choice, "Traffic simulation")
    else:
        net, step, _, _ = factory(choice)
        for _ in range(cfg["max_steps"]):
            step()
        result = net.metrics()
    print(json.dumps(result, indent=2))
    return result


def playback(cfg, path, scenario, seed):
    from agent.policy import PolicyClock
    from environment.traffic_env import TrafficNetworkEnv
    from training.checkpoint_manager import inference_model, load, sibling_checkpoints
    from visualization.pygame_renderer import run_screen
    paths = [Path(path)]
    paths.extend(p for p in sibling_checkpoints(path) if p.resolve() != Path(path).resolve())
    names = scenario_names(cfg)

    def factory(choice):
        src = paths[choice["model_index"] % len(paths)]
        data = load(src)
        model = inference_model(data)
        clock = PolicyClock(model)
        env = TrafficNetworkEnv(cfg)
        obs, _ = env.reset(seed=choice["seed"], options={"scenario": names[choice["scenario_index"] % len(names)]})

        def step():
            nonlocal obs
            obs, _, _, _, _ = env.step(clock.step(env.network))

        return env.network, step, "DQN epoch %d" % data["epoch"], env.close

    return run_screen(cfg, factory, selection(cfg, scenario, seed), "Checkpoint playback")


def report(cfg, paths, scenarios, count, seed, compare):
    from evaluation.evaluator import SCORES, evaluate, summary
    from training.checkpoint_manager import inference_model, load
    from visualization.dashboard import save_comparison
    if seed < 0 or count < 1 or seed + count > SEED_SPLIT:
        raise ValueError("Evaluation seeds must be in [0, 2**31) and episodes positive.")
    rows = []
    if compare:
        for label in ("random", "fixed", "queue"):
            rows.extend(evaluate(cfg, label, scenarios, count, seed, label))
    for i, path in enumerate(paths):
        data = load(path)
        model = inference_model(data)
        label = "DQN E%d" % data["epoch"]
        if any(row["controller"] == label for row in rows):
            label += " (%d)" % (i + 1)
        rows.extend(evaluate(cfg, model, scenarios, count, seed, label, data["epoch"], str(path)))
    run = new_directory(cfg["output_dir"], "compare" if compare else "evaluate")
    write_json(run / "config.json", cfg)
    write_json(run / "run.json", {"scenarios": list(scenarios), "first_seed": seed,
                                  "episodes_per_scenario": count, "checkpoints": [str(p) for p in paths]})
    append_rows(run / "evaluation_metrics.csv", rows)
    table = summary(rows)
    append_rows(run / "summary.csv", table)
    if compare:
        save_comparison(table, run / "comparison.png")
    print("Controller       Wait/veh   Avg queue   Peak queue*   Exited*    Total wait*   Switches*")
    for row in table:
        print("{:<14} {:>9.2f} {:>11.2f} {:>12.2f} {:>9.2f} {:>14.2f} {:>11.2f}".format(
            row["controller"], *(row[k] for k in SCORES)))
    print("* Mean of per-episode values. Output:", run)
    return run
