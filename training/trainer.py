"""Training runs on CPU. The headless and interactive entry points share this loop."""
from pathlib import Path

import numpy as np
import torch

from agent.dqn_agent import DQNAgent
from environment.traffic_env import TrafficNetworkEnv
from evaluation.evaluator import evaluate
from evaluation.actions import empty_fields
from environment.local_control import DECISION_TICKS, local_reward, local_states, requests
from training import checkpoint_manager as checkpoints
from utils.config_loader import SEED_SPLIT, scenario_names
from utils.logger import append_rows, new_directory, read_rows, write_json


class StopTraining(Exception):
    pass


def run_training(cfg, resume=None, live=None, batches=None, observer=None):
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(cfg["seed"])
    traffic_rng = np.random.default_rng([cfg["seed"], 927])
    agent = DQNAgent(cfg)
    completed = number = 0
    if resume:
        data = checkpoints.load(resume)
        completed = data["epoch"]
        number = data["episodes"]
        source = (Path(resume).resolve().parent / data.get("log_location", "..")).resolve()
        if cfg["epochs"] <= completed:
            raise ValueError("--epochs must exceed the saved epoch (%d)." % completed)
        checkpoints.restore(data, agent, traffic_rng)
        del data
    run = new_directory(cfg["output_dir"], "train")
    store = (Path(cfg["checkpoint_dir"]).resolve() / run.name / "checkpoints"
             if cfg["checkpoint_dir"] else run / "checkpoints")
    write_json(run / "config.json", cfg)
    write_json(run / "run.json", {"resume": str(Path(resume).resolve()) if resume else None,
                                  "starting_epoch": completed + 1, "checkpoints": str(store)})
    if resume:
        for name in ("training_metrics.csv", "loss_metrics.csv", "evaluation_metrics.csv", "epoch_metrics.csv"):
            prior = [r for r in read_rows(source / name) if int(r["epoch"]) <= completed]
            if name == "evaluation_metrics.csv":
                # Fill missing action statistics before appending rows to the same CSV.
                for row in prior:
                    for key in empty_fields():
                        row.setdefault(key, "")
            append_rows(run / name, prior)
    print("Run directory:", run, flush=True)
    print("Checkpoint directory:", store, flush=True)
    if live:
        live.run_dir = run
    env = TrafficNetworkEnv(cfg)
    names = list(cfg["training_mix"])
    weights = np.asarray([cfg["training_mix"][s] for s in names], dtype=float)
    weights /= weights.sum()
    last_reward = None
    try:
        if batches is None:
            schedule = ((e, cfg["epochs"]) for e in range(completed + 1, cfg["epochs"] + 1))
        else:
            schedule = batches.epochs(completed)
        for epoch, target_epoch in schedule:
            metrics = []
            for _ in range(cfg["episodes_per_epoch"]):
                number += 1
                scenario = str(traffic_rng.choice(names, p=weights))
                seed = int(traffic_rng.integers(SEED_SPLIT, 2 ** 32))
                row, losses = episode(env, agent, epoch, number, seed, scenario, live, last_reward)
                last_reward = row["episode_reward"]
                metrics.append(row)
                append_rows(run / "training_metrics.csv", [row])
                append_rows(run / "loss_metrics.csv", losses)
                if observer is not None:
                    observer.episode_done(row)
                if batches is not None:
                    batches.episode_done(row)
            archive = epoch % cfg["checkpoint_interval"] == 0 or epoch == target_epoch
            name = "dqn_epoch_%03d.pt" % epoch if archive else ""
            agent.online.eval()
            rows = evaluate(cfg, agent.online, scenario_names(cfg), cfg["eval_episodes"],
                            cfg["eval_seed"], "DQN", epoch, name,
                            stop=live.poll_evaluation if live else None)
            agent.online.train()
            append_rows(run / "evaluation_metrics.csv", rows)
            epoch_row = {"epoch": epoch, "global_step": agent.steps}
            for key in ("episode_reward", "average_waiting_time", "average_queue_length", "vehicles_exited"):
                epoch_row[key] = float(np.mean([r[key] for r in metrics]))
            append_rows(run / "epoch_metrics.csv", [epoch_row])
            if archive:
                saved = checkpoints.save(store, epoch, cfg, agent, traffic_rng, number, run)
                if observer is not None:
                    observer.saved(epoch, saved, agent.online, rows)
            if batches is not None:
                batches.epoch_done(epoch, target_epoch, rows, agent.online)
            print("Epoch %d/%d | mean reward %.1f | epsilon %.3f" %
                  (epoch, target_epoch, epoch_row["episode_reward"], agent.epsilon), flush=True)
    except StopTraining:
        print("Stopped. Completed checkpoint files are available in the run directory.", flush=True)
    finally:
        env.close()
    return run


def episode(env, agent, epoch, number, seed, scenario, live, last_reward):
    obs, info = env.reset(seed=seed, options={"scenario": scenario})
    reward_sum = 0.0
    losses = []
    reset_early = False
    local = agent.online.local
    interval = DECISION_TICKS if local else 1
    terminal = truncated = False
    while not (terminal or truncated or reset_early):
        if local:
            states = local_states(env.network)
            choices = agent.choose_local(states)
            action = requests(env.network, choices)
            returns = np.zeros(4, dtype=np.float32)
        else:
            action = agent.act(obs)
        duration = 0
        for _ in range(interval):
            if live and live.before_tick():
                reset_early = True
                break
            next_obs, reward, terminal, truncated, info = env.step(action)
            if local:
                returns += agent.cfg["gamma"] ** duration * local_reward(env.network)
            duration += 1
            agent.steps += 1
            reward_sum += reward
            if live:
                live.publish(env.network, {"epoch": epoch, "episode": number, "step": agent.steps,
                                           "epsilon": round(agent.epsilon, 3), "reward": reward_sum,
                                           "last reward": last_reward})
            if terminal or truncated:
                break
        if not duration:
            break
        agent.decisions += 1
        if local:
            following = local_states(env.network)
            for i in range(4):
                agent.buffer.add(states[i], choices[i], returns[i], following[i], terminal, duration)
        else:
            agent.buffer.add(obs, action, reward, next_obs, terminal)
        loss = agent.learn_if_due()
        if loss is not None:
            losses.append(dict(epoch=epoch, global_step=agent.steps, loss=loss))
        obs = next_obs
    row = dict(epoch=epoch, episode=number, global_step=agent.steps, scenario=scenario,
               seed=seed, episode_reward=reward_sum, epsilon=agent.epsilon,
               average_loss=float(np.mean([r["loss"] for r in losses])) if losses else "",
               reset_early=int(reset_early))
    row.update({k: v for k, v in info.items() if k != "stopped_penalty"})
    return row, losses
