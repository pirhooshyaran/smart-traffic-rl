"""Publish checkpoints atomically. The current epoch and latest use identical bytes."""
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from agent.q_network import build

# Identify resumable checkpoints by their contents. Extra metadata is harmless.
REQUIRED_FIELDS = frozenset({
    "epoch", "episodes", "config", "online", "target", "optimizer", "replay",
    "steps", "updates", "agent_rng", "traffic_rng", "torch_rng",
})


def load(path):
    # Accept NumPy replay arrays as well as tensors in the restricted loader.
    from numpy._core.multiarray import _reconstruct
    array_types = [(_reconstruct, "numpy.core.multiarray._reconstruct"),
                     np.ndarray, np.dtype, np.dtypes.Float32DType,
                     np.dtypes.Int64DType, np.dtypes.BoolDType]
    with torch.serialization.safe_globals(array_types):
        data = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not REQUIRED_FIELDS.issubset(data):
        raise ValueError("Unsupported traffic-DQN checkpoint.")
    if not isinstance(data["config"], dict):
        raise ValueError("Invalid checkpoint configuration.")
    algorithm = data["config"].setdefault("algorithm", "joint")
    if algorithm not in ("joint", "shared_double"):
        raise ValueError("Unsupported checkpoint controller.")
    return data


def inference_model(data):
    # Do not consume training randomness when creating a playback model.
    with torch.random.fork_rng(devices=[]):
        model = build(data["config"])
    model.load_state_dict(data["online"])
    return model.eval()


def save(folder, epoch, cfg, agent, traffic_rng, episodes, run_dir=None):
    folder.mkdir(parents=True, exist_ok=True)
    name = folder / ("dqn_epoch_%03d.pt" % epoch)
    replay = agent.buffer.state_dict()
    replay["arrays"] = {k: torch.from_numpy(v) for k, v in replay["arrays"].items()}
    payload = {"epoch": epoch, "config": cfg, "episodes": episodes,
               "online": agent.online.state_dict(), "target": agent.target.state_dict(),
               "optimizer": agent.optimizer.state_dict(), "epsilon": agent.epsilon,
               "decisions": agent.decisions, "steps": agent.steps, "updates": agent.updates, "replay": replay,
               "agent_rng": agent.rng.bit_generator.state, "traffic_rng": traffic_rng.bit_generator.state,
               "torch_rng": torch.get_rng_state()}
    if run_dir is not None:
        try:
            payload["log_location"] = os.path.relpath(str(run_dir), str(folder))
        except ValueError:  # Windows output and checkpoints may use different volumes.
            payload["log_location"] = str(run_dir)
    temp = folder / ".checkpoint.tmp"
    torch.save(payload, str(temp))
    os.replace(str(temp), str(name))
    try:
        os.link(str(name), str(temp))
    except OSError:
        shutil.copyfile(str(name), str(temp))
    os.replace(str(temp), str(folder / "latest.pt"))
    return name


def restore(data, agent, traffic_rng):
    if data["config"]["algorithm"] != agent.cfg["algorithm"]:
        raise ValueError("Start a new run to change controller type.")
    agent.decisions = data.get("decisions", 0)
    agent.online.load_state_dict(data["online"])
    agent.target.load_state_dict(data["target"])
    agent.optimizer.load_state_dict(data["optimizer"])
    for group in agent.optimizer.param_groups:
        group["lr"] = agent.cfg["learning_rate"]
    agent.buffer.restore(data["replay"])
    agent.rng.bit_generator.state = data["agent_rng"]
    traffic_rng.bit_generator.state = data["traffic_rng"]
    torch.set_rng_state(data["torch_rng"])
    agent.steps, agent.updates = data["steps"], data["updates"]


def sibling_checkpoints(path):
    paths = Path(path).parent.glob("dqn_epoch_*.pt")
    return sorted((p for p in paths if p.stem.rsplit("_", 1)[1].isdigit()),
                  key=lambda p: int(p.stem.rsplit("_", 1)[1]))
