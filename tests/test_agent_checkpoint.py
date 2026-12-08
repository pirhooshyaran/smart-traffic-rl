import numpy as np
import pytest

from agent.dqn_agent import DQNAgent, greedy
from agent.replay_buffer import ReplayBuffer
from agent.q_network import QNetwork
from training.checkpoint_manager import inference_model, load, restore, save


def transition(buffer, i):
    state = np.full(56, i / 10., np.float32)
    buffer.add(state, i % 16, -float(i), state + .01, bool(i % 2))


def test_dqn_stays_on_cpu_with_another_default_device(cpu):
    # Exercise a non-CPU default on machines with or without a physical GPU.
    with cpu.device("meta"):
        model = QNetwork()
        assert all(p.device.type == "cpu" for p in model.parameters())
        values = model(cpu.from_numpy(np.zeros(56, dtype=np.float32)))
    assert values.shape == (16,) and values.device.type == "cpu"


def test_resize_preserves_newest():
    original = ReplayBuffer(5)
    for i in range(9):
        transition(original, i)
    for size, expected in ((3, [6, 7, 8]), (7, [4, 5, 6, 7, 8])):
        other = ReplayBuffer(size)
        other.restore(original.state_dict())
        np.testing.assert_array_equal(other.arrays["actions"][:other.size], expected)


def test_update_and_checkpoint_without_changing_weights(cfg, cpu, tmp_path):
    # Zero optimizer rate exercises gradients and Adam state without fitting a model.
    cfg.update(algorithm="joint", warmup_steps=1, learn_every=1, target_interval=1)
    agent = DQNAgent(cfg)
    for i in range(8):
        transition(agent.buffer, i)
    agent.steps = 8
    agent.optimizer.param_groups[0]["lr"] = 0.
    initial = {k: v.clone() for k, v in agent.online.state_dict().items()}
    loss = agent.learn_if_due()
    assert loss is not None and np.isfinite(loss)
    for key, v in agent.online.state_dict().items():
        assert cpu.equal(initial[key], v)
        assert cpu.equal(agent.target.state_dict()[key], v)
    assert any(p.grad.abs().sum().item() > 0 for p in agent.online.parameters())
    rng = np.random.default_rng(18)
    agent.optimizer.param_groups[0]["lr"] = cfg["learning_rate"]
    path = save(tmp_path, 2, cfg, agent, rng, 6)
    assert path.read_bytes() == (tmp_path / "latest.pt").read_bytes()
    raw = cpu.load(path, map_location="cpu", weights_only=True)
    assert all(cpu.is_tensor(a) for a in raw["replay"]["arrays"].values())
    data = load(path)
    fitted = inference_model(data)
    obs = agent.buffer.arrays["states"][0]
    assert fitted(cpu.from_numpy(np.stack([obs, obs]))).shape == (2, 16)
    assert greedy(fitted, obs) == greedy(agent.online, obs)
    candidate = DQNAgent(cfg)
    next_rng = np.random.default_rng()
    restore(data, candidate, next_rng)
    assert candidate.steps == agent.steps and candidate.updates == 1
    assert candidate.epsilon == data["epsilon"]
    assert rng.random() == next_rng.random()
    assert candidate.rng.random() == agent.rng.random()
    for key, tensor in agent.optimizer.state_dict()["state"][0].items():
        assert cpu.equal(tensor, candidate.optimizer.state_dict()["state"][0][key])
    np.testing.assert_array_equal(candidate.buffer.sample(4, candidate.rng)["states"],
                                  agent.buffer.sample(4, agent.rng)["states"])


@pytest.mark.parametrize("invalid", [None, [], {}, {"config": {}, "epoch": 1}])
def test_reject_incomplete_checkpoint(tmp_path, cpu, invalid):
    path = tmp_path / "incomplete.pt"
    cpu.save(invalid, path)
    with pytest.raises(ValueError, match="Unsupported traffic-DQN checkpoint"):
        load(path)
