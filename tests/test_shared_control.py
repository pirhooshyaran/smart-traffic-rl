"""Deterministic checks for local control. No fitting or parameter updates."""
import numpy as np
import pytest
import torch

from agent.dqn_agent import DQNAgent, double_value
from agent.policy import PolicyClock
from environment.local_control import local_reward, local_states, requests
from environment.network import Network
from environment.traffic_env import TrafficNetworkEnv
from evaluation.actions import distribution
from evaluation.baselines import decode
from evaluation.evaluator import evaluate
from training import checkpoint_manager as cp
from training.trainer import episode
from visualization.web.session import initial, movie


def test_phase_relative_state_and_clearance(cfg):
    net = Network(cfg, 7, "balanced")
    net.queues[0] = [5, 4, 2, 1]
    net.queues[1] = [2, 1, 5, 4]
    net.lights[1].phase = 1
    net.lights[1].state = "GREEN_EW"
    x = local_states(net)
    assert x.shape == (4, 12)
    np.testing.assert_allclose(x[0], x[1])
    assert x[0, 0] > x[0, 4] > 0 and np.all(x[2, :8] == 0)
    assert decode(requests(net, [0, 0, 1, 1])) == (0, 1, 1, 1)
    net.lights[0].state = "ALL_RED"
    assert decode(requests(net, [0]*4))[0] == 1
    assert local_states(net)[0, 10] == 1


def test_reward_backlog_and_discounted_replay(cfg, cpu):
    cfg.update(max_steps=7, gamma=.9, warmup_steps=9999)
    env = TrafficNetworkEnv(cfg)
    agent = DQNAgent(cfg)
    agent.choose_local = lambda _: np.zeros(4, dtype=int)
    row, losses = episode(env, agent, 1, 1, 14, "balanced", None, None)
    assert not losses and agent.updates == 0 and agent.decisions == 2
    assert agent.buffer.size == 8
    arr = agent.buffer.arrays
    assert arr["duration"][:8].tolist() == [5]*4 + [2]*4
    assert not arr["terminal"][:8].any()
    net = Network(cfg, 14, "balanced")
    totals = np.zeros((2, 4))
    for t in range(7):
        net.advance([0]*4)
        totals[t//5] -= (.9 ** (t % 5)) * net.queues.sum(axis=1) / (4*cfg["queue_scale"]*5)
    np.testing.assert_allclose(arr["rewards"][:8], totals.ravel(), atol=1e-7)
    assert row["episode_reward"] == -net.total_wait
    net.generator.sample = lambda tick: [8, 0, 0, 0, 0, 0, 0, 0]
    net.advance([0]*4)
    assert net.metrics()["pending"] >= 7
    assert -local_reward(net)[0] >= 7 / (4*cfg["queue_scale"]*5) - 1e-7


def test_double_target_uses_online_choice_and_target_value():
    online = lambda x: torch.tensor([[8., 1.], [2., 6.]])
    target = lambda x: torch.tensor([[3., 99.], [77., 4.]])
    assert double_value(online, target, None).tolist() == [3., 4.]


def test_td_loss_without_optimizer_step(cfg, cpu, monkeypatch):
    # Intercept step and inspect the actual loss and gradients on a synthetic minibatch.
    cfg.update(batch_size=2, gamma=.5, warmup_steps=1, learn_every=1)
    agent = DQNAgent(cfg)
    with torch.no_grad():
        for model in (agent.online, agent.target):
            for p in model.parameters():
                p.zero_()
        agent.online[-1].bias.copy_(torch.tensor([0., 1.]))
        agent.target[-1].bias.copy_(torch.tensor([99., 4.]))
    x = np.zeros(12, dtype=np.float32)
    agent.buffer.add(x, 0, 0., x, False, 2)
    agent.buffer.add(x, 0, 0., x, True, 1)
    agent.steps = 10
    original = [p.detach().clone() for p in agent.online.parameters()]
    monkeypatch.setattr(agent.optimizer, "step", lambda: None)
    # Targets are .5**2 * 4 and 0. Huber losses are .5 and 0.
    assert agent.learn_if_due() == pytest.approx(.25)
    assert agent.online[-1].bias.grad.abs().sum() > 0
    assert all(torch.equal(a, b) for a, b in zip(original, agent.online.parameters()))


def test_evaluation_and_movie_share_clock_and_metrics(cfg):
    cfg.update(max_steps=83)
    model = initial(cfg)
    net = Network(cfg, 101, "horizontal")
    clock = PolicyClock(model)
    actions = []
    for t in range(83):
        action = clock.step(net)
        assert clock.decided == (t % 5 == 0)
        if t % 5:
            assert action == actions[-1]
        actions.append(action)
        net.advance(decode(action))
    frames = movie(cfg, model, "horizontal", 101)
    rows = evaluate(cfg, model, ["horizontal"], 1, 101, "model")
    r = rows[0]
    assert frames[-1]["metrics"] == net.metrics()
    for k in ("total_waiting_time", "phase_changes", "vehicles_exited", "pending"):
        assert r[k] == net.metrics()[k]
    d = distribution(rows)
    assert d["total"] == 17 and d["counts"] == np.bincount(actions[::5], minlength=16).tolist()
    for i, light in enumerate(d["lights"]):
        for axis in ("ns", "ew"):
            assert light["green_"+axis] == sum(f["signals"][i] == "GREEN_"+axis.upper() for f in frames[1:])


def test_joint_checkpoint_with_implicit_controller(cfg, tmp_path, cpu):
    cfg.update(algorithm="joint")
    agent = DQNAgent(cfg)
    path = cp.save(tmp_path, 1, cfg, agent, np.random.default_rng(1), 0)
    payload = cp.load(path)
    payload["extra_metadata"] = "ignored"
    del payload["config"]["algorithm"], payload["decisions"]
    torch.save(payload, path)
    restored = cp.load(path)
    assert restored["config"]["algorithm"] == "joint"
    model = cp.inference_model(restored)
    assert not model.local and PolicyClock(model).interval == 1
    cp.restore(restored, DQNAgent(cfg), np.random.default_rng(2))
    stats = evaluate(cfg, model, ["balanced"], 1, 100, "joint")[0]
    assert stats["decisions"] == cfg["max_steps"]
    with pytest.raises(ValueError, match="new run"):
        cp.restore(restored, DQNAgent(dict(cfg, algorithm="shared_double")), np.random.default_rng(2))


def test_matched_balanced_medium_baselines():
    from utils.config_loader import ROOT, load_config
    from visualization.web.session import DEMAND, summarize
    cfg = load_config(ROOT / "configs/busy_live.yaml")
    assert cfg["algorithm"] == "shared_double" and cfg["panel_demand"] == "Medium"
    cfg["rates"] = {k: [x * DEMAND["Medium"] for x in v] for k, v in cfg["rates"].items()}
    for key, exited, reward in (("fixed", 524.6, -11888.8), ("queue", 539.2, -7194.4)):
        r = summarize(evaluate(cfg, key, ["balanced"], 5, 100, key))
        assert r["exited"] == pytest.approx(exited)
        assert r["reward"] == pytest.approx(reward)


def test_constant_direction_diagnostic_and_forced_green(cfg):
    from agent.q_network import build
    model = build(dict(cfg, algorithm="joint"))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    stats = distribution(evaluate(cfg, model, ["balanced"], 2, 100, "constant"))
    assert stats["counts"][0] == stats["total"] == 2 * cfg["max_steps"]
    assert all(light["ns"] == stats["total"] and light["green_ew"] > 0
               for light in stats["lights"])
