import time

import numpy as np
import pygame

from environment.traffic_env import TrafficNetworkEnv
from run import main
from training import trainer
from training.checkpoint_manager import load, inference_model
from utils.logger import read_rows
from visualization.panel import PanelWindow


def test_panel_opens_with_cars_and_never_trains_on_its_own(tmp_path, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("A training agent was created before clicking Train")
    monkeypatch.setattr(trainer, "DQNAgent", never)
    seen = []
    draw = PanelWindow.draw

    def inspect(self, p):
        draw(self, p)
        seen.append(p.frame["metrics"]["steps"])
        assert p.preview_model is None and p.completed == 0 and not p.busy
        assert p.frame["cars"] and not p.rewards and not p.waits
        assert p.worker.run_dir is None
        if seen[-1] > seen[0]:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        assert len(seen) < 800
    monkeypatch.setattr(PanelWindow, "draw", inspect)
    assert main(["panel", "--pygame", "--output-dir", str(tmp_path)]) is None
    assert not list(tmp_path.iterdir())


def test_mouse_driven_batches_continue_one_session(tmp_path, monkeypatch, cpu):
    # Exercise the real optimizer, while freezing weight changes for the test.
    actual_agent = trainer.DQNAgent
    agents = []

    def fixture_agent(cfg):
        agent = actual_agent(cfg)
        for group in agent.optimizer.param_groups:
            group["lr"] = 0.
        agents.append(agent)
        return agent

    monkeypatch.setattr(trainer, "DQNAgent", fixture_agent)
    start = time.monotonic()
    phase = ["initial"]
    observed = {}
    draw = PanelWindow.draw
    replay_model = []
    metrics_before = {}
    def click(window, rect):
        scale, (ox, oy) = window.viewport()
        x, y = rect.center
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                            pos=(int(x * scale + ox), int(y * scale + oy))))
    def key(code, char):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=code, unicode=char, mod=0))

    def drive(window, p):
        draw(window, p)
        assert time.monotonic() - start < 30, (phase, p.error)
        assert not p.error
        if phase[0] == "initial":
            assert len(agents) == 0
            click(window, window.plus)
            click(window, window.minus)  # Back to one.
            click(window, window.train)
            click(window, window.train)  # Duplicate clicks during a batch are ignored.
            phase[0] = "first"
        elif phase[0] == "first":
            if p.has_training_frame:
                observed["training"] = True
                assert p.stops and "reward" in p.progress
            if not p.busy and p.completed == 1:
                assert p.preview_model is not None and len(p.rewards) == 1
                replay_model.append(p.preview_model)
                metrics_before.update(steps=agents[0].steps, updates=agents[0].updates,
                                      tick=p.frame["metrics"]["steps"])
                phase[0] = "watch"
        elif phase[0] == "watch":
            assert p.preview_model is replay_model[0] and not p.preview_model.training
            assert agents[0].steps == metrics_before["steps"]
            assert agents[0].updates == metrics_before["updates"]
            if p.frame["metrics"]["steps"] > metrics_before["tick"]:
                click(window, window.field)
                key(pygame.K_0, "0")
                click(window, window.train)
                phase[0] = "invalid"
        elif phase[0] == "invalid":
            assert p.completed == 1 and not p.busy
            click(window, window.field)
            key(pygame.K_2, "2")
            click(window, window.train)
            phase[0] = "second"
        elif phase[0] == "second" and not p.busy and p.completed == 3:
            assert p.preview_model is not replay_model[0]
            assert all(not v.requires_grad for v in p.preview_model.parameters())
            assert [n for n, _ in p.rewards] == [1, 2, 3]
            assert [n for n, _ in p.waits] == [1, 2, 3]
            assert p.fixed_wait is not None and p.state_label() == "Trained DQN preview"
            observed["waits"] = list(p.waits)
            observed["fixed"] = p.fixed_wait
            observed["preview"] = p.frame
            phase[0] = "done"
            pygame.event.post(pygame.event.Event(pygame.QUIT))
    monkeypatch.setattr(PanelWindow, "draw", drive)
    run = main(["panel", "--pygame", "--output-dir", str(tmp_path), "--max-steps", "40", "--set", "algorithm=joint",
                "--set", "episodes_per_epoch=1", "--set", "eval_episodes=2",
                "--set", "learn_every=1", "--set", "warmup_steps=2", "--set", "batch_size=2",
                "--set", "replay_size=256", "--simulation-speed", "48", "--fps", "100"])
    assert len(agents) == 1 and phase == ["done"] and observed["training"]
    assert len(list(tmp_path.iterdir())) == 1
    assert len(read_rows(run / "epoch_metrics.csv")) == 3
    assert len(read_rows(run / "training_metrics.csv")) == 3
    baseline = read_rows(run / "panel_fixed_time.csv")
    assert [int(r["seed"]) for r in baseline] == [100, 101]
    assert observed["fixed"] == np.mean([float(r["average_waiting_time"]) for r in baseline])
    evaluation = read_rows(run / "evaluation_metrics.csv")
    for ep, chart_wait in observed["waits"]:
        rows = [r for r in evaluation if int(r["epoch"]) == ep and r["scenario"] == "balanced"]
        assert [int(r["seed"]) for r in rows] == [100, 101]
        assert chart_wait == np.mean([float(r["average_waiting_time"]) for r in rows])
    first = load(run / "checkpoints" / "dqn_epoch_001.pt")
    last = load(run / "checkpoints" / "latest.pt")
    assert first["updates"] > 0 and last["updates"] > first["updates"]
    assert first["steps"] == 40 and last["steps"] == last["replay"]["size"] == 120
    assert cpu.equal(first["online"]["0.weight"], last["online"]["0.weight"])
    assert last["optimizer"]["state"][0]["step"].item() == last["updates"]
    assert last["epsilon"] < first["epsilon"]
    # Verify the panel preview is generated by the final saved policy on its held-out seed.
    from agent.dqn_agent import greedy
    env = TrafficNetworkEnv(last["config"])
    obs, _ = env.reset(seed=100, options={"scenario": "balanced"})
    model = inference_model(last)
    for _ in range(observed["preview"]["metrics"]["steps"]):
        obs, _, _, _, _ = env.step(greedy(model, obs))
    assert env.network.snapshot() == observed["preview"]
    env.close()


def test_custom_epoch_count_and_close_while_training(tmp_path, monkeypatch):
    draw = PanelWindow.draw
    submitted = []
    started = time.monotonic()

    def drive(self, p):
        draw(self, p)
        assert time.monotonic() - started < 15
        if not submitted:
            scale, (ox, oy) = self.viewport()
            x, y = self.field.center
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                                 pos=(int(x*scale + ox), int(y*scale + oy))))
            for key, char in [(pygame.K_1, "1"), (pygame.K_2, "2"), (pygame.K_RETURN, "\r")]:
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, unicode=char, mod=0))
            submitted.append(True)
        elif p.has_training_frame:
            assert p.target == 12 and p.completed == 0 and p.busy
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(PanelWindow, "draw", drive)
    run = main(["panel", "--pygame", "--output-dir", str(tmp_path), "--max-steps", "20",
                "--set", "warmup_steps=100000", "--set", "eval_episodes=1"])
    assert run.is_dir()
    assert not (run / "checkpoints" / "latest.pt").exists()
