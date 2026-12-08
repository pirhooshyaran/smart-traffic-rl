"""Use the real entry points with learning disabled throughout the integration fixtures."""
import json
from pathlib import Path

import numpy as np
import pygame
import pytest

from run import main
from training.checkpoint_manager import load
from utils.logger import read_rows


def fixture_args(root):
    return ["--epochs", "1", "--episodes-per-epoch", "1", "--max-steps", "9",
            "--eval-episodes", "1", "--replay-size", "24", "--batch-size", "4",
            "--warmup-steps", "10000", "--output-dir", str(root)]


def test_resume_and_all_reports_without_learning(tmp_path, cpu):
    shared = fixture_args(tmp_path / "logs")
    source = main(["train", "--no-render"] + shared + ["--checkpoint-dir", str(tmp_path / "models")])
    checkpoint = Path(json.loads((source / "run.json").read_text())["checkpoints"]) / "latest.pt"
    original = checkpoint.read_bytes()
    resumed = main(["train", "--resume", str(checkpoint), "--epochs", "2"])
    full = main(["train"] + shared + ["--epochs", "2"])
    assert checkpoint.read_bytes() == original
    for name in ("training_metrics.csv", "epoch_metrics.csv", "evaluation_metrics.csv"):
        assert read_rows(full / name) == read_rows(resumed / name)
    ck2 = Path(json.loads((resumed / "run.json").read_text())["checkpoints"]) / "latest.pt"
    one, two = load(checkpoint), load(ck2)
    assert one["updates"] == two["updates"] == 0
    assert all(cpu.equal(one["online"][k], two["online"][k]) for k in one["online"])
    # Two nine-tick episodes, each with two decisions at four lights.
    assert two["steps"] == 18 and two["decisions"] == 4
    assert two["replay"]["size"] == 16
    assert two["replay"]["arrays"]["duration"].tolist() == ([5]*4 + [4]*4)*2
    assert all(int(r["seed"]) >= 2**31 for r in read_rows(full / "training_metrics.csv"))
    assert all(int(r["seed"]) < 2**31 for r in read_rows(full / "evaluation_metrics.csv"))
    png = tmp_path / "dashboard.png"
    main(["dashboard", "--run-dir", str(full), "--save", str(png)])
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    paired = ["--episodes", "2", "--scenario", "dynamic", "--seed", "90", "--output-dir", str(tmp_path)]
    ev = main(["evaluate", "--checkpoint", str(ck2)] + paired)
    comp = main(["compare", "--checkpoint", str(checkpoint), str(ck2)] + paired)
    rows = read_rows(comp / "evaluation_metrics.csv")
    assert len(rows) == 10 and (comp / "comparison.png").stat().st_size > 1024
    assert [r for r in rows if r["controller"] == "DQN E2"] == read_rows(ev / "evaluation_metrics.csv")
    with pytest.raises(SystemExit):
        main(["train", "--resume", str(checkpoint), "--epochs", "1"])


def test_windows_and_keyboard_controls(tmp_path, cpu, monkeypatch):
    from visualization.pygame_renderer import Viewer
    seen = []

    def record_and_post(self, frame, status, *args, **kwargs):
        draw(self, frame, status, *args, **kwargs)
        if self.mode == "Live training":
            return
        seen.append((frame["scenario"], status["seed"], status["status"]))
        # Real SDL events flow through the application's normal event handler.
        keys = [pygame.K_SPACE, pygame.K_n, pygame.K_RIGHTBRACKET, pygame.K_r,
                pygame.K_c, pygame.K_PLUS, pygame.K_MINUS, pygame.K_SPACE, pygame.K_ESCAPE]
        key = keys[min(len(seen) - 1, len(keys) - 1)]
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    draw = Viewer.draw
    monkeypatch.setattr(Viewer, "draw", record_and_post)
    main(["simulate", "--render", "--max-steps", "12", "--fps", "200", "--seed", "15"])
    assert ("horizontal", 16, "Paused") in seen
    seen.clear()
    run = main(["train", "--render", "--simulation-speed", "64"] + fixture_args(tmp_path))
    ckpt = run / "checkpoints" / "latest.pt"
    original = ckpt.read_bytes()
    main(["playback", "--checkpoint", str(ckpt), "--seed", "15", "--fps", "200"])
    assert ("horizontal", 16, "Paused") in seen and ckpt.read_bytes() == original


def test_gym_render_and_dashboard_control(cfg, tmp_path, monkeypatch):
    from environment.traffic_env import TrafficNetworkEnv
    from visualization.dashboard import show_dashboard
    from utils.logger import append_rows
    env = TrafficNetworkEnv(cfg, render_mode="human")
    env.reset(seed=8)
    env.step(0)
    env.close()
    append_rows(tmp_path / "training_metrics.csv", [dict(
        episode=1, episode_reward=-7, average_waiting_time=1, average_queue_length=.2,
        vehicles_exited=3, epsilon=.5)])
    seen = []
    def exit_event():
        seen.append(True)
        return [pygame.event.Event(pygame.QUIT)]
    monkeypatch.setattr(pygame.event, "get", exit_event)
    show_dashboard(tmp_path, 2)
    assert seen


def test_empty_dashboard_and_invalid_report(tmp_path):
    for argv in (["dashboard", "--output-dir", str(tmp_path)],
                 ["simulate", "--scenario", "invalid"], ["compare", "--episodes", "0"]):
        with pytest.raises(SystemExit):
            main(argv)


def test_standalone_simulation_uses_cli_overrides():
    stats = main(["simulate", "--no-render", "--set", "max_steps=6", "--max-steps", "125"])
    assert stats["steps"] == 125 and stats["vehicles_exited"] > 0


def test_live_pause_reset_speed_render_and_chart(tmp_path, cpu, monkeypatch):
    from visualization.pygame_renderer import Viewer
    frames = []
    next_key = [0]
    # Only send a new key after the preceding action is visible on a subsequent frame.
    actions = [
        (lambda state, visible, chart: state.get("step", 0) >= 1, pygame.K_SPACE),
        (lambda state, visible, chart: state["status"] == "Paused", pygame.K_d),
        (lambda state, visible, chart: chart is not None, pygame.K_r),
        (lambda state, visible, chart: chart is not None, pygame.K_PLUS),
        (lambda state, visible, chart: state["speed"] == "2x", pygame.K_d),
        (lambda state, visible, chart: chart is None, pygame.K_SPACE),
        (lambda state, visible, chart: state.get("episode", 0) >= 2, pygame.K_v),
        (lambda state, visible, chart: not visible, pygame.K_ESCAPE),
    ]
    draw = Viewer.draw

    def observe_frame(self, frame, state, controls, previous, fraction, visible, chart):
        draw(self, frame, state, controls, previous, fraction, visible, chart)
        frames.append(state["status"])
        index = next_key[0]
        if index < len(actions):
            condition, key = actions[index]
            if condition(state, visible, chart):
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
                next_key[0] += 1
        if len(frames) > 500:
            raise AssertionError("Live control did not take effect at index %s" % next_key[0])
    monkeypatch.setattr(Viewer, "draw", observe_frame)
    run = main(["train", "--render"] + fixture_args(tmp_path) +
               ["--episodes-per-epoch", "10", "--max-steps", "100", "--fps", "120"])
    assert next_key[0] == len(actions) and "Paused" in frames
    rows = read_rows(run / "training_metrics.csv")
    assert rows[0]["reset_early"] == "1"
