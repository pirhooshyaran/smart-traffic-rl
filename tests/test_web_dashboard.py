"""Dashboard checks use temporary files and prohibit optimizer updates."""
from contextlib import closing
import threading
import time

import pytest

from training import checkpoint_manager as cp, trainer
from visualization.web.session import Session, summarize


def wait(predicate):
    deadline = time.monotonic() + 15
    while not predicate():
        assert time.monotonic() < deadline, "Dashboard worker timed out"
        time.sleep(.015)


@pytest.fixture
def app(cfg, tmp_path, monkeypatch):
    def forbid(*args):
        raise AssertionError("Dashboard tests must never take an optimizer step")
    monkeypatch.setattr(trainer.DQNAgent, "learn_if_due", lambda self: None)
    monkeypatch.setattr(trainer.torch.optim.Adam, "step", forbid)
    cfg.update(output_dir=str(tmp_path), episodes_per_epoch=1, max_steps=48, eval_episodes=2)
    with closing(Session(cfg)) as panel:
        yield panel


def test_start_and_paired_playback(app, tmp_path):
    assert app.epoch == 0 and not app.busy
    both = app.films("fixed", app.generation, 0)
    assert both["left"] == both["right"]
    assert both["right"][-1]["cars"]
    old = app.generation
    app.command("apply", dict(scenario="dynamic", demand="Rush", seed=27))
    assert app.films("queue", old, 0) is None
    both = app.films("queue", app.generation, 0)
    for a, b in zip(both["left"], both["right"]):
        assert a["metrics"]["steps"] == b["metrics"]["steps"]
        assert a["metrics"]["generated"] == b["metrics"]["generated"]
        assert a["metrics"]["stopped"] >= a["metrics"]["pending"]
    wait(lambda: len(app.scores) == 3)
    assert [r["seed"] for r in app.raw["fixed"]] == [27, 28]
    assert app.scores["fixed"] == summarize(app.raw["fixed"])
    assert not list(tmp_path.iterdir())


def test_incremental_resume_and_earlier_replay(app):
    app.command("train", dict(count=1, hidden_sizes=[24, 16]))
    wait(lambda: not app.busy)
    assert not app.error and app.epoch == 1
    first = app.paths[1]
    first_bytes = first.read_bytes()
    before = app.films("fixed", app.generation, 1)["right"]
    app.command("train", dict(count=2, learning_rate=.0002))
    wait(lambda: not app.busy)
    assert not app.error and app.epoch == 3
    assert first.read_bytes() == first_bytes
    last = app.paths[3]
    data = cp.load(last)
    assert data["steps"] == 144 and data["updates"] == 0
    assert data["optimizer"]["param_groups"][0]["lr"] == .0002
    assert data["config"]["hidden_sizes"] == [24, 16]
    assert [p["epoch"] for p in app.history] == [1, 2, 3]
    assert app.films("1", app.generation, 3)["left"] == before
    with pytest.raises(ValueError):
        app.command("train", dict(count=1, hidden_sizes=[32]))
    app.command("new", {})
    assert not app.paths and not app.history
    app.command("load", dict(path=str(last)))
    assert list(app.paths) == [1, 2, 3] and len(app.history) == 3
    assert app.films("1", app.generation, 3)["left"] == before


def test_pause_resume_stop_preserves_last_epoch(app, monkeypatch):
    gate = threading.Event()
    arrived = threading.Event()
    original = app.saved

    def after_save(*args):
        original(*args)
        arrived.set()
        gate.wait(5)
    monkeypatch.setattr(app, "saved", after_save)
    app.command("train", dict(count=3))
    assert arrived.wait(10)
    assert app.busy and app.epoch == 1 and "1" in app.scores
    app.command("pause", {})
    gate.set()
    assert app.state()["paused"]
    with pytest.raises(ValueError):
        app.command("train", dict(count=1))
    with app.lock:
        app.command("resume", {})
        app.command("stop", {})
    wait(lambda: not app.busy)
    assert app.epoch == 1 and len(app.history) == 1
    assert app.paths[1].is_file()


@pytest.mark.parametrize("count", [0, -1, 1.2, True])
def test_reject_bad_batch(app, count):
    with pytest.raises(ValueError):
        app.command("train", dict(count=count))
    assert not app.busy


def test_panel_command_serves_local_dashboard(tmp_path, monkeypatch):
    import json
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    from run import main
    from visualization.web import server

    urls = []
    monkeypatch.setattr(server.webbrowser, "open", urls.append)
    failures = []

    def launch():
        try:
            main(["panel", "--output-dir", str(tmp_path), "--max-steps", "24"])
        except Exception as exc:
            failures.append(exc)

    worker = threading.Thread(target=launch, daemon=True)
    worker.start()
    wait(lambda: urls or failures)
    assert not failures
    url = urls[0]
    origin = url.rsplit("/", 2)[0]
    assert origin.startswith("http://127.0.0.1:")

    def post(key, data, source=origin):
        return urlopen(Request(url + key, json.dumps(data).encode(), {
            "Content-Type": "application/json", "Origin": source}), timeout=10)

    try:
        with urlopen(url, timeout=10) as result:
            assert b"Synchronized playback" in result.read()
        with urlopen(url + "state", timeout=10) as result:
            state = json.load(result)
        assert state["epoch"] == 0 and not state["busy"]
        with post("films", dict(left="fixed", generation=state["generation"], epoch=0)) as result:
            frames = json.load(result)
            assert frames["left"] == frames["right"]
            assert len(frames["left"]) == 25
        with pytest.raises(HTTPError) as denied:
            post("new", {}, "https://example.invalid")
        assert denied.value.code == 403
        assert not list(tmp_path.iterdir())
    finally:
        post("quit", {}).close()
        worker.join(10)
    assert not worker.is_alive() and not failures
