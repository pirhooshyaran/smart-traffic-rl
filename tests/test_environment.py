import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from environment.traffic_env import TrafficNetworkEnv
from environment.traffic_light import STATES
from evaluation.evaluator import evaluate
from utils.config_loader import load_config


def test_gymnasium_contract_and_observation(cfg):
    env = TrafficNetworkEnv(cfg)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=13)
    assert env.action_space.n == 16 and obs.shape == (56,)
    assert info["generated"] == 0
    total = 0
    seen = set()
    for i in range(cfg["max_steps"]):
        obs, reward, terminated, truncated, info = env.step(15)
        total += reward
        assert env.observation_space.contains(obs)
        assert np.all(np.isfinite(obs))
        assert not terminated and truncated == (i + 1 == cfg["max_steps"])
        assert reward == -info["stopped"] == info["stopped_penalty"]
        assert total == -info["total_waiting_time"]
        for row, light in zip(obs.reshape(4, 14), env.network.lights):
            assert row[8:13].sum() == 1 and row[8 + STATES.index(light.state)] == 1
            assert row[-1] == pytest.approx(light.timer_fraction())
            seen.add(light.state)
    assert seen == set(STATES)
    with pytest.raises(RuntimeError):
        env.step(0)
    env.close()


def test_pairing_and_repeatability(cfg):
    runs = [evaluate(cfg, p, ["balanced", "dynamic"], 2, 18, p) for p in ("queue", "random", "fixed")]
    for run in runs[1:]:
        assert [(r["scenario"], r["seed"], r["generated"]) for r in run] == [
            (r["scenario"], r["seed"], r["generated"]) for r in runs[0]]
    assert runs[1] == evaluate(cfg, "random", ["balanced", "dynamic"], 2, 18, "random")


@pytest.mark.parametrize("overrides", [{"epsilon_end": 2}, {"eval_seed": -4}, {"device": "cuda"},
                                       {"training_mix": {"missing": 1}}, {"min_green": 40}])
def test_bad_config(overrides):
    with pytest.raises(ValueError):
        load_config(overrides=overrides)


def test_yaml_then_cli(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("max_steps: 12\ntraining_mix: {horizontal: 1}\n")
    cfg = load_config(path, overrides={"max_steps": 20})
    assert cfg["max_steps"] == 20 and cfg["training_mix"] == {"horizontal": 1}
