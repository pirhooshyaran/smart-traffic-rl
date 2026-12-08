import gymnasium as gym
import numpy as np

from environment.network import Network
from environment.observation import ACTION_COUNT, OBS_SIZE, observe
from evaluation.baselines import decode
from utils.config_loader import load_config, scenario_names


class TrafficNetworkEnv(gym.Env):
    """Fixed-length samples from continuing traffic. The horizon is a truncation."""
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, cfg=None, render_mode=None):
        self.cfg = load_config() if cfg is None else cfg
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or human")
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(ACTION_COUNT)
        self.observation_space = gym.spaces.Box(0, 1, (OBS_SIZE,), np.float32)
        self.network = self.viewer = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = (options or {}).get("scenario", "balanced")
        if scenario not in scenario_names(self.cfg):
            raise ValueError("Unknown scenario: " + str(scenario))
        traffic_seed = int(self.np_random.integers(2 ** 32)) if seed is None else seed
        self.network = Network(self.cfg, traffic_seed, scenario)
        if self.render_mode == "human":
            self.render()
        return observe(self.network), self.network.metrics()

    def step(self, action):
        if self.network is None or self.network.tick >= self.cfg["max_steps"]:
            raise RuntimeError("Call reset before stepping a new episode.")
        stopped = self.network.advance(decode(action))
        info = self.network.metrics()
        info["stopped_penalty"] = -stopped
        truncated = self.network.tick == self.cfg["max_steps"]
        if self.render_mode == "human":
            self.render()
        return observe(self.network), float(-stopped), False, truncated, info

    def render(self):
        if self.render_mode == "human" and self.network is not None:
            from visualization.pygame_renderer import Viewer
            if self.viewer is None:
                self.viewer = Viewer(self.cfg, "Gymnasium")
            self.viewer.pump()
            self.viewer.draw(self.network.snapshot(), {})

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None
