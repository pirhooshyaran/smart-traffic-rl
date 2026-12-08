import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pytest

from utils.config_loader import load_config


@pytest.fixture
def cfg():
    return load_config(overrides={"max_steps": 90, "replay_size": 32, "batch_size": 4,
                                  "warmup_steps": 128, "eval_episodes": 1})


@pytest.fixture
def cpu():
    import torch
    torch.manual_seed(7)
    torch.set_num_threads(1)
    return torch
