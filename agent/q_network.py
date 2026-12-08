from torch import nn

from environment.local_control import LOCAL_SIZE

from environment.observation import OBS_SIZE, ACTION_COUNT


class QNetwork(nn.Sequential):
    """Score either local signal choices or joint network actions."""

    def __init__(self, hidden_sizes=(64, 64), local=False):
        layers = []
        width = LOCAL_SIZE if local else OBS_SIZE
        for size in hidden_sizes:
            layers.extend((nn.Linear(width, size, device="cpu"), nn.ReLU()))
            width = size
        layers.append(nn.Linear(width, 2 if local else ACTION_COUNT, device="cpu"))
        super().__init__(*layers)
        self.local = local


def build(cfg):
    return QNetwork(cfg.get("hidden_sizes", [64, 64]), cfg.get("algorithm") == "shared_double")
