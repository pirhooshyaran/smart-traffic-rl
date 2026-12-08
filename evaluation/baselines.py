import numpy as np


def encode(phases):
    return sum(int(phase) << index for index, phase in enumerate(phases))


def decode(action):
    if not isinstance(action, (int, np.integer)) or not 0 <= action < 16:
        raise ValueError("Joint action must be an integer from 0 to 15.")
    return tuple((int(action) >> index) & 1 for index in range(4))


def baseline_action(name, network, rng=None):
    if name == "random":
        return int(rng.integers(16))
    phases = []
    for index, light in enumerate(network.lights):
        if name == "fixed":
            phase = 1 - light.phase if light.elapsed >= network.cfg["fixed_green"] else light.phase
        elif name == "queue":
            north_south = network.queues[index, :2].sum()
            east_west = network.queues[index, 2:].sum()
            phase = light.phase if north_south == east_west else int(east_west > north_south)
        else:
            raise ValueError("Unknown controller: " + name)
        phases.append(phase)
    return encode(phases)
