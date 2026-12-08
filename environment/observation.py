import numpy as np

from environment.traffic_light import STATES

OBS_SIZE = 56
ACTION_COUNT = 16


def observe(net):
    rows = np.zeros((4, 14), dtype=np.float32)
    rows[:, :4] = net.queues / net.cfg["queue_scale"]
    rows[:, 4:8] = net.wait_sums / np.maximum(net.queues, 1) / net.cfg["wait_scale"]
    for i, light in enumerate(net.lights):
        rows[i, 8 + STATES.index(light.state)] = 1
        rows[i, 13] = light.timer_fraction()
    return np.clip(rows.ravel(), 0, 1)
