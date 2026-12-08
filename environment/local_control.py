"""Phase-relative observations and two local requests for each intersection."""
import numpy as np

from environment.network import ROUTES
from evaluation.baselines import encode

LOCAL_SIZE = 12
DECISION_TICKS = 5


def reference_axis(light):
    # During clearance the next green is already committed.
    return light.phase if light.state.startswith("GREEN") else 1 - light.phase


def requests(net, choices):
    """Convert hold/switch once, then keep the absolute requests for the interval."""
    return encode(reference_axis(light) ^ int(choice)
                  for light, choice in zip(net.lights, choices))


def local_states(net):
    """Rows share a common orientation, so every light can use the same weights."""
    cfg = net.cfg
    length = cfg["cells_per_segment"]
    near = np.zeros((4, 2), dtype=np.float32)
    for route, road in enumerate(net.roads):
        for car in road:
            segment, offset = divmod(car.cell, length)
            if segment < 2 and length - offset <= DECISION_TICKS:
                near[ROUTES[route][segment], route // 4] += 1
    rows = np.empty((4, LOCAL_SIZE), dtype=np.float32)
    scale = cfg["queue_scale"]
    for i, light in enumerate(net.lights):
        ref = reference_axis(light)
        for slot, axis in enumerate((ref, 1 - ref)):
            lanes = slice(2 * axis, 2 * axis + 2)
            counts = net.queues[i, lanes]
            total, peak = int(counts.sum()), int(counts.max())
            wait = net.wait_sums[i, lanes].sum() / max(1, total)
            # Smooth scaling retains distinctions even with long entry backlogs.
            rows[i, 4*slot:4*slot+4] = (
                total / (total + scale), peak / (peak + scale),
                wait / (wait + cfg["wait_scale"]), near[i, axis] / (2 * DECISION_TICKS))
        rows[i, 8:] = (light.state.startswith("GREEN"), light.state.startswith("YELLOW"),
                       light.state == "ALL_RED", light.timer_fraction())
    return rows


def local_reward(net):
    # Fixed scale across actions, checkpoints and demand profiles. Backlogs count.
    return -net.queues.sum(axis=1).astype(np.float32) / (4 * net.cfg["queue_scale"] * DECISION_TICKS)
