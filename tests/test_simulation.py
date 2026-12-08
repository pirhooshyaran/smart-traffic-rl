import numpy as np
import pytest

from environment.network import Network, ROUTES
from environment.traffic_light import TrafficLight
from evaluation.baselines import baseline_action, encode, decode


@pytest.mark.parametrize("action", range(16))
def test_action_bits(action):
    assert encode(decode(action)) == action
    assert decode(5) == (1, 0, 1, 0)


@pytest.mark.parametrize("action", [-1, 16, 1.5])
def test_invalid_action(action):
    with pytest.raises(ValueError):
        decode(action)


def test_clearance_ignores_phase_requests(cfg):
    light = TrafficLight(cfg)
    actual = []
    for wanted in [1] * 6 + [0] * 12:
        light.prepare(wanted)
        actual.append(light.state)
        light.elapsed += 1
    assert actual[:16] == ["GREEN_NS"] * 5 + ["YELLOW_NS"] * 2 + ["ALL_RED"] + ["GREEN_EW"] * 5 + ["YELLOW_EW"] * 2 + ["ALL_RED"]
    assert actual[16:] == ["GREEN_NS"] * 2


def test_maximum_green(cfg):
    light = TrafficLight(cfg)
    for _ in range(cfg["max_green"]):
        assert light.prepare(0) == 0
        assert light.allows(0)
        light.elapsed += 1
    assert light.prepare(0) == 1
    assert not light.allows(0) and not light.allows(1)


def test_routes_cover_all_approaches():
    visits = [(node, i // 2) for i, route in enumerate(ROUTES) for node in route]
    assert sorted(visits) == [(n, d) for n in range(4) for d in range(4)]
    assert all(abs(a-b) == (2 if i < 4 else 1) for i, (a, b) in enumerate(ROUTES))


@pytest.mark.parametrize("scenario", ["balanced", "horizontal", "vertical", "dynamic"])
def test_conservation_queues_and_motion(cfg, scenario):
    net = Network(cfg, 55, scenario)
    previous = {}
    switches = set()
    for _ in range(cfg["max_steps"]):
        net.advance(decode(baseline_action("queue", net)))
        assert net.generated == net.exited + sum(map(len, net.roads)) + sum(map(len, net.backlogs))
        current = {}
        for i, road in enumerate(net.roads):
            assert all(a.cell > b.cell for a, b in zip(road, road[1:]))
            for car in road:
                old = previous.get(car.identifier, -1)
                assert car.cell - old in (0, 1)
                if old >= 0 and car.cell != old and (old + 1) % cfg["cells_per_segment"] == 0:
                    segment = old // cfg["cells_per_segment"]
                    if segment < 2:
                        node = ROUTES[i][segment]
                        assert net.lights[node].allows(i // 4)
                        switches.add(node)
                current[car.identifier] = car.cell
        previous = current
    assert switches == set(range(4))
    assert net.exited > 0


def test_backlog_is_never_lost_or_free(cfg):
    net = Network(cfg, 0, "balanced")
    net.generator.sample = lambda tick: [3] + [0] * 7
    assert net.advance((0, 0, 0, 0)) == 2
    assert net.advance((0, 0, 0, 0)) == 4
    assert net.metrics()["total_waiting_time"] == 6
    assert net.queues[0, 0] == 4


def test_dynamic_boundaries(cfg):
    cfg["max_steps"] = 100
    gen = Network(cfg, 0, "dynamic").generator
    assert [gen.profile(t) for t in (0, 29, 30, 69, 70, 99)] == [
        "balanced", "balanced", "horizontal", "horizontal", "vertical", "vertical"]
