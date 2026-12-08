"""Straight routes each visit two signals, then continue to the outer boundary."""
from collections import deque

import numpy as np

from environment.traffic_generator import TrafficGenerator
from environment.traffic_light import TrafficLight
from environment.vehicle import Vehicle

# Inbound N, S, E, W, two boundary entries per direction. Row-major intersection IDs.
ROUTES = ((0, 2), (1, 3), (2, 0), (3, 1), (1, 0), (3, 2), (0, 1), (2, 3))
DIRECTIONS = ("N", "S", "E", "W")


class Network:
    def __init__(self, cfg, seed, scenario):
        self.cfg = cfg
        self.generator = TrafficGenerator(cfg, seed, scenario)
        self.lights = [TrafficLight(cfg) for _ in range(4)]
        self.roads = [[] for _ in ROUTES]  # Downstream vehicle first on each road.
        self.backlogs = [deque() for _ in ROUTES]
        self.queues = np.zeros((4, 4), dtype=int)
        self.wait_sums = np.zeros((4, 4), dtype=int)
        self.tick = self.generated = self.exited = 0
        self.total_wait = self.max_queue = self.changes = 0

    def advance(self, phases):
        """Advance all signals and vehicles once and return the stopped vehicle count."""
        arrivals = self.generator.sample(self.tick)
        self.changes += sum(light.prepare(phase) for light, phase in zip(self.lights, phases))
        self.queues.fill(0)
        self.wait_sums.fill(0)
        for route, count in enumerate(arrivals):
            pending = self.backlogs[route]
            for _ in range(count):
                pending.append(Vehicle(self.generated, route, self.tick))
                self.generated += 1
            self.move_route(route)
        for light in self.lights:
            light.elapsed += 1
        self.tick += 1
        stopped = int(self.queues.sum())
        self.total_wait += stopped
        self.max_queue = max(self.max_queue, int(self.queues.max()))
        return stopped

    def record_stop(self, car, intersection, direction):
        car.waiting += 1
        car.approach_wait += 1
        self.queues[intersection, direction] += 1
        self.wait_sums[intersection, direction] += car.approach_wait

    def move_route(self, route):
        length = self.cfg["cells_per_segment"]
        direction = route // 2
        axis = direction // 2
        nodes = ROUTES[route]
        road = self.roads[route]
        next_occupied = 3 * length + 1
        survivors = []
        for car in road:
            segment, offset = divmod(car.cell, length)
            at_signal = segment < 2 and offset == length - 1
            red = at_signal and not self.lights[nodes[segment]].allows(axis)
            if red or car.cell + 1 == next_occupied:
                self.record_stop(car, nodes[min(segment, 1)], direction)
            else:
                car.cell += 1
                if at_signal:
                    car.approach_wait = 0
            if car.cell == 3 * length:
                self.exited += 1
            else:
                next_occupied = car.cell
                survivors.append(car)
        pending = self.backlogs[route]
        if pending and next_occupied > 0:
            car = pending.popleft()
            car.cell = 0
            car.entered = self.tick
            survivors.append(car)
        self.roads[route] = survivors
        for car in pending:
            self.record_stop(car, nodes[0], direction)

    def metrics(self):
        return {
            "steps": self.tick, "generated": self.generated, "vehicles_exited": self.exited,
            "total_waiting_time": self.total_wait,
            "average_waiting_time": self.total_wait / float(max(1, self.generated)),
            "average_queue_length": self.total_wait / float(16 * max(1, self.tick)),
            "max_queue_length": self.max_queue, "phase_changes": self.changes,
            "stopped": int(self.queues.sum()), "pending": sum(map(len, self.backlogs)),
            "in_network": sum(map(len, self.roads)),
        }

    def snapshot(self):
        """Copy only display data. The UI never receives live vehicles or model weights."""
        return {"cars": tuple((v.identifier, v.route, v.cell) for road in self.roads for v in road),
                "signals": tuple(light.state for light in self.lights),
                "length": self.cfg["cells_per_segment"], "metrics": self.metrics(),
                "scenario": self.generator.scenario}
