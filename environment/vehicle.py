from dataclasses import dataclass


@dataclass
class Vehicle:
    """A route and cell identify the next intersection, approach and destination."""
    identifier: int
    route: int
    born: int
    cell: int = -1
    entered: int = -1
    waiting: int = 0
    approach_wait: int = 0

    def time_in_network(self, tick):
        """Elapsed road ticks, excluding time in the entry backlog."""
        return 0 if self.entered < 0 else tick - self.entered
