"""Phase requests are independent from the controller's mandatory clearance times."""
STATES = ("GREEN_NS", "GREEN_EW", "YELLOW_NS", "YELLOW_EW", "ALL_RED")


class TrafficLight:
    def __init__(self, cfg):
        self.cfg = cfg
        self.phase = 0  # Green direction, or the direction being cleared.
        self.state = "GREEN_NS"
        self.elapsed = 0  # Completed movement ticks in this state.

    def prepare(self, requested):
        """Select the state used by the next movement tick. Return switches initiated."""
        if self.state.startswith("GREEN"):
            can_switch = self.elapsed >= self.cfg["min_green"] and requested != self.phase
            if can_switch or self.elapsed >= self.cfg["max_green"]:
                self.state = STATES[2 + self.phase]
                self.elapsed = 0
                return 1
        elif self.state.startswith("YELLOW"):
            if self.elapsed >= self.cfg["yellow"]:
                self.state, self.elapsed = "ALL_RED", 0
        elif self.elapsed >= self.cfg["all_red"]:
            self.phase = 1 - self.phase
            self.state, self.elapsed = STATES[self.phase], 0
        return 0

    def allows(self, axis):
        return self.state == STATES[axis]

    def timer_fraction(self):
        if self.state == "ALL_RED":
            duration = self.cfg["all_red"]
        elif self.state.startswith("YELLOW"):
            duration = self.cfg["yellow"]
        else:
            duration = self.cfg["max_green"]
        return self.elapsed / float(duration)
