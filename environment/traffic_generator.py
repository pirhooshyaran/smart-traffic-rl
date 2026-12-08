import numpy as np


class TrafficGenerator:
    """Eight independent boundary arrival streams, separate from agent randomness."""
    def __init__(self, cfg, seed, scenario):
        self.cfg = cfg
        self.scenario = scenario
        children = np.random.SeedSequence(seed).spawn(8)
        self.streams = [np.random.default_rng(child) for child in children]

    def profile(self, tick):
        if self.scenario != "dynamic":
            return self.scenario
        progress = tick / float(self.cfg["max_steps"])
        for end, name in self.cfg["dynamic_schedule"]:
            if progress < end:
                return name
        return self.cfg["dynamic_schedule"][-1][1]

    def sample(self, tick):
        rates = self.cfg["rates"][self.profile(tick)]
        return [int(stream.poisson(rates[i // 2])) for i, stream in enumerate(self.streams)]
