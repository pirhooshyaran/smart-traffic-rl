import numpy as np

from environment.observation import OBS_SIZE


class ReplayBuffer:
    """Fixed-size CPU ring. Save only populated slots, in their original slot order."""
    def __init__(self, capacity, width=OBS_SIZE):
        self.capacity = capacity
        self.size = self.cursor = 0
        self.arrays = {
            "states": np.empty((capacity, width), dtype=np.float32),
            "actions": np.empty(capacity, dtype=np.int64),
            "rewards": np.empty(capacity, dtype=np.float32),
            "next_states": np.empty((capacity, width), dtype=np.float32),
            "terminal": np.empty(capacity, dtype=np.bool_),
        }
        if width != OBS_SIZE:
            self.arrays["duration"] = np.empty(capacity, dtype=np.int64)

    def add(self, state, action, reward, next_state, terminal, duration=1):
        for array, value in zip(self.arrays.values(), (state, action, reward, next_state, terminal, duration)):
            array[self.cursor] = value
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, rng):
        indices = rng.choice(self.size, size=count, replace=False)
        return {key: value[indices] for key, value in self.arrays.items()}

    def state_dict(self):
        return {"cursor": self.cursor, "size": self.size, "capacity": self.capacity,
                "arrays": {k: v[:self.size].copy() for k, v in self.arrays.items()}}

    def restore(self, data):
        if self.capacity == data["capacity"]:
            self.cursor, self.size = data["cursor"], data["size"]
            for name, array in self.arrays.items():
                array[:self.size] = data["arrays"][name]
            return
        # A user can resize the buffer on resume. Retain the newest transitions.
        count, old_capacity = data["size"], data["capacity"]
        self.size = min(count, self.capacity)
        end = data["cursor"] if count == old_capacity else count
        newest = np.arange(end - self.size, end) % old_capacity
        for name, array in self.arrays.items():
            array[:self.size] = np.asarray(data["arrays"][name])[newest]
        self.cursor = self.size % self.capacity
