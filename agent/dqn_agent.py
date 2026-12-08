import numpy as np
import torch
from torch.nn import functional as F

from agent.q_network import build
from agent.policy import local_choices
from agent.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg["seed"])
        self.online = build(cfg)
        self.target = build(cfg)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg["learning_rate"])
        self.buffer = ReplayBuffer(cfg["replay_size"], self.online[0].in_features)
        self.decisions = 0
        self.steps = self.updates = 0

    @property
    def epsilon(self):
        c = self.cfg
        fraction = min(1.0, self.steps / float(c["epsilon_decay_steps"]))
        return c["epsilon_start"] + fraction * (c["epsilon_end"] - c["epsilon_start"])

    def act(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(16))
        return greedy(self.online, state)

    def choose_local(self, states):
        choices = local_choices(self.online, states)
        explore = self.rng.random(len(states)) < self.epsilon
        choices[explore] = self.rng.integers(2, size=int(explore.sum()))
        return choices

    def learn_if_due(self):
        c = self.cfg
        clock = self.decisions if self.online.local else self.steps
        if (self.steps < c["warmup_steps"] or self.buffer.size < c["batch_size"] or
                clock % c["learn_every"]):
            return None
        batch = self.buffer.sample(c["batch_size"], self.rng)
        states = torch.from_numpy(batch["states"])
        actions = torch.from_numpy(batch["actions"]).unsqueeze(1)
        predicted = self.online(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_states = torch.from_numpy(batch["next_states"])
            if self.online.local:
                future = double_value(self.online, self.target, next_states)
                discount = torch.full_like(future, float(c["gamma"])).pow(torch.from_numpy(batch["duration"]))
            else:
                future = self.target(next_states).max(1).values
                discount = c["gamma"]
            rewards = torch.from_numpy(batch["rewards"])
            target = rewards + discount * future * torch.from_numpy(~batch["terminal"])
        loss = F.smooth_l1_loss(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % c["target_interval"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())


@torch.no_grad()
def double_value(online, target, states):
    actions = online(states).argmax(dim=1, keepdim=True)
    return target(states).gather(1, actions).squeeze(1)


@torch.no_grad()
def greedy(model, state):
    return int(model(torch.from_numpy(state)).argmax().item())
