"""One decision clock for evaluation, browser playback and desktop playback."""
import torch

from environment.local_control import DECISION_TICKS, local_states, requests
from environment.observation import observe


@torch.no_grad()
def local_choices(model, states):
    return model(torch.from_numpy(states)).argmax(dim=1).cpu().numpy()


class PolicyClock:
    def __init__(self, model):
        self.model = model
        self.interval = DECISION_TICKS if model.local else 1
        self.action = None

    def step(self, net):
        self.decided = self.action is None or net.tick % self.interval == 0
        if self.decided:
            if self.model.local:
                self.action = requests(net, local_choices(self.model, local_states(net)))
            else:
                from agent.dqn_agent import greedy
                self.action = greedy(self.model, observe(net))
        return self.action
