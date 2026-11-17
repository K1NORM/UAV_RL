"""Simple policies for the UAV simulator."""
import numpy as np

class RandomPolicy:
    def __init__(self, seed=11):
        self.rng = np.random.default_rng(seed)

    def select_action(self, observation):
        return int(self.rng.integers(0, 10))

class ForwardPolicy:
    """A deliberately simple reference policy: always fly forward slowly."""
    def select_action(self, observation):
        return 0
