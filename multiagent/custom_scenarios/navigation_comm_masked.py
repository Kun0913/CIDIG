import os
import sys

sys.path.append(os.path.abspath(os.getcwd()))

from multiagent.custom_scenarios.comm_masked_observation import (
    communication_masked_observation,
)
from multiagent.custom_scenarios.navigation import Scenario as NavigationScenario


class Scenario(NavigationScenario):
    def observation(self, agent, world):
        return communication_masked_observation(agent, world, self.max_edge_dist)
