from typing import Callable

from multiagent.custom_scenarios import load
from multiagent.environment import MultiAgentDGNEnv, MultiAgentDGN_ATOCEnv


def _build_env(
    scenario,
    world,
    env_cls,
    graph_observation_callback: Callable,
    scenario_name: str,
):
    return env_cls(
        world=world,
        reset_callback=scenario.reset_world,
        reward_callback=scenario.reward,
        observation_callback=scenario.observation,
        graph_observation_callback=graph_observation_callback,
        info_callback=scenario.info_callback if hasattr(scenario, "info_callback") else None,
        id_callback=scenario.get_id if hasattr(scenario, "get_id") else None,
        update_graph=scenario.update_graph if hasattr(scenario, "update_graph") else None,
        shared_viewer=False,
        scenario_name=scenario_name,
    )


def DGNMPEEnv(args):
    if args.scenario_name != "navigation_dgn":
        raise ValueError("Expected navigation_dgn")

    env_cls = MultiAgentDGN_ATOCEnv if args.model_name == "dgn_atoc" else MultiAgentDGNEnv
    scenario = load("navigation_dgn.py").Scenario()
    world = scenario.make_world(args=args)

    return _build_env(
        scenario, world, env_cls, scenario.graph_observation, args.scenario_name
    )
