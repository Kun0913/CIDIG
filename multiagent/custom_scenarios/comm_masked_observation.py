import numpy as np

from multiagent.core import Agent, World


def communication_masked_observation(
    agent: Agent, world: World, max_edge_dist: float
) -> np.ndarray:
    """Return fixed-size local observation with distance-masked entity slots."""
    agent_vel = agent.state.p_vel
    agent_pos = agent.state.p_pos
    goal = world.get_entity("landmark", agent.id)
    goal_pos = goal.state.p_pos - agent_pos

    other_pos = []
    for other in world.agents:
        if other is agent:
            continue
        rel_pos = other.state.p_pos - agent_pos
        other_pos.append(_mask_rel_pos(rel_pos, max_edge_dist))

    obstacle_pos = []
    for obstacle in world.obstacles:
        rel_pos = obstacle.state.p_pos - agent_pos
        obstacle_pos.append(_mask_rel_pos(rel_pos, max_edge_dist))

    return np.concatenate([agent_vel, agent_pos, goal_pos] + other_pos + obstacle_pos)


def _mask_rel_pos(rel_pos: np.ndarray, max_edge_dist: float) -> np.ndarray:
    if max_edge_dist is None:
        return np.array(rel_pos)
    if np.linalg.norm(rel_pos) <= max_edge_dist:
        return np.array(rel_pos)
    return np.zeros_like(rel_pos)
