from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np


SUMMARY_METRIC_KEYS = [
    "team_terminal_success_rate",
    "team_hit_once_success_rate",
    "mean_unique_agent_collision_pairs_per_episode",
    "mean_fraction_episode_to_goal",
    "mean_terminal_dist_to_goal",
    "average_episode_reward",
]

METRIC_DEFINITIONS = {
    "team_success_rate": "Legacy hit-once team success rate. A team succeeds if every agent reaches its goal at least once before the time horizon.",
    "per_agent_success_rate": "Legacy hit-once success rate per agent.",
    "team_hit_once_success_rate": "Team success rate using the hit-once rule.",
    "per_agent_hit_once_success_rate": "Per-agent success rate using the hit-once rule.",
    "team_terminal_success_rate": "Strict team success rate. A team succeeds only if every agent is inside the goal threshold at the final timestep.",
    "per_agent_terminal_success_rate": "Strict terminal success rate per agent.",
    "average_episode_reward": "Mean team episode reward across evaluation episodes.",
    "per_agent_average_episode_reward": "Mean per-agent episode reward across evaluation episodes.",
    "mean_fraction_episode_to_goal": "Mean fraction of the episode used to first reach the goal. Failures are clipped to 1.0.",
    "per_agent_mean_time_to_goal": "Mean first-hit time-to-goal per agent. Failures are assigned the full horizon.",
    "per_agent_mean_dist_to_goal": "Legacy name for the final distance-to-goal averaged across episodes. Kept for compatibility.",
    "per_agent_terminal_dist_to_goal": "Final distance-to-goal per agent averaged across episodes.",
    "mean_terminal_dist_to_goal": "Mean final distance-to-goal across all agents and episodes.",
    "mean_total_collisions_per_episode": "Legacy collision metric: agent-agent collisions are counted from each agent's perspective and therefore double count pairwise collisions.",
    "mean_agent_collisions_per_episode": "Legacy per-agent-view agent-agent collision count.",
    "mean_obstacle_collisions_per_episode": "Mean obstacle collision count across episodes.",
    "mean_unique_agent_collision_pairs_per_episode": "Mean number of unique agent pairs that collide at least once during an episode.",
}


def _first_or_default(values: Iterable[float], default: float) -> float:
    values = list(values)
    if not values:
        return float(default)
    return float(values[0])


def _to_float_list(values: np.ndarray) -> List[float]:
    return [float(v) for v in values.tolist()]


def initialize_unique_collision_pair_sets(num_envs: int) -> List[Set[Tuple[int, int]]]:
    return [set() for _ in range(num_envs)]


def update_unique_collision_pair_sets(
    collision_pair_sets: List[Set[Tuple[int, int]]], infos: Sequence[Sequence[Dict]]
) -> None:
    for env_idx, env_info in enumerate(infos):
        if env_idx >= len(collision_pair_sets):
            break
        pair_set = collision_pair_sets[env_idx]
        for agent_info in env_info:
            agent_id = agent_info.get("Agent_id")
            if agent_id is None:
                continue
            for partner_id in agent_info.get("CollidingAgents", []):
                pair = tuple(sorted((int(agent_id), int(partner_id))))
                if pair[0] != pair[1]:
                    pair_set.add(pair)


def mean_unique_collision_pairs(collision_pair_sets: Sequence[Set[Tuple[int, int]]]) -> float:
    if not collision_pair_sets:
        return 0.0
    return float(np.mean([len(pair_set) for pair_set in collision_pair_sets]))


def build_episode_metrics(
    env_infos: Dict,
    team_episode_reward: float,
    per_agent_episode_rewards,
    episode_length: int,
    dt: float,
    num_agents: int,
    min_dist_thresh: float,
    unique_agent_collision_pairs: float = 0.0,
) -> Dict:
    """Create a standardized metric bundle for a single episode."""
    horizon = float(episode_length * dt)
    per_agent_episode_rewards = np.asarray(per_agent_episode_rewards, dtype=np.float32)
    if per_agent_episode_rewards.shape != (num_agents,):
        raise ValueError(
            "per_agent_episode_rewards must have shape "
            f"({num_agents},), got {per_agent_episode_rewards.shape}"
        )

    time_to_goal = np.zeros(num_agents, dtype=np.float32)
    dist_to_goal = np.zeros(num_agents, dtype=np.float32)
    agent_collisions = np.zeros(num_agents, dtype=np.float32)
    obstacle_collisions = np.zeros(num_agents, dtype=np.float32)

    for agent_id in range(num_agents):
        prefix = f"agent{agent_id}"
        recorded_time = _first_or_default(
            env_infos.get(f"{prefix}/time_to_goal", []), horizon
        )
        # Navigation scenarios encode an agent that never reaches its goal as
        # ``-1``. Normalize that sentinel before computing both success and
        # arrival-time metrics; otherwise a failed agent would look like an
        # early success and produce a negative time fraction.
        time_to_goal[agent_id] = horizon if recorded_time < 0 else recorded_time
        dist_to_goal[agent_id] = _first_or_default(
            env_infos.get(f"{prefix}/dist_to_goal", []), 0.0
        )
        agent_collisions[agent_id] = _first_or_default(
            env_infos.get(f"{prefix}/num_agent_collisions", []), 0.0
        )
        obstacle_collisions[agent_id] = _first_or_default(
            env_infos.get(f"{prefix}/num_obstacle_collisions", []), 0.0
        )

    per_agent_hit_once_success = (time_to_goal < horizon).astype(np.float32)
    per_agent_terminal_success = (dist_to_goal < float(min_dist_thresh)).astype(
        np.float32
    )
    fractions = time_to_goal / horizon if horizon > 0 else np.zeros_like(time_to_goal)
    mean_terminal_dist = float(np.mean(dist_to_goal)) if dist_to_goal.size else 0.0

    return {
        "team_success": float(np.all(per_agent_hit_once_success > 0.5)),
        "per_agent_success": per_agent_hit_once_success,
        "team_hit_once_success": float(np.all(per_agent_hit_once_success > 0.5)),
        "per_agent_hit_once_success": per_agent_hit_once_success,
        "team_terminal_success": float(np.all(per_agent_terminal_success > 0.5)),
        "per_agent_terminal_success": per_agent_terminal_success,
        "average_episode_reward": float(team_episode_reward),
        "per_agent_average_episode_reward": per_agent_episode_rewards,
        "mean_fraction_episode_to_goal": float(np.mean(fractions)),
        "per_agent_mean_time_to_goal": time_to_goal,
        "per_agent_mean_dist_to_goal": dist_to_goal,
        "per_agent_terminal_dist_to_goal": dist_to_goal,
        "mean_terminal_dist_to_goal": mean_terminal_dist,
        "mean_total_collisions_per_episode": float(
            np.sum(agent_collisions) + np.sum(obstacle_collisions)
        ),
        "mean_agent_collisions_per_episode": float(np.sum(agent_collisions)),
        "mean_obstacle_collisions_per_episode": float(np.sum(obstacle_collisions)),
        "mean_unique_agent_collision_pairs_per_episode": float(
            unique_agent_collision_pairs
        ),
    }


def summarize_episode_metrics(episode_metrics: List[Dict]) -> Dict:
    """Aggregate standardized episode metrics across many episodes."""
    if not episode_metrics:
        raise ValueError("episode_metrics must contain at least one episode")

    team_success = np.array(
        [episode["team_success"] for episode in episode_metrics], dtype=np.float32
    )
    team_hit_once_success = np.array(
        [episode["team_hit_once_success"] for episode in episode_metrics],
        dtype=np.float32,
    )
    team_terminal_success = np.array(
        [episode["team_terminal_success"] for episode in episode_metrics],
        dtype=np.float32,
    )
    average_episode_reward = np.array(
        [episode["average_episode_reward"] for episode in episode_metrics],
        dtype=np.float32,
    )
    mean_fraction_episode_to_goal = np.array(
        [episode["mean_fraction_episode_to_goal"] for episode in episode_metrics],
        dtype=np.float32,
    )
    mean_total_collisions = np.array(
        [episode["mean_total_collisions_per_episode"] for episode in episode_metrics],
        dtype=np.float32,
    )
    mean_agent_collisions = np.array(
        [episode["mean_agent_collisions_per_episode"] for episode in episode_metrics],
        dtype=np.float32,
    )
    mean_obstacle_collisions = np.array(
        [episode["mean_obstacle_collisions_per_episode"] for episode in episode_metrics],
        dtype=np.float32,
    )
    mean_unique_agent_collision_pairs = np.array(
        [
            episode["mean_unique_agent_collision_pairs_per_episode"]
            for episode in episode_metrics
        ],
        dtype=np.float32,
    )
    per_agent_success = np.stack(
        [episode["per_agent_success"] for episode in episode_metrics], axis=0
    )
    per_agent_hit_once_success = np.stack(
        [episode["per_agent_hit_once_success"] for episode in episode_metrics], axis=0
    )
    per_agent_terminal_success = np.stack(
        [episode["per_agent_terminal_success"] for episode in episode_metrics], axis=0
    )
    per_agent_episode_rewards = np.stack(
        [episode["per_agent_average_episode_reward"] for episode in episode_metrics],
        axis=0,
    )
    per_agent_time_to_goal = np.stack(
        [episode["per_agent_mean_time_to_goal"] for episode in episode_metrics], axis=0
    )
    per_agent_dist_to_goal = np.stack(
        [episode["per_agent_mean_dist_to_goal"] for episode in episode_metrics], axis=0
    )
    per_agent_terminal_dist_to_goal = np.stack(
        [episode["per_agent_terminal_dist_to_goal"] for episode in episode_metrics],
        axis=0,
    )

    detailed_metrics = {
        "team_success_rate": float(np.mean(team_success)),
        "per_agent_success_rate": _to_float_list(np.mean(per_agent_success, axis=0)),
        "team_hit_once_success_rate": float(np.mean(team_hit_once_success)),
        "per_agent_hit_once_success_rate": _to_float_list(
            np.mean(per_agent_hit_once_success, axis=0)
        ),
        "team_terminal_success_rate": float(np.mean(team_terminal_success)),
        "per_agent_terminal_success_rate": _to_float_list(
            np.mean(per_agent_terminal_success, axis=0)
        ),
        "average_episode_reward": float(np.mean(average_episode_reward)),
        "per_agent_average_episode_reward": _to_float_list(
            np.mean(per_agent_episode_rewards, axis=0)
        ),
        "mean_fraction_episode_to_goal": float(np.mean(mean_fraction_episode_to_goal)),
        "per_agent_mean_time_to_goal": _to_float_list(
            np.mean(per_agent_time_to_goal, axis=0)
        ),
        "per_agent_mean_dist_to_goal": _to_float_list(
            np.mean(per_agent_dist_to_goal, axis=0)
        ),
        "per_agent_terminal_dist_to_goal": _to_float_list(
            np.mean(per_agent_terminal_dist_to_goal, axis=0)
        ),
        "mean_terminal_dist_to_goal": float(np.mean(per_agent_terminal_dist_to_goal)),
        "mean_total_collisions_per_episode": float(np.mean(mean_total_collisions)),
        "mean_agent_collisions_per_episode": float(np.mean(mean_agent_collisions)),
        "mean_obstacle_collisions_per_episode": float(
            np.mean(mean_obstacle_collisions)
        ),
        "mean_unique_agent_collision_pairs_per_episode": float(
            np.mean(mean_unique_agent_collision_pairs)
        ),
        "num_episodes": int(len(episode_metrics)),
    }
    summary_metrics = {
        key: detailed_metrics[key] for key in SUMMARY_METRIC_KEYS
    }

    return {
        **detailed_metrics,
        "summary_metrics": summary_metrics,
        "detailed_metrics": detailed_metrics,
        "metric_definitions": METRIC_DEFINITIONS,
    }
