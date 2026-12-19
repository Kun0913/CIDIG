#!/usr/bin/env python3
"""Evaluate a saved DGN checkpoint with the shared navigation metrics."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_VERSION = 1
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.dgn.dgn_navigation.config import get_config
from baselines.dgn.dgn_navigation.env import DGNMPEEnv
from baselines.dgn.dgn_navigation.model import DGN
from utils.eval_metrics import (
    build_episode_metrics,
    initialize_unique_collision_pair_sets,
    mean_unique_collision_pairs,
    summarize_episode_metrics,
    update_unique_collision_pair_sets,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--scenario-name", choices=("navigation_dgn",), required=True)
    parser.add_argument("--num-agents", type=int, required=True)
    parser.add_argument("--num-obstacles", type=int, required=True)
    parser.add_argument("--num-episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--n-training-threads", type=int, default=1)
    return parser.parse_args()


def make_run_args(cli: argparse.Namespace) -> argparse.Namespace:
    config_path = cli.model_dir.resolve().parent / "training_args.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing training arguments: {config_path}")
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    for key, value in (("scenario_name", cli.scenario_name), ("num_agents", cli.num_agents), ("num_obstacles", cli.num_obstacles)):
        if saved[key] != value:
            raise ValueError(f"{key} does not match the saved training configuration")
    saved.update(seed=cli.seed, n_training_threads=cli.n_training_threads, use_wandb=False)
    return argparse.Namespace(**saved)


def set_eval_seed(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def load_policy(model_dir: Path, env, hidden_dim: int, device: torch.device) -> DGN:
    checkpoint_path = model_dir / "checkpoint.pt"
    actor_path = model_dir / "actor.pt"
    if checkpoint_path.is_file():
        payload = torch.load(checkpoint_path, map_location=device)
        state = payload["model"]
    elif actor_path.is_file():
        state = torch.load(actor_path, map_location=device)
    else:
        raise FileNotFoundError(f"Missing DGN checkpoint in {model_dir}")

    policy = DGN(
        env.num_agents,
        env.observation_space[0].shape[0],
        hidden_dim,
        env.action_space[0].n,
    ).to(device)
    policy.load_state_dict(state)
    policy.eval()
    return policy


def info_dict(infos, num_agents: int) -> dict:
    result = {}
    mappings = (
        ("Time_req_to_goal", "time_to_goal"),
        ("Dist_to_goal", "dist_to_goal"),
        ("Num_agent_collisions", "num_agent_collisions"),
        ("Num_obst_collisions", "num_obstacle_collisions"),
    )
    for agent_id in range(num_agents):
        agent_info = infos[agent_id]
        for source, target in mappings:
            if source in agent_info:
                result[f"agent{agent_id}/{target}"] = [agent_info[source]]
    return result


def main() -> None:
    cli = parse_args()
    if cli.num_episodes < 1 or cli.n_training_threads < 1:
        raise ValueError("episode and thread counts must be positive")

    model_dir = cli.model_dir.resolve()
    run_args = make_run_args(cli)
    set_eval_seed(cli.seed, cli.n_training_threads)
    device = torch.device("cpu")
    env = DGNMPEEnv(run_args)
    env.seed(cli.seed)
    try:
        policy = load_policy(model_dir, env, run_args.hidden_dim, device)
        records = []
        progress_interval = max(1, cli.num_episodes // 10)
        for episode_index in range(cli.num_episodes):
            if episode_index == 0 or (episode_index + 1) % progress_interval == 0:
                print(f"[eval][DGN] episode {episode_index + 1}/{cli.num_episodes}", flush=True)

            obs, adjacency = env.reset()
            team_reward = 0.0
            per_agent_rewards = np.zeros(cli.num_agents, dtype=np.float32)
            collision_pairs = initialize_unique_collision_pair_sets(1)
            infos = [{} for _ in range(cli.num_agents)]
            for _ in range(run_args.episode_length):
                with torch.no_grad():
                    q_values = policy(
                        torch.as_tensor(np.asarray(obs)[None], dtype=torch.float32, device=device),
                        torch.as_tensor(np.asarray(adjacency)[None], dtype=torch.float32, device=device),
                    )[0]
                discrete_actions = q_values.argmax(dim=-1).cpu().numpy()
                env_actions = np.eye(env.action_space[0].n, dtype=np.float32)[discrete_actions]
                obs, adjacency, rewards, _, infos = env.step(env_actions)
                team_reward += float(rewards[0])
                per_agent_rewards += np.asarray(
                    [agent_info["individual_reward"] for agent_info in infos],
                    dtype=np.float32,
                )
                update_unique_collision_pair_sets(collision_pairs, [infos])

            records.append(
                build_episode_metrics(
                    env_infos=info_dict(infos, cli.num_agents),
                    team_episode_reward=team_reward,
                    per_agent_episode_rewards=per_agent_rewards,
                    episode_length=run_args.episode_length,
                    dt=0.1,
                    num_agents=cli.num_agents,
                    min_dist_thresh=run_args.min_dist_thresh,
                    unique_agent_collision_pairs=mean_unique_collision_pairs(collision_pairs),
                )
            )
        metrics = summarize_episode_metrics(records)
    finally:
        env.close()

    payload = {
        "algorithm_name": "dgn",
        "framework": "dgn_native",
        "evaluator_version": EVALUATOR_VERSION,
        "model_dir": str(model_dir),
        "evaluation_seed": cli.seed,
        "num_episodes": cli.num_episodes,
        "resolved_args": vars(run_args),
        "metrics": metrics,
    }
    cli.output_json.parent.mkdir(parents=True, exist_ok=True)
    cli.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = metrics["summary_metrics"]
    print(f"Saved evaluation JSON to {cli.output_json}")
    print(f"team_hit_once_success_rate={summary['team_hit_once_success_rate']:.4f}")
    print(f"mean_fraction_episode_to_goal={summary['mean_fraction_episode_to_goal']:.4f}")
    print(f"mean_terminal_dist_to_goal={summary['mean_terminal_dist_to_goal']:.4f}")


if __name__ == "__main__":
    main()
