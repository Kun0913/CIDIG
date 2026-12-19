#!/usr/bin/env python3
"""Evaluate a saved ACD-MARL policy without mutating its training directory.

The evaluator deliberately reuses ACD's native environment adapter and the
shared ``utils.eval_metrics`` definitions, so its result schema matches the
other algorithms' performance-comparison outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_VERSION = 3
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.acd.acd_navigation.env import ACDMPEEnv
from baselines.acd.acd_navigation.pipeline import (
    IndependentLearner,
    collect_episode,
    load_acd,
)
from baselines.acd.acd_navigation.utils import episode_metrics, summarize_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--n-training-threads", type=int, default=1)
    return parser.parse_args()


def load_run_args(run_dir: Path) -> argparse.Namespace:
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing ACD config: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    return argparse.Namespace(**config)


def set_eval_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def main() -> None:
    cli = parse_args()
    if cli.num_episodes < 1:
        raise ValueError("--num-episodes must be positive")

    run_dir = cli.run_dir.resolve()
    policy_path = run_dir / "models" / "acd_independent_q.pt"
    if not policy_path.is_file():
        raise FileNotFoundError(f"Missing ACD policy checkpoint: {policy_path}")

    set_eval_seed(cli.seed)
    run_args = load_run_args(run_dir)
    run_args.seed = cli.seed
    run_args.n_training_threads = cli.n_training_threads
    device = torch.device("cpu")
    env = ACDMPEEnv(run_args)
    env.seed(cli.seed)
    try:
        acd, stats = load_acd(run_args, device, run_dir)
        learner = IndependentLearner(
            run_args, env.obs_dim, env.n_actions, acd, stats, device
        )
        state = torch.load(policy_path, map_location=device)
        for network, weights in zip(learner.q, state["q"]):
            network.load_state_dict(weights)
            network.eval()

        records = []
        progress_interval = max(1, cli.num_episodes // 10)
        for episode_index in range(cli.num_episodes):
            if episode_index == 0 or (episode_index + 1) % progress_interval == 0:
                print(
                    f"[eval][ACD] episode {episode_index + 1}/{cli.num_episodes}",
                    flush=True,
                )
            episode = collect_episode(
                env,
                learner.rollout_action_fn(0.0),
                run_args.episode_length,
                evaluate=True,
            )
            records.append(
                episode_metrics(
                    episode["final_infos"],
                    float(episode["rewards"].sum()),
                    episode["individual_rewards"],
                    run_args,
                    episode["pairs"],
                )
            )
        metrics = summarize_evaluation(records)
    finally:
        env.close()

    payload = {
        "algorithm_name": "acd",
        "framework": "acd_native",
        "evaluator_version": EVALUATOR_VERSION,
        "run_dir": str(run_dir),
        "evaluation_seed": cli.seed,
        "num_episodes": cli.num_episodes,
        "resolved_args": vars(run_args),
        "metrics": metrics,
    }
    cli.output_json.parent.mkdir(parents=True, exist_ok=True)
    cli.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = metrics["summary_metrics"]
    print(f"Saved evaluation JSON to {cli.output_json}")
    print(f"team_hit_once_success_rate={summary['team_hit_once_success_rate']:.4f}")
    print(
        "mean_unique_agent_collision_pairs_per_episode="
        f"{summary['mean_unique_agent_collision_pairs_per_episode']:.4f}"
    )
    print(
        "mean_fraction_episode_to_goal="
        f"{summary['mean_fraction_episode_to_goal']:.4f}"
    )
    print(f"mean_terminal_dist_to_goal={summary['mean_terminal_dist_to_goal']:.4f}")


if __name__ == "__main__":
    main()
