"""Command-line configuration for the standalone ACD-MARL baseline."""
from __future__ import annotations

import argparse
from distutils.util import strtobool


def _bool(value):
    return value if isinstance(value, bool) else bool(strtobool(str(value)))


def get_config():
    p = argparse.ArgumentParser("ACD-MARL (ACD) on InforMARL navigation", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", choices=["collect", "fit_acd", "train", "all"], default="all")
    p.add_argument("--project_name", default="marl")
    p.add_argument("--env_name", default="MPE")
    p.add_argument("--algorithm_name", default="acd", choices=["acd"])
    p.add_argument("--experiment_name", default="ACD")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--run_id", type=int, default=None)
    p.add_argument("--overwrite_run", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--cuda_device", type=int, default=0)
    p.add_argument("--n_training_threads", type=int, default=1)
    p.add_argument("--model_dir", default=None, help="Existing ACD run directory for fit/train stages.")

    p.add_argument("--scenario_name", choices=["navigation"], default="navigation")
    p.add_argument("--num_agents", type=int, default=7)
    p.add_argument("--num_landmarks", type=int, default=None)
    p.add_argument("--num_obstacles", type=int, default=3)
    p.add_argument("--episode_length", type=int, default=25)
    p.add_argument("--num_env_steps", type=int, default=5_000_000, help="Environment steps for independent ACD-policy training, excluding collection.")
    p.add_argument("--collect_env_steps", type=int, default=None, help="QMIX collection steps. Defaults to 20%% of --num_env_steps, rounded up to a whole episode.")
    p.add_argument("--world_size", type=float, default=2.0)
    p.add_argument("--collaborative", type=_bool, default=True)
    p.add_argument("--max_speed", type=float, default=2.0)
    p.add_argument("--collision_rew", type=float, default=5.0)
    p.add_argument("--goal_rew", type=float, default=5.0)
    p.add_argument("--min_dist_thresh", type=float, default=0.05)
    p.add_argument("--use_dones", type=_bool, default=False)
    p.add_argument("--max_edge_dist", type=float, default=1.0)

    p.add_argument("--buffer_size", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_starts_episodes", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--rmsprop_alpha", type=float, default=0.99)
    p.add_argument("--max_grad_norm", type=float, default=10.0)
    p.add_argument("--target_update_interval_episodes", type=int, default=200)
    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_finish", type=float, default=0.05)
    p.add_argument("--epsilon_anneal_time", type=int, default=50_000)
    p.add_argument("--q_hidden_dim", type=int, default=64)
    p.add_argument("--mixer_hidden_dim", type=int, default=32)
    p.add_argument("--acd_dataset_capacity", type=int, default=4096)
    p.add_argument("--acd_min_episodes", type=int, default=128)
    p.add_argument("--acd_epochs", type=int, default=150)
    p.add_argument("--acd_batch_size", type=int, default=128)
    p.add_argument("--acd_hidden_dim", type=int, default=256)
    p.add_argument("--acd_decoder_hidden_dim", type=int, default=256)
    p.add_argument("--acd_lr", type=float, default=5e-4)
    p.add_argument("--acd_temperature", type=float, default=0.5)
    p.add_argument("--acd_sg_window", type=int, default=11)
    p.add_argument("--acd_sg_order", type=int, default=3)
    # Match the off-policy QMIX/MATD3 baselines: evaluate every 10k
    # environment steps so reward curves have the same temporal resolution.
    p.add_argument("--eval_interval", type=int, default=10_000)
    p.add_argument("--num_eval_episodes", type=int, default=32)
    p.add_argument("--log_interval", type=int, default=10_000)
    return p


def validate_config(args):
    if args.env_name != "MPE":
        raise ValueError("ACD supports only env_name=MPE")
    if args.n_training_threads < 1:
        raise ValueError("n_training_threads must be positive")
    if args.num_agents < 2 or args.episode_length < 3:
        raise ValueError("ACD requires at least two agents and three timesteps")
    if args.num_landmarks is None:
        args.num_landmarks = args.num_agents
    if args.num_landmarks != args.num_agents:
        raise ValueError("navigation requires num_landmarks == num_agents")
    if args.num_env_steps < args.episode_length:
        raise ValueError("num_env_steps must cover at least one policy episode")
    if args.num_env_steps % args.episode_length:
        raise ValueError("num_env_steps must be a multiple of episode_length")
    if args.eval_interval < 1:
        raise ValueError("eval_interval must be positive")
    if args.collect_env_steps is None:
        raw_collect_steps = (args.num_env_steps + 4) // 5
        args.collect_env_steps = ((raw_collect_steps + args.episode_length - 1) // args.episode_length) * args.episode_length
    if args.collect_env_steps < args.episode_length:
        raise ValueError("collect_env_steps must cover at least one collector episode")
    if args.collect_env_steps % args.episode_length:
        raise ValueError("collect_env_steps must be a multiple of episode_length")
    if args.acd_sg_window % 2 != 1 or args.acd_sg_window > args.episode_length:
        raise ValueError("acd_sg_window must be odd and no longer than the episode")
