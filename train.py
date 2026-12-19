"""Portable training entry point for six baselines on static MPE navigation."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TASKS = {
    'static_7a3o': (7, 3, 5_000_000),
    'static_10a3o': (10, 3, 5_000_000),
    'static_10a5o': (10, 5, 5_000_000),
}
METHODS = ('informarl', 'mappo', 'qmix', 'matd3', 'dgn', 'acd')


def build_command(args, extra):
    agents, obstacles, steps = TASKS[args.task]
    scenario = 'navigation'
    if args.observation == 'global':
        scenario_flags = ['--obs_type', 'global']
    elif args.method in ('mappo', 'qmix', 'matd3'):
        scenario += '_comm_masked'
        scenario_flags = []
    else:
        scenario_flags = []
    experiment = args.method.upper() + ('_GLOBAL' if args.observation == 'global' else '')
    flags = scenario_flags + ['--seed', str(args.seed), '--num_agents', str(agents),
             '--num_landmarks', str(agents), '--num_obstacles', str(obstacles),
             '--episode_length', '25', '--num_env_steps', str(args.steps or steps),
             '--max_edge_dist', '1.0', '--n_training_threads', '1',
             '--experiment_name', experiment]
    if args.method in ('informarl', 'mappo'):
        entry = 'onpolicy/scripts/train_mpe.py'
        graph = args.method != 'mappo'
        lr, epochs = ('7e-4', '10')
        scenario = 'navigation_graph' if graph else scenario
        flags += ['--env_name', 'GraphMPE' if graph else 'MPE',
                  '--algorithm_name', 'rmappo' if graph else 'mappo',
                  '--n_rollout_threads', str(args.rollout_threads),
                  '--num_mini_batch', '1', '--ppo_epoch', epochs,
                  '--use_valuenorm', '--use_popart', '--use_ReLU',
                  '--gain', '0.01', '--lr', lr, '--critic_lr', lr]
        if graph:
            flags += ['--graph_feat_type', 'relative', '--use_cent_obs', 'False',
                      '--auto_mini_batch_size', '--target_mini_batch_size',
                      str(min(128, args.rollout_threads * 25 * agents))]
        else:
            # The inherited store_false option disables the recurrent actor.
            flags += ['--use_recurrent_policy']
    elif args.method in ('qmix', 'matd3'):
        entry = 'baselines/offpolicy/scripts/train/train_mpe.py'
        flags += ['--env_name', 'MPE', '--algorithm_name', args.method,
                  '--n_rollout_threads', '1', '--use_soft_update', '--lr', '7e-4',
                  '--hard_update_interval_episode', '200']
        flags += ['--use_reward_normalization']
        if args.method == 'matd3':
            flags += ['--actor_train_interval_step', '1']
    elif args.method == 'dgn':
        entry = 'baselines/dgn/dgn_navigation/main.py'
        scenario = 'navigation_dgn'
        flags += ['--env_name', 'MPE', '--algorithm_name', 'dgn',
                  '--model_name', 'dgn', '--graph_feat_type', 'relative']
    else:
        entry = 'baselines/acd/acd_navigation/main.py'
        flags += ['--stage', 'all', '--device', args.device]
    flags += ['--scenario_name', scenario]
    if args.device == 'cpu' and args.method != 'acd':
        flags += ['--cuda']
    if args.wandb:
        if args.method == 'acd':
            raise ValueError('ACD uses its own local logger; --wandb is not supported.')
        flags += ['--use_wandb']
    if extra and extra[0] == '--':
        extra = extra[1:]
    return [sys.executable, '-u', str(ROOT / entry)] + flags + extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, default='informarl')
    parser.add_argument('--task', choices=TASKS, default='static_7a3o')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--observation', choices=('local', 'global'), default='local',
                        help='Global observations are available for MAPPO, QMIX and MATD3')
    parser.add_argument('--rollout-threads', type=int, default=128)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('extra', nargs=argparse.REMAINDER, help='Pass native options after --')
    args = parser.parse_args()
    if args.steps is not None and (args.steps < 25 or args.steps % 25):
        parser.error('--steps must be a positive multiple of 25')
    if args.rollout_threads < 1:
        parser.error('--rollout-threads must be positive')
    if args.observation == 'global' and args.method not in ('mappo', 'qmix', 'matd3'):
        parser.error('--observation global requires mappo, qmix or matd3')
    if args.device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            parser.error('CUDA was requested but is not available')
    try:
        command = build_command(args, args.extra)
    except ValueError as error:
        parser.error(str(error))
    print(subprocess.list2cmdline(command) if os.name == 'nt' else shlex.join(command), flush=True)
    if not args.dry_run:
        raise SystemExit(subprocess.call(command, cwd=ROOT))


if __name__ == '__main__':
    main()
