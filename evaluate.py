"""Evaluate a saved static navigation baseline run using its recorded configuration."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=('informarl', 'mappo', 'qmix', 'matd3', 'dgn', 'acd'))
    parser.add_argument('--run-dir', type=Path, required=True, help='Training run directory containing models/ and a configuration file')
    parser.add_argument('--seed', type=int, default=0, help='Evaluation environment seed')
    parser.add_argument('--num-episodes', type=int, default=100)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--cuda-device', type=int, default=0)
    cli = parser.parse_args()
    if cli.num_episodes < 1:
        parser.error('--num-episodes must be positive')
    run_dir = cli.run_dir.expanduser().resolve()
    model_dir = run_dir / 'models'
    config_path = run_dir / ('config.json' if cli.method == 'acd' else 'training_args.json')
    if not config_path.is_file() or not model_dir.is_dir():
        parser.error(f'Expected {config_path} and {model_dir}; use a completed training run')
    saved = json.loads(config_path.read_text(encoding='utf-8'))
    algorithm = saved['algorithm_name']
    if algorithm in ('mappo', 'rmappo'):
        actual_method = 'informarl' if saved['env_name'] == 'GraphMPE' else 'mappo'
    else:
        actual_method = algorithm
    if actual_method != cli.method:
        parser.error(f'Saved run belongs to {actual_method}, not {cli.method}')
    if cli.method in ('dgn', 'acd'):
        if cli.device != 'cpu':
            parser.error('The DGN and ACD evaluation scripts currently use CPU')
        script = ROOT / 'scripts' / f'evaluate_{cli.method}_model.py'
        command = [sys.executable, str(script), '--seed', str(cli.seed), '--num-episodes', str(cli.num_episodes), '--output-json', str(cli.output_json.resolve())]
        if cli.method == 'acd':
            command += ['--run-dir', str(run_dir)]
        else:
            command += ['--model-dir', str(model_dir), '--scenario-name', saved['scenario_name'], '--num-agents', str(saved['num_agents']), '--num-obstacles', str(saved['num_obstacles'])]
        raise SystemExit(subprocess.call(command, cwd=ROOT))

    import numpy as np
    import torch
    from utils.evaluation import build_onpolicy_runner, build_offpolicy_runner, close_runner

    if cli.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is not available')
    device = torch.device(f'cuda:{cli.cuda_device}' if cli.device == 'cuda' else 'cpu')
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli.seed)
    torch.set_num_threads(1)
    framework = 'onpolicy' if cli.method in ('informarl', 'mappo') else 'offpolicy'
    resolved = dict(saved)
    resolved.update(seed=cli.seed, model_dir=str(model_dir), use_wandb=False,
                    use_eval=False, n_training_threads=1, n_rollout_threads=1,
                    n_eval_rollout_threads=1, n_render_rollout_threads=1,
                    num_eval_episodes=cli.num_episodes, verbose=False,
                    cuda=cli.device == 'cuda', cuda_device=cli.cuda_device)
    if framework == 'onpolicy':
        resolved.update(use_render=True, save_gifs=False, render_eval=False)
    else:
        resolved.update(disable_logging=True, skip_warmup=True, buffer_size=1, batch_size=1)
    args = argparse.Namespace(**resolved)
    runner = (build_onpolicy_runner if framework == 'onpolicy' else build_offpolicy_runner)(args, device)
    try:
        metrics = runner.evaluate_metrics(cli.num_episodes, deterministic=True)
    finally:
        close_runner(runner, framework)
    payload = dict(method=cli.method, evaluation_seed=cli.seed,
                   num_episodes=cli.num_episodes, run_dir=str(run_dir),
                   resolved_args=resolved, metrics=metrics)
    cli.output_json.parent.mkdir(parents=True, exist_ok=True)
    cli.output_json.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metrics.get('summary_metrics', metrics), indent=2))
    print(f'Saved evaluation to {cli.output_json}')


if __name__ == '__main__':
    main()
