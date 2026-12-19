"""Entry point for ACD-MARL (ACD)."""
from __future__ import annotations
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from baselines.acd.acd_navigation.config import get_config, validate_config
from baselines.acd.acd_navigation.env import ACDMPEEnv
from baselines.acd.acd_navigation.pipeline import run_collect, run_fit_acd, run_train
from baselines.acd.acd_navigation.utils import Logger, configure_torch_threads, create_run_dir, select_device, set_seeds, write_config


def main(argv=None):
    args = get_config().parse_args(argv); validate_config(args); configure_torch_threads(args.n_training_threads); set_seeds(args.seed); device = select_device(args)
    run_dir = Path(args.model_dir) if args.model_dir else create_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True); (run_dir / "models").mkdir(exist_ok=True); (run_dir / "logs").mkdir(exist_ok=True); write_config(args, run_dir)
    logger = Logger(run_dir); env = eval_env = None
    try:
        env = ACDMPEEnv(args); env.seed(args.seed)
        print(f"[ACD] stage={args.stage} | scenario={args.scenario_name} | agents={env.num_agents} | obs_dim={env.obs_dim} | actions={env.n_actions} | device={device} | results={run_dir}", flush=True)
        if args.stage in ("collect", "all"): run_collect(args, env, device, run_dir, logger)
        if args.stage in ("fit_acd", "all"): run_fit_acd(args, device, run_dir, logger)
        if args.stage in ("train", "all"):
            eval_env = ACDMPEEnv(args); eval_env.seed(args.seed * 50_000 + 10_003)
            run_train(args, env, eval_env, device, run_dir, logger)
    finally:
        if env is not None: env.close()
        if eval_env is not None: eval_env.close()
        logger.close()


if __name__ == "__main__": main()
