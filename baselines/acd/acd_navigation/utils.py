"""I/O, deterministic sampling, metrics, and preprocessing helpers."""
from __future__ import annotations
import json, random
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

_METRICS_PATH = Path(__file__).resolve().parents[3] / "utils" / "eval_metrics.py"
_METRICS_SPEC = importlib.util.spec_from_file_location("informarl_eval_metrics", _METRICS_PATH)
_METRICS = importlib.util.module_from_spec(_METRICS_SPEC)
_METRICS_SPEC.loader.exec_module(_METRICS)
build_episode_metrics = _METRICS.build_episode_metrics
summarize_episode_metrics = _METRICS.summarize_episode_metrics


def set_seeds(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def configure_torch_threads(n_training_threads):
    torch.set_num_threads(n_training_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits this setting only before parallel work has started.
        pass


def select_device(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if args.device == "cpu" or not torch.cuda.is_available(): return torch.device("cpu")
    return torch.device(f"cuda:{args.cuda_device}")


def create_run_dir(args):
    root = Path("baselines/acd/results/MPE") / args.scenario_name / "acd" / args.experiment_name
    root.mkdir(parents=True, exist_ok=True)
    if args.run_id is None:
        ids = [int(p.name[3:]) for p in root.glob("run*") if p.name[3:].isdigit()]
        run_id = max(ids, default=0) + 1
    else: run_id = args.run_id
    path = root / f"run{run_id}"
    if path.exists() and any(path.iterdir()) and not args.overwrite_run:
        raise FileExistsError(f"{path} exists; use --overwrite_run to reuse it")
    path.mkdir(parents=True, exist_ok=True); (path / "models").mkdir(exist_ok=True); (path / "logs").mkdir(exist_ok=True)
    return path


def write_config(args, run_dir):
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True) + "\n")


class Logger:
    def __init__(self, run_dir): self.writer = SummaryWriter(str(run_dir / "logs")); self.run_dir = run_dir; self.scalars = {}
    def log(self, values, step):
        for key, value in values.items():
            if isinstance(value, (int, float, np.floating)): self.writer.add_scalar(key, float(value), step); self.scalars[key] = float(value)
    def close(self):
        (self.run_dir / "logs" / "summary.json").write_text(json.dumps(self.scalars, indent=2, sort_keys=True) + "\n"); self.writer.close()


class Reservoir:
    def __init__(self, capacity, seed): self.capacity = capacity; self.items = []; self.seen = 0; self.rng = np.random.RandomState(seed)
    def add(self, item):
        self.seen += 1
        if len(self.items) < self.capacity: self.items.append(item); return
        index = self.rng.randint(self.seen)
        if index < self.capacity: self.items[index] = item
    def __len__(self): return len(self.items)


def savitzky_golay(values, window, order):
    """Zero-order Savitzky-Golay smoothing without a SciPy dependency."""
    if window <= 1: return values.copy()
    half = window // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    coefficients = np.linalg.pinv(np.vander(x, order + 1, increasing=True))[0]
    padded = np.pad(values, ((0, 0), (0, 0), (half, half), (0, 0)), mode="reflect")
    out = np.empty_like(values, dtype=np.float32)
    for t in range(values.shape[2]): out[:, :, t] = np.tensordot(padded[:, :, t:t + window], coefficients, axes=([2], [0]))
    return out


def make_acd_data(obs, rewards, window, order, indices=None, stats=None):
    # obs [E,T,N,D], rewards [E,T]. ACD's final node is the team reward.
    obs = np.asarray(obs, dtype=np.float32); rewards = np.asarray(rewards, dtype=np.float32)
    if indices is not None: obs, rewards = obs[indices], rewards[indices]
    smooth = savitzky_golay(obs.transpose(0, 2, 1, 3), window, order)
    reward = savitzky_golay(rewards[:, None, :, None], window, order)
    reward_node = np.zeros((len(obs), 1, obs.shape[1], obs.shape[-1]), dtype=np.float32)
    reward_node[..., 0] = reward[..., 0]
    data = np.concatenate([smooth, reward_node], axis=1)
    if stats is None:
        mean = data.mean(axis=(0, 2), keepdims=True); std = data.std(axis=(0, 2), keepdims=True).clip(1e-6)
        stats = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    return (data - stats["mean"]) / stats["std"], stats


def episode_metrics(infos, team_reward, per_agent_reward, args, collision_pairs):
    env_infos = {}
    for agent_info in infos:
        agent = agent_info.get("Agent_id")
        if agent is None: continue
        prefix = f"agent{agent}"
        for source, target in (("Time_req_to_goal", "time_to_goal"), ("Dist_to_goal", "dist_to_goal"), ("Num_agent_collisions", "num_agent_collisions"), ("Num_obst_collisions", "num_obstacle_collisions")):
            if source in agent_info: env_infos[f"{prefix}/{target}"] = [agent_info[source]]
    return build_episode_metrics(env_infos, team_reward, np.asarray(per_agent_reward, dtype=np.float32), args.episode_length, 0.1, args.num_agents, args.min_dist_thresh, len(collision_pairs))


def summarize_evaluation(episodes): return summarize_episode_metrics(episodes)
