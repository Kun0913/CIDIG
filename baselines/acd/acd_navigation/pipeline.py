"""The three-stage paper-style ACD-MARL training pipeline."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .models import RecurrentQ, QMixer, ACDModel
from .utils import Reservoir, make_acd_data, episode_metrics, summarize_evaluation


class EpisodeBuffer:
    def __init__(self, capacity, seed): self.capacity = capacity; self.items = []; self.rng = np.random.RandomState(seed)
    def add(self, episode):
        if len(self.items) < self.capacity: self.items.append(episode)
        else: self.items[self.rng.randint(len(self.items))] = episode
    def sample(self, size):
        idx = self.rng.choice(len(self.items), size=size, replace=False)
        return {key: np.stack([self.items[i][key] for i in idx]) for key in self.items[0]}
    def __len__(self): return len(self.items)


def epsilon(args, steps):
    frac = min(1.0, steps / max(1, args.epsilon_anneal_time))
    return args.epsilon_start + frac * (args.epsilon_finish - args.epsilon_start)


def collect_episode(env, action_fn, episode_length, evaluate=False):
    obs = env.reset(); observations = [obs]; actions = []; rewards = []; final_infos = []; individual = np.zeros(env.num_agents, dtype=np.float32); pairs = set()
    for _ in range(episode_length):
        action = action_fn(obs, evaluate); next_obs, reward, done, infos = env.step(action)
        actions.append(action); rewards.append(reward); observations.append(next_obs); final_infos = infos
        for info in infos:
            agent = info.get("Agent_id")
            if agent is not None:
                individual[int(agent)] += float(info.get("individual_reward", 0.0))
                for other in info.get("CollidingAgents", []): pairs.add(tuple(sorted((int(agent), int(other)))))
        obs = next_obs
        if done: break
    # CIDIG normally uses non-terminal fixed horizons; retain a valid padded sequence if dones are enabled.
    while len(actions) < episode_length:
        actions.append(np.zeros(env.num_agents, dtype=np.int64)); rewards.append(0.0); observations.append(np.zeros_like(observations[-1]))
    return {"obs": np.asarray(observations, dtype=np.float32), "actions": np.asarray(actions, dtype=np.int64), "rewards": np.asarray(rewards, dtype=np.float32), "final_infos": final_infos, "individual_rewards": individual, "pairs": pairs}


class QMIXCollector:
    def __init__(self, args, obs_dim, actions, device):
        self.args, self.device, self.actions, self.agents = args, device, actions, args.num_agents
        self.q = RecurrentQ(obs_dim, actions, args.q_hidden_dim).to(device); self.target_q = RecurrentQ(obs_dim, actions, args.q_hidden_dim).to(device); self.target_q.load_state_dict(self.q.state_dict())
        state_dim = obs_dim * args.num_agents
        self.mixer = QMixer(args.num_agents, state_dim, args.mixer_hidden_dim).to(device); self.target_mixer = QMixer(args.num_agents, state_dim, args.mixer_hidden_dim).to(device); self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.optim = torch.optim.RMSprop(list(self.q.parameters()) + list(self.mixer.parameters()), lr=args.lr, alpha=args.rmsprop_alpha)

    def actions_for(self, obs, eps, evaluate=False):
        obs_t = torch.as_tensor(obs, device=self.device).float(); last = torch.zeros(len(obs), self.actions, device=self.device); hidden = torch.zeros(len(obs), self.args.q_hidden_dim, device=self.device)
        # The action caller owns recurrent state; this fallback is only used for single-step eval initialization.
        with torch.no_grad(): q, _ = self.q(obs_t, last, hidden)
        result = q.argmax(-1).cpu().numpy()
        if not evaluate:
            random = np.random.random(len(result)) < eps; result[random] = np.random.randint(self.actions, size=random.sum())
        return result

    def rollout_action_fn(self, eps):
        hidden = torch.zeros(self.agents, self.args.q_hidden_dim, device=self.device); last = torch.zeros(self.agents, self.actions, device=self.device)
        def choose(obs, evaluate=False):
            nonlocal hidden, last
            with torch.no_grad(): q, hidden = self.q(torch.as_tensor(obs, device=self.device).float(), last, hidden)
            action = q.argmax(-1).cpu().numpy()
            if not evaluate:
                mask = np.random.random(self.agents) < eps; action[mask] = np.random.randint(self.actions, size=mask.sum())
            last = F.one_hot(torch.as_tensor(action, device=self.device), self.actions).float(); return action
        return choose

    def _unroll(self, network, obs, actions):
        b, t1, n, _ = obs.shape; hidden = torch.zeros(b * n, self.args.q_hidden_dim, device=self.device); last = torch.zeros(b, n, self.actions, device=self.device); outputs = []
        for t in range(t1):
            q, hidden = network(obs[:, t].reshape(b * n, -1), last.reshape(b * n, -1), hidden); outputs.append(q.view(b, n, -1))
            if t < actions.shape[1]: last = F.one_hot(actions[:, t], self.actions).float()
        return torch.stack(outputs, 1)

    def train(self, batch):
        obs = torch.as_tensor(batch["obs"], device=self.device).float(); actions = torch.as_tensor(batch["actions"], device=self.device).long(); rewards = torch.as_tensor(batch["rewards"], device=self.device).float()
        q = self._unroll(self.q, obs, actions); target = self._unroll(self.target_q, obs, actions)
        chosen = q[:, :-1].gather(-1, actions.unsqueeze(-1)).squeeze(-1); next_q = target[:, 1:].max(-1).values
        state, next_state = obs[:, :-1].flatten(2), obs[:, 1:].flatten(2)
        total = self.mixer(chosen, state).squeeze(-1)
        with torch.no_grad():
            target_total = self.target_mixer(next_q, next_state).squeeze(-1)
            y = rewards + self.args.gamma * target_total
        loss = F.mse_loss(total, y); self.optim.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(list(self.q.parameters()) + list(self.mixer.parameters()), self.args.max_grad_norm); self.optim.step(); return float(loss.item())

    def state_dict(self): return {"q": self.q.state_dict(), "target_q": self.target_q.state_dict(), "mixer": self.mixer.state_dict(), "target_mixer": self.target_mixer.state_dict()}


class IndependentLearner:
    def __init__(self, args, obs_dim, actions, acd, acd_stats, device):
        self.args, self.device, self.actions, self.acd, self.stats = args, device, actions, acd, acd_stats
        self.q = [RecurrentQ(obs_dim, actions, args.q_hidden_dim).to(device) for _ in range(args.num_agents)]
        self.target = [RecurrentQ(obs_dim, actions, args.q_hidden_dim).to(device) for _ in range(args.num_agents)]
        for target, q in zip(self.target, self.q): target.load_state_dict(q.state_dict())
        self.optim = [torch.optim.RMSprop(net.parameters(), lr=args.lr, alpha=args.rmsprop_alpha) for net in self.q]

    def rollout_action_fn(self, eps):
        hidden = [torch.zeros(1, self.args.q_hidden_dim, device=self.device) for _ in self.q]; last = [torch.zeros(1, self.actions, device=self.device) for _ in self.q]
        def choose(obs, evaluate=False):
            chosen = []
            for i, network in enumerate(self.q):
                with torch.no_grad(): values, hidden[i] = network(torch.as_tensor(obs[i:i+1], device=self.device).float(), last[i], hidden[i])
                action = int(values.argmax(-1).item())
                if not evaluate and np.random.random() < eps: action = np.random.randint(self.actions)
                last[i] = F.one_hot(torch.tensor([action], device=self.device), self.actions).float(); chosen.append(action)
            return np.asarray(chosen, dtype=np.int64)
        return choose

    def _unroll_agent(self, network, obs, actions, agent):
        b, t1 = obs.shape[:2]; hidden = torch.zeros(b, self.args.q_hidden_dim, device=self.device); last = torch.zeros(b, self.actions, device=self.device); qvalues = []
        for t in range(t1):
            q, hidden = network(obs[:, t, agent], last, hidden); qvalues.append(q)
            if t < actions.shape[1]: last = F.one_hot(actions[:, t, agent], self.actions).float()
        return torch.stack(qvalues, 1)

    def train(self, batch):
        obs_np, reward_np = batch["obs"][:, :-1], batch["rewards"]
        acd_data, _ = make_acd_data(obs_np, reward_np, self.args.acd_sg_window, self.args.acd_sg_order, stats=self.stats)
        with torch.no_grad(): gates, probabilities = self.acd.causal_gate(torch.as_tensor(acd_data, device=self.device).float())
        obs = torch.as_tensor(batch["obs"], device=self.device).float(); actions = torch.as_tensor(batch["actions"], device=self.device).long(); rewards = torch.as_tensor(reward_np, device=self.device).float(); losses = []
        for agent, (net, target, opt) in enumerate(zip(self.q, self.target, self.optim)):
            q = self._unroll_agent(net, obs, actions, agent); target_q = self._unroll_agent(target, obs, actions, agent)
            chosen = q[:, :-1].gather(-1, actions[:, :, agent:agent+1]).squeeze(-1); nxt = target_q[:, 1:].max(-1).values
            gated = torch.where(rewards > 0, rewards * gates[:, agent:agent+1], rewards)
            loss = F.mse_loss(chosen, gated + self.args.gamma * nxt); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), self.args.max_grad_norm); opt.step(); losses.append(float(loss.item()))
        return {"loss/independent_td": float(np.mean(losses)), "acd/gate_rate": float(gates.mean().item()), "acd/mean_probability": float(probabilities.mean().item())}

    def state_dict(self): return {"q": [net.state_dict() for net in self.q], "target": [net.state_dict() for net in self.target]}


def collector_budget(args): return args.collect_env_steps


def total_env_steps(args): return collector_budget(args) + args.num_env_steps


def run_collect(args, env, device, run_dir, logger):
    budget = collector_budget(args); collector = QMIXCollector(args, env.obs_dim, env.n_actions, device); replay = EpisodeBuffer(args.buffer_size, args.seed); samples = Reservoir(args.acd_dataset_capacity, args.seed + 17); steps = episodes = 0
    last_log, last_loss = -args.log_interval, None
    print(f"[ACD][collect] start | budget={budget:,} env_steps | episode_length={args.episode_length} | batch={args.batch_size}", flush=True)
    while steps < budget:
        episode = collect_episode(env, collector.rollout_action_fn(epsilon(args, steps)), args.episode_length); compact = {k: episode[k] for k in ("obs", "actions", "rewards")}; replay.add(compact); steps += args.episode_length; episodes += 1
        if np.any(episode["rewards"] > 0): samples.add(compact)
        if len(replay) >= max(args.batch_size, args.learning_starts_episodes):
            last_loss = collector.train(replay.sample(args.batch_size)); logger.log({"collect/qmix_td_loss": last_loss, "collect/eligible_episodes": len(samples)}, steps)
        if steps - last_log >= args.log_interval or steps >= budget:
            loss_text = "warmup" if last_loss is None else f"{last_loss:.5f}"
            print(f"[ACD][collect] {steps:,}/{budget:,} ({steps / budget:.1%}) | episodes={episodes} | epsilon={epsilon(args, steps):.3f} | return={episode['rewards'].sum():.3f} | qmix_loss={loss_text} | positive_episodes={len(samples)}", flush=True)
            last_log = steps
        if episodes % args.target_update_interval_episodes == 0:
            collector.target_q.load_state_dict(collector.q.state_dict()); collector.target_mixer.load_state_dict(collector.mixer.state_dict())
    if len(samples.items) < args.acd_min_episodes:
        raise RuntimeError(f"Only {len(samples.items)} positive-reward episodes collected; need {args.acd_min_episodes}. Increase collector budget or lower --acd_min_episodes explicitly.")
    np.savez_compressed(run_dir / "acd_dataset.npz", obs=np.stack([item["obs"][:-1] for item in samples.items]), rewards=np.stack([item["rewards"] for item in samples.items]))
    torch.save(collector.state_dict(), run_dir / "models" / "qmix_collector.pt")
    meta = {"collector_env_steps": steps, "eligible_episodes": len(samples.items), "reservoir_seen": samples.seen, "policy_env_steps": args.num_env_steps, "total_env_steps": total_env_steps(args)}
    (run_dir / "collector_metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); return meta


def run_fit_acd(args, device, run_dir, logger):
    file = run_dir / "acd_dataset.npz"
    if not file.exists(): raise FileNotFoundError(f"Missing {file}; run --stage collect first")
    loaded = np.load(file); obs, rewards = loaded["obs"], loaded["rewards"]; count = len(obs); rng = np.random.RandomState(args.seed); order = rng.permutation(count); n_train, n_val = max(1, int(.8 * count)), max(1, int(.1 * count)); train_i, val_i = order[:n_train], order[n_train:n_train+n_val]
    train_data, stats = make_acd_data(obs, rewards, args.acd_sg_window, args.acd_sg_order, train_i); val_data, _ = make_acd_data(obs, rewards, args.acd_sg_window, args.acd_sg_order, val_i, stats)
    model = ACDModel(args.num_agents + 1, obs.shape[-1], args.acd_hidden_dim, args.acd_decoder_hidden_dim).to(device); optim = torch.optim.Adam(model.parameters(), lr=args.acd_lr); best = float("inf"); best_state = None
    def loss_for(array, train):
        tensor = torch.as_tensor(array, device=device).float(); prediction, logits = model(tensor, args.acd_temperature, hard=train); recon = F.mse_loss(prediction, tensor[:, :, 1:]); prob = logits.softmax(-1)[..., 1]; sparsity = prob.mean(); return recon + 1e-3 * sparsity, recon, sparsity
    print(f"[ACD][fit] start | trajectories={count} | train={len(train_i)} | validation={len(val_i)} | epochs={args.acd_epochs} | batch={args.acd_batch_size}", flush=True)
    progress_interval = max(1, args.acd_epochs // 10)
    for epoch in range(args.acd_epochs):
        batch = train_data[rng.choice(len(train_data), min(args.acd_batch_size, len(train_data)), replace=False)]; model.train(); loss, recon, sparse = loss_for(batch, True); optim.zero_grad(); loss.backward(); optim.step()
        model.eval();
        with torch.no_grad(): val_loss, val_recon, val_sparse = loss_for(val_data, False)
        logger.log({"acd/train_loss": float(loss.item()), "acd/val_loss": float(val_loss.item()), "acd/val_reconstruction": float(val_recon.item()), "acd/edge_density": float(val_sparse.item())}, epoch)
        if epoch == 0 or (epoch + 1) % progress_interval == 0 or epoch + 1 == args.acd_epochs:
            print(f"[ACD][fit] epoch={epoch + 1}/{args.acd_epochs} | train_loss={loss.item():.5f} | val_loss={val_loss.item():.5f} | val_recon={val_recon.item():.5f} | edge_density={val_sparse.item():.4f}", flush=True)
        if val_loss.item() < best: best = val_loss.item(); best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": best_state, "stats": stats, "obs_dim": int(obs.shape[-1]), "nodes": args.num_agents + 1, "best_val_loss": best}, run_dir / "models" / "acd.pt")
    print(f"[ACD][fit] complete | best_val_loss={best:.5f} | checkpoint={run_dir / 'models' / 'acd.pt'}", flush=True)
    return {"acd_best_val_loss": best, "acd_dataset_episodes": count}


def load_acd(args, device, run_dir):
    checkpoint = torch.load(run_dir / "models" / "acd.pt", map_location=device); model = ACDModel(checkpoint["nodes"], checkpoint["obs_dim"], args.acd_hidden_dim, args.acd_decoder_hidden_dim).to(device); model.load_state_dict(checkpoint["model"]); model.eval(); return model, checkpoint["stats"]


def evaluate(args, env, learner):
    records = []
    for _ in range(args.num_eval_episodes):
        episode = collect_episode(env, learner.rollout_action_fn(0.0), args.episode_length, evaluate=True)
        records.append(episode_metrics(episode["final_infos"], float(episode["rewards"].sum()), episode["individual_rewards"], args, episode["pairs"]))
    return summarize_evaluation(records)


def run_train(args, env, eval_env, device, run_dir, logger):
    acd, stats = load_acd(args, device, run_dir); learner = IndependentLearner(args, env.obs_dim, env.n_actions, acd, stats, device); replay = EpisodeBuffer(args.buffer_size, args.seed + 29); budget = args.num_env_steps; steps = episodes = 0; last_eval = last_log = 0; last_eval_metrics = None; last_train_info = None; reward_sum = 0.0; reward_count = 0
    print(f"[ACD][train] start | budget={budget:,} env_steps | agents={args.num_agents} | independent_q=GRU({args.q_hidden_dim})", flush=True)
    while steps < budget:
        episode = collect_episode(env, learner.rollout_action_fn(epsilon(args, steps)), args.episode_length); replay.add({k: episode[k] for k in ("obs", "actions", "rewards")}); steps += args.episode_length; episodes += 1; reward_sum += float(episode["rewards"].sum()); reward_count += 1
        if len(replay) >= max(args.batch_size, args.learning_starts_episodes):
            last_train_info = learner.train(replay.sample(args.batch_size)); logger.log(last_train_info, steps)
        if steps - last_log >= args.log_interval or steps >= budget:
            if last_train_info is None: loss_text, gate_text = "warmup", "n/a"
            else: loss_text, gate_text = f"{last_train_info['loss/independent_td']:.5f}", f"{last_train_info['acd/gate_rate']:.3f}"
            average_reward = reward_sum / reward_count
            logger.log({"average_episode_rewards": average_reward}, collector_budget(args) + steps)
            print(f"[ACD][train] {steps:,}/{budget:,} ({steps / budget:.1%}) | episodes={episodes} | epsilon={epsilon(args, steps):.3f} | return={episode['rewards'].sum():.3f} | td_loss={loss_text} | gate_rate={gate_text}", flush=True)
            last_log = steps; reward_sum = 0.0; reward_count = 0
        if episodes % args.target_update_interval_episodes == 0:
            for source, target in zip(learner.q, learner.target): target.load_state_dict(source.state_dict())
        if eval_env is not None and steps - last_eval >= args.eval_interval:
            metrics = evaluate(args, eval_env, learner); logger.log({"eval_average_episode_rewards": metrics["average_episode_reward"], "eval_team_terminal_success_rate": metrics["team_terminal_success_rate"]}, collector_budget(args) + steps); last_eval = steps; last_eval_metrics = metrics
            print(f"[ACD][eval] total_steps={collector_budget(args) + steps:,} | return={metrics['average_episode_reward']:.3f} | terminal_success={metrics['team_terminal_success_rate']:.3f} | hit_once_success={metrics['team_hit_once_success_rate']:.3f}", flush=True)
    if eval_env is None:
        final = {}
    elif last_eval == steps:
        final = last_eval_metrics
    else:
        final = evaluate(args, eval_env, learner)
        logger.log({"eval_average_episode_rewards": final["average_episode_reward"], "eval_team_terminal_success_rate": final["team_terminal_success_rate"]}, total_env_steps(args))
    (run_dir / "evaluation.json").write_text(json.dumps(final, indent=2, sort_keys=True) + "\n"); torch.save(learner.state_dict(), run_dir / "models" / "acd_independent_q.pt")
    print(f"[ACD][train] complete | policy_steps={args.num_env_steps:,} | total_steps={total_env_steps(args):,} | return={final.get('average_episode_reward', 0.0):.3f} | terminal_success={final.get('team_terminal_success_rate', 0.0):.3f}", flush=True)
    return final
