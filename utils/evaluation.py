"""Checkpoint loading helpers adapted from the research evaluation entry point."""
import argparse
from pathlib import Path
from onpolicy.scripts.train_mpe import make_train_env as make_onpolicy_env
from baselines.offpolicy.scripts.train.train_mpe import make_train_env as make_offpolicy_env
from baselines.offpolicy.scripts.train.train_mpe import make_eval_env as make_offpolicy_eval_env
from baselines.offpolicy.utils.util import get_cent_act_dim, get_dim_from_space
OFFPOLICY_REC_ALGOS = {"qmix"}

def build_onpolicy_runner(all_args: argparse.Namespace, device):
    envs = make_onpolicy_env(all_args)
    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": envs,
        "num_agents": all_args.num_agents,
        "device": device,
        "run_dir": all_args.model_dir,
    }
    if all_args.env_name == "GraphMPE":
        from onpolicy.runner.shared.graph_mpe_runner import GMPERunner as Runner
    else:
        from onpolicy.runner.shared.mpe_runner import MPERunner as Runner
    return Runner(config)

def build_offpolicy_policy_info(env, all_args: argparse.Namespace):
    num_agents = all_args.num_agents
    if all_args.share_policy:
        policy_info = {
            "policy_0": {
                "cent_obs_dim": get_dim_from_space(env.share_observation_space[0]),
                "cent_act_dim": get_cent_act_dim(env.action_space),
                "obs_space": env.observation_space[0],
                "share_obs_space": env.share_observation_space[0],
                "act_space": env.action_space[0],
            }
        }

        def policy_mapping_fn(_agent_id):
            return "policy_0"

    else:
        policy_info = {
            f"policy_{agent_id}": {
                "cent_obs_dim": get_dim_from_space(
                    env.share_observation_space[agent_id]
                ),
                "cent_act_dim": get_cent_act_dim(env.action_space),
                "obs_space": env.observation_space[agent_id],
                "share_obs_space": env.share_observation_space[agent_id],
                "act_space": env.action_space[agent_id],
            }
            for agent_id in range(num_agents)
        }

        def policy_mapping_fn(agent_id):
            return f"policy_{agent_id}"

    return policy_info, policy_mapping_fn

def build_offpolicy_runner(all_args: argparse.Namespace, device):
    env = make_offpolicy_env(all_args)
    if all_args.algorithm_name in OFFPOLICY_REC_ALGOS:
        from baselines.offpolicy.runner.rnn.mpe_runner import MPERunner as Runner

        eval_env = env
    else:
        from baselines.offpolicy.runner.mlp.mpe_runner import MPERunner as Runner

        eval_env = make_offpolicy_eval_env(all_args)

    policy_info, policy_mapping_fn = build_offpolicy_policy_info(env, all_args)
    config = {
        "args": all_args,
        "policy_info": policy_info,
        "policy_mapping_fn": policy_mapping_fn,
        "env": env,
        "eval_env": eval_env,
        "num_agents": all_args.num_agents,
        "device": device,
        "use_same_share_obs": getattr(all_args, "use_same_share_obs", True),
        "run_dir": Path(all_args.model_dir).parent,
    }
    return Runner(config)

def close_runner(runner, framework: str):
    if framework in {"onpolicy"}:
        runner.envs.close()
        if runner.eval_envs is not runner.envs:
            runner.eval_envs.close()
        return
    runner.env.close()
    if runner.eval_env is not runner.env:
        runner.eval_env.close()
    if getattr(runner, "writter", None) is not None:
        runner.writter.close()
