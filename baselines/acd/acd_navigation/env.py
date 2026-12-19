"""Private-RNG MPE adapter using identity-preserving communication observations."""
from __future__ import annotations
import copy
import numpy as np
from multiagent.custom_scenarios import load
from multiagent.environment import MultiAgentOffPolicyEnv


class ACDMPEEnv:
    _SCENARIOS = {"navigation": "navigation_comm_masked"}

    def __init__(self, args):
        self.args = args
        module = load(self._SCENARIOS[args.scenario_name] + ".py")
        self.scenario = module.Scenario()
        scenario_args = copy.copy(args)
        scenario_args.obs_type = "local"
        scenario_args.num_nbd_entities = 0
        scenario_args.use_comm = False
        caller_state = np.random.get_state()
        try:
            self.world = self.scenario.make_world(args=scenario_args)
        finally:
            np.random.set_state(caller_state)
        self._rng_state = np.random.RandomState(0).get_state()
        self.env = MultiAgentOffPolicyEnv(
            world=self.world, reset_callback=self.scenario.reset_world,
            reward_callback=self.scenario.reward, observation_callback=self.scenario.observation,
            info_callback=getattr(self.scenario, "info_callback", None),
            done_callback=self.scenario.done if args.use_dones else None,
            shared_viewer=False, scenario_name=args.scenario_name)
        self.num_agents = self.env.num_agents
        self.n_actions = int(self.env.action_space[0].n)
        self.obs_dim = int(self.env.observation_space[0].shape[0])

    def seed(self, seed):
        self._rng_state = np.random.RandomState(seed).get_state()

    def _private(self, fn):
        caller = np.random.get_state(); np.random.set_state(self._rng_state)
        try:
            result = fn(); self._rng_state = np.random.get_state(); return result
        finally:
            np.random.set_state(caller)

    def reset(self):
        return np.asarray(self._private(self.env.reset), dtype=np.float32)

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.num_agents,) or np.any(actions < 0) or np.any(actions >= self.n_actions):
            raise ValueError("actions must be one valid discrete action per agent")
        onehot = np.eye(self.n_actions, dtype=np.float32)[actions]
        obs, rewards, dones, infos = self._private(lambda: self.env.step(onehot))
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        # MPE's cooperative wrapper repeats the summed team reward for every agent.
        return np.asarray(obs, dtype=np.float32), float(rewards[0]), bool(np.asarray(dones).all()), infos

    def close(self):
        self.env.close()
