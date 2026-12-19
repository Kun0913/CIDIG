import gym
from gym import spaces
import numpy as np
import math
import random
from collections import deque
from typing import Callable, List, Tuple, Dict, Union, Optional
from multiagent.core import World, Agent
from multiagent.multi_discrete import MultiDiscrete

# update bounds to center around agent
cam_range = 2

MPE_RENDER_COLORS = {
    "agent": np.array([0.35, 0.35, 0.85]),
    "landmark": np.array([0.15, 0.85, 0.15]),
    "obstacle": np.array([0.25, 0.25, 0.25]),
}
def resolve_render_style(style: str, scenario_name: str) -> str:
    """Resolve the renderer style without changing environment semantics."""
    if style not in {"auto", "legacy", "mpe"}:
        raise ValueError(
            f"Unknown render style {style!r}; expected auto, legacy or mpe"
        )
    if style != "auto":
        return style
    if scenario_name == "navigation_graph":
        return "mpe"
    return "legacy"


# environment for all agents in the multiagent world
# currently code assumes that no agents will be created/destroyed at runtime!
class MultiAgentBaseEnv(gym.Env):
    """
    Base environment for all multi-agent environments
    """

    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        self.world = world
        self.world_length = self.world.world_length
        self.current_step = 0
        self.agents = self.world.policy_agents

        # set required vectorized gym env property
        self.n = len(world.policy_agents)
        self.num_agents = len(
            world.policy_agents
        )  # for compatibility with offpolicy baseline envs
        # scenario callbacks
        self.reset_callback = reset_callback
        self.reward_callback = reward_callback
        self.observation_callback = observation_callback
        self.info_callback = info_callback
        self.done_callback = done_callback
        self.scenario_name = scenario_name
        # environment parameters
        # self.discrete_action_space = True
        self.discrete_action_space = discrete_action

        # if true, action is a number 0...N,
        # otherwise action is a one-hot N-dimensional vector
        self.discrete_action_input = False
        # if true, even the action is continuous,
        # action will be performed discretely
        self.force_discrete_action = (
            world.discrete_action if hasattr(world, "discrete_action") else False
        )
        # if true, every agent has the same reward
        self.shared_reward = (
            world.collaborative if hasattr(world, "collaborative") else False
        )
        self.time = 0

        # configure spaces
        self.action_space = []
        self.observation_space = []
        self.share_observation_space = (
            []
        )  # adding this for compatibility with MAPPO code
        share_obs_dim = 0
        for agent in self.agents:
            total_action_space = []

            # physical action space
            if self.discrete_action_space:
                u_action_space = spaces.Discrete(world.dim_p * 2 + 1)
            else:
                u_action_space = spaces.Box(
                    low=-agent.u_range,
                    high=+agent.u_range,
                    shape=(world.dim_p,),
                    dtype=np.float32,
                )
            if agent.movable:
                total_action_space.append(u_action_space)

            # communication action space
            if self.discrete_action_space:
                c_action_space = spaces.Discrete(world.dim_c)
            else:
                c_action_space = spaces.Box(
                    low=0.0, high=1.0, shape=(world.dim_c,), dtype=np.float32
                )

            if not agent.silent:
                total_action_space.append(c_action_space)
            # total action space
            if len(total_action_space) > 1:
                # all action spaces are discrete,
                # so simplify to MultiDiscrete action space
                if all(
                    [
                        isinstance(act_space, spaces.Discrete)
                        for act_space in total_action_space
                    ]
                ):
                    act_space = MultiDiscrete(
                        [[0, act_space.n - 1] for act_space in total_action_space]
                    )
                else:
                    act_space = spaces.Tuple(total_action_space)
                self.action_space.append(act_space)
            else:
                self.action_space.append(total_action_space[0])

            # observation space
            # for original MPE Envs like simple_spread, simple_reference, etc.
            if "simple" in self.scenario_name:
                obs_dim = len(observation_callback(agent=agent, world=self.world))
            else:
                obs_dim = len(observation_callback(agent=agent, world=self.world))
            share_obs_dim += obs_dim
            self.observation_space.append(
                spaces.Box(
                    low=-np.inf, high=+np.inf, shape=(obs_dim,), dtype=np.float32
                )
            )

            agent.action.c = np.zeros(self.world.dim_c)

        self.share_observation_space = [
            spaces.Box(
                low=-np.inf, high=+np.inf, shape=(share_obs_dim,), dtype=np.float32
            )
            for _ in range(self.n)
        ]

        # rendering
        self.shared_viewer = shared_viewer
        if self.shared_viewer:
            self.viewers = [None]
        else:
            self.viewers = [None] * self.n
        self.render_style = resolve_render_style("auto", self.scenario_name)
        self.render_trails = False
        self.render_trail_length = 15
        self.render_show_graph = self.render_style == "legacy"
        self.render_legend = self.render_style == "mpe"
        self.render_world_size = getattr(world, "render_world_size", None)
        self.render_size = 700
        self._reset_render()

    def configure_render(
        self,
        style: str = "auto",
        trails: Union[str, bool] = "auto",
        trail_length: int = 15,
        show_graph: bool = False,
        legend: bool = True,
        world_size: Optional[float] = None,
        render_size: int = 700,
    ) -> None:
        """Configure scenario visuals while preserving the existing render API."""
        resolved_style = resolve_render_style(style, self.scenario_name)
        if trails == "auto":
            resolved_trails = False
        elif isinstance(trails, bool):
            resolved_trails = trails
        elif trails in {"on", "off"}:
            resolved_trails = trails == "on"
        else:
            raise ValueError("trails must be 'auto', 'on', 'off', or a boolean")
        if trail_length < 2:
            raise ValueError("trail_length must be at least 2")
        if world_size is not None and world_size <= 0:
            raise ValueError("world_size must be positive")
        if render_size < 400:
            raise ValueError("render_size must be at least 400 pixels")

        self.render_style = resolved_style
        self.render_trails = resolved_trails
        self.render_trail_length = int(trail_length)
        self.render_show_graph = bool(show_graph)
        self.render_legend = bool(legend)
        if world_size is not None:
            self.render_world_size = float(world_size)
        self.render_size = int(render_size)
        for index, viewer in enumerate(self.viewers):
            if viewer is not None:
                viewer.close()
                self.viewers[index] = None
        self._reset_render()

    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    def step(self, action_n: List):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

    # get info used for benchmarking
    def _get_info(self, agent: Agent) -> Dict:
        if self.info_callback is None:
            return {}
        return self.info_callback(agent, self.world)

    # get observation for a particular agent
    def _get_obs(self, agent: Agent) -> np.ndarray:
        if self.observation_callback is None:
            return np.zeros(0)
        # for original MPE Envs like simple_spread, simple_reference, etc.
        if "simple" in self.scenario_name:
            return self.observation_callback(agent=agent, world=self.world)
        else:
            return self.observation_callback(agent=agent, world=self.world)

    # get shared observation for the environment
    def _get_shared_obs(self) -> np.ndarray:
        if self.shared_obs_callback is None:
            return None
        return self.shared_obs_callback(self.world)

    # get dones for a particular agent
    # unused right now -- agents are allowed to go beyond the viewing screen
    def _get_done(self, agent: Agent) -> bool:
        if self.done_callback is None:
            if self.current_step >= self.world_length:
                return True
            else:
                return False
        return self.done_callback(agent, self.world)

    # get reward for a particular agent
    def _get_reward(self, agent: Agent) -> float:
        if self.reward_callback is None:
            return 0.0
        return self.reward_callback(agent, self.world)

    # set env action for a particular agent
    def _set_action(
        self, action, agent: Agent, action_space, time: Optional = None
    ) -> None:
        agent.action.u = np.zeros(self.world.dim_p)
        agent.action.c = np.zeros(self.world.dim_c)
        # process action
        if isinstance(action_space, MultiDiscrete):
            act = []
            size = action_space.high - action_space.low + 1
            index = 0
            for s in size:
                act.append(action[index : (index + s)])
                index += s
            action = act
        else:
            action = [action]

        # actions: [None, ←, →, ↓, ↑, comm1, comm2]
        if agent.movable:
            # physical action
            # print(f'discrete_action_input: {self.discrete_action_input}, force_discrete_action: {self.force_discrete_action}, discrete_action_space: {self.discrete_action_space}')
            if self.discrete_action_input:
                agent.action.u = np.zeros(self.world.dim_p)
                # process discrete action
                if action[0] == 1:
                    agent.action.u[0] = -1.0
                if action[0] == 2:
                    agent.action.u[0] = +1.0
                if action[0] == 3:
                    agent.action.u[1] = -1.0
                if action[0] == 4:
                    agent.action.u[1] = +1.0
            else:
                if self.force_discrete_action:
                    d = np.argmax(action[0])
                    action[0][:] = 0.0
                    action[0][d] = 1.0
                if self.discrete_action_space:
                    agent.action.u[0] += action[0][1] - action[0][2]
                    agent.action.u[1] += action[0][3] - action[0][4]
                else:
                    agent.action.u = action[0]
            sensitivity = 5.0
            if agent.accel is not None:
                sensitivity = agent.accel
            agent.action.u *= sensitivity
            # NOTE: refer offpolicy/envs/mpe/environment.py -> MultiAgentEnv._set_action() for non-silent agent
            action = action[1:]
        if not agent.silent:
            # communication action
            if self.discrete_action_input:
                agent.action.c = np.zeros(self.world.dim_c)
                agent.action.c[action[0]] = 1.0
            else:
                agent.action.c = action[0]
            action = action[1:]
        # make sure we used all elements of action
        assert len(action) == 0

    # reset rendering assets
    def _reset_render(self) -> None:
        self.render_geoms = None
        self.render_geoms_xform = None
        self.render_geom_types = []
        self._render_headings = {}
        self._render_trail_history = {}
        self._render_trail_last_step = None

    def _entity_render_role(self, entity) -> str:
        if entity in self.world.agents:
            return "agent"
        if entity in self.world.landmarks:
            return "landmark"
        if entity in self.world.obstacles:
            return "obstacle"
        return "entity"

    def _entity_render_color(self, entity) -> np.ndarray:
        role = self._entity_render_role(entity)
        if self.render_style == "mpe":
            return MPE_RENDER_COLORS.get(role, entity.color)
        return entity.color


    def _record_render_trails(self) -> None:
        if not self.render_trails:
            self._render_trail_history = {}
            self._render_trail_last_step = None
            return
        current_step = getattr(self.world, "current_time_step", self.current_step)
        if current_step == self._render_trail_last_step:
            return
        self._render_trail_last_step = current_step
        for entity in self.world.agents + self.world.landmarks:
            key = id(entity)
            history = self._render_trail_history.get(key)
            if history is None or history.maxlen != self.render_trail_length:
                history = deque(maxlen=self.render_trail_length)
                self._render_trail_history[key] = history
            history.append(np.asarray(entity.state.p_pos, dtype=float).copy())

    def _make_entity_geom(self, entity, rendering):
        role = self._entity_render_role(entity)
        radius = entity.size
        if self.render_style == "mpe":
            radius *= {"agent": 1.0, "landmark": 0.75, "obstacle": 1.4}.get(
                role, 1.0
            )
        return rendering.make_circle(radius), "circle"

    def _draw_render_decorations(self, viewer, rendering) -> None:
        pixel_scale = getattr(viewer, "pixel_scale", viewer.width / 700.0)
        if self.render_world_size is not None and self.render_style == "mpe":
            half = self.render_world_size / 2.0
            border = [(-half, -half), (half, -half), (half, half), (-half, half)]
            viewer.draw_polygon(
                border,
                filled=False,
                color=(0.35, 0.39, 0.44, 0.75),
                linewidth=1.5 * pixel_scale,
            )

        if self.render_trails:
            for entity in self.world.agents + self.world.landmarks:
                history = self._render_trail_history.get(id(entity), ())
                if len(history) < 2:
                    continue
                color = self._entity_render_color(entity)
                viewer.draw_polyline(
                    list(history),
                    color=tuple(color) + (0.25,),
                    linewidth=1.5 * pixel_scale,
                )

        if self.render_legend and self.render_style == "mpe":
            items = (
                ("●  Agent", MPE_RENDER_COLORS["agent"]),
                ("●  Goal", MPE_RENDER_COLORS["landmark"]),
                ("●  Obstacle", MPE_RENDER_COLORS["obstacle"]),
            )
            for row, (text, color) in enumerate(items):
                rgba = tuple(int(round(channel * 255)) for channel in color) + (255,)
                viewer.draw_label(
                    text,
                    viewer.width - 35 * pixel_scale,
                    viewer.height - (45 + row * 22) * pixel_scale,
                    color=rgba,
                    font_size=13 * pixel_scale,
                    font_name="Times New Roman",
                    bold=False,
                    anchor_x="right",
                )

    def _draw_graph_edges(self, viewer) -> None:
        if not self.render_show_graph or not getattr(self.world, "graph_mode", False):
            return
        edge_list = self.world.edge_list
        assert edge_list is not None, "Edge list should not be None"
        edges = edge_list.T.tolist()
        for entity1 in self.world.entities:
            for entity2 in self.world.entities:
                e1_id, e2_id = entity1.global_id, entity2.global_id
                if e1_id != e2_id and [e1_id, e2_id] in edges:
                    viewer.draw_line(
                        start=entity1.state.p_pos,
                        end=entity2.state.p_pos,
                        color=(0.35, 0.40, 0.48, 0.30),
                        linewidth=1.0 * getattr(viewer, "pixel_scale", 1.0),
                    )

    # render environment
    def render(self, mode: str = "human", close: bool = False) -> List:
        if mode not in {"human", "rgb_array"}:
            raise ValueError("mode must be 'human' or 'rgb_array'")
        if close:
            # close any existic renderers
            for i, viewer in enumerate(self.viewers):
                if viewer is not None:
                    viewer.close()
                self.viewers[i] = None
            self._reset_render()
            return []

        for i in range(len(self.viewers)):
            # create viewers (if necessary)
            if self.viewers[i] is None:
                # import rendering only if we need it
                # (and don't import for headless machines)
                # from gym.envs.classic_control import rendering
                from multiagent import rendering

                self.viewers[i] = rendering.Viewer(
                    self.render_size, self.render_size
                )
                if self.render_style == "mpe":
                    self.viewers[i].set_background_color(0.97, 0.98, 0.99, 1.0)
                    caption = "Static MPE"
                    self.viewers[i].window.set_caption(caption)

        # create rendering geometry
        if self.render_geoms is None:
            # import rendering only if we need it
            # (and don't import for headless machines)
            # from gym.envs.classic_control import rendering
            from multiagent import rendering

            self.render_geoms = []
            self.render_geoms_xform = []

            self.comm_geoms = []

            for entity in self.world.entities:
                geom, geom_type = self._make_entity_geom(entity, rendering)
                xform = rendering.Transform()
                entity_comm_geoms = []

                color = self._entity_render_color(entity)
                role = self._entity_render_role(entity)
                alpha = 0.88 if role == "agent" and self.render_style == "mpe" else 1.0
                geom.set_color(*color, alpha=alpha)

                if self.render_style == "legacy":
                    if role == "agent" and not entity.silent:
                        dim_c = self.world.dim_c
                        for ci in range(dim_c):
                            comm = rendering.make_circle(entity.size / dim_c)
                            comm.set_color(1, 1, 1)
                            comm.add_attr(xform)
                            offset = rendering.Transform()
                            comm_size = entity.size / dim_c
                            offset.set_translation(
                                ci * comm_size * 2 - entity.size + comm_size, 0
                            )
                            comm.add_attr(offset)
                            entity_comm_geoms.append(comm)
                    elif role != "agent" and entity.channel is not None:
                        dim_c = self.world.dim_c
                        for ci in range(dim_c):
                            comm = rendering.make_circle(entity.size / dim_c)
                            comm.set_color(1, 1, 1)
                            comm.add_attr(xform)
                            offset = rendering.Transform()
                            comm_size = entity.size / dim_c
                            offset.set_translation(
                                ci * comm_size * 2 - entity.size + comm_size, 0
                            )
                            comm.add_attr(offset)
                            entity_comm_geoms.append(comm)
                geom.add_attr(xform)
                self.render_geoms.append(geom)
                self.render_geoms_xform.append(xform)
                self.render_geom_types.append(geom_type)
                self.comm_geoms.append(entity_comm_geoms)

            for wall in self.world.walls:
                corners = (
                    (wall.axis_pos - 0.5 * wall.width, wall.endpoints[0]),
                    (wall.axis_pos - 0.5 * wall.width, wall.endpoints[1]),
                    (wall.axis_pos + 0.5 * wall.width, wall.endpoints[1]),
                    (wall.axis_pos + 0.5 * wall.width, wall.endpoints[0]),
                )
                if wall.orient == "H":
                    corners = tuple(c[::-1] for c in corners)
                geom = rendering.make_polygon(corners)
                if wall.hard:
                    geom.set_color(*wall.color)
                else:
                    geom.set_color(*wall.color, alpha=0.5)
                self.render_geoms.append(geom)

            for viewer in self.viewers:
                viewer.geoms = []
                for geom in self.render_geoms:
                    viewer.add_geom(geom)
                for entity_comm_geoms in self.comm_geoms:
                    for geom in entity_comm_geoms:
                        viewer.add_geom(geom)

        self._record_render_trails()
        results = []
        for i in range(len(self.viewers)):
            from multiagent import rendering

            if (
                self.shared_viewer
                and self.render_world_size is not None
                and self.render_style == "mpe"
            ):
                half = self.render_world_size / 2.0
                margin = max(0.035 * self.render_world_size, 0.06)
                self.viewers[i].set_bounds(
                    -half - margin, half + margin, -half - margin, half + margin
                )
            else:
                if self.shared_viewer:
                    pos = np.zeros(self.world.dim_p)
                else:
                    pos = self.agents[i].state.p_pos
                self.viewers[i].set_bounds(
                    pos[0] - cam_range,
                    pos[0] + cam_range,
                    pos[1] - cam_range,
                    pos[1] + cam_range,
                )

            for e, entity in enumerate(self.world.entities):
                self.render_geoms_xform[e].set_translation(*entity.state.p_pos)
                role = self._entity_render_role(entity)
                color = self._entity_render_color(entity)
                alpha = 0.88 if role == "agent" and self.render_style == "mpe" else 1.0
                self.render_geoms[e].set_color(*color, alpha=alpha)

                if self.render_style == "legacy" and role == "agent":
                    if not entity.silent:
                        for ci in range(self.world.dim_c):
                            comm_color = 1 - entity.state.c[ci]
                            self.comm_geoms[e][ci].set_color(
                                comm_color, comm_color, comm_color
                            )
                elif (
                    self.render_style == "legacy"
                    and role != "agent"
                    and entity.channel is not None
                ):
                    for ci in range(self.world.dim_c):
                        comm_color = 1 - entity.channel[ci]
                        self.comm_geoms[e][ci].set_color(
                            comm_color, comm_color, comm_color
                        )

            self._draw_render_decorations(self.viewers[i], rendering)
            self._draw_graph_edges(self.viewers[i])

            results.append(self.viewers[i].render(return_rgb_array=mode == "rgb_array"))

        return results

    # create receptor field locations in local coordinate frame
    def _make_receptor_locations(self, agent: Agent) -> List:
        receptor_type = "polar"
        range_min = 0.05 * 2.0
        range_max = 1.00
        dx = []
        # circular receptive field
        if receptor_type == "polar":
            for angle in np.linspace(-np.pi, +np.pi, 8, endpoint=False):
                for distance in np.linspace(range_min, range_max, 3):
                    dx.append(distance * np.array([np.cos(angle), np.sin(angle)]))
            # add origin
            dx.append(np.array([0.0, 0.0]))
        # grid receptive field
        if receptor_type == "grid":
            for x in np.linspace(-range_max, +range_max, 5):
                for y in np.linspace(-range_max, +range_max, 5):
                    dx.append(np.array([x, y]))
        return dx


class MultiAgentOrigEnv(MultiAgentBaseEnv):
    metadata = {"render.modes": ["human", "rgb_array"]}
    """
        Parameters:
        –––––––––––
        world: World
            World for the environment. Refer `multiagent/core.py`
        reset_callback: Callable
            Reset function for the environment. Refer `reset()` in 
            `multiagent/navigation.py`
        reward_callback: Callable
            Reward function for the environment. Refer `reward()` in 
            `multiagent/navigation.py`
        observation_callback: Callable
            Observation function for the environment. Refer `observation()` 
            in `multiagent/navigation.py`
        info_callback: Callable
            Reset function for the environment. Refer `info_callback()` in 
            `multiagent/navigation.py`
        done_callback: Callable
            Reset function for the environment. Refer `done()` in 
            `multiagent/navigation.py`
        shared_viewer: bool
            If we want a shared viewer for rendering the environment or 
            individual windows for each agent as the ego
        discrete_action: bool
            If the action space is discrete or not
        scenario_name: str
            Name of the scenario to be loaded. Refer `multiagent/custom_scenarios.py`
    """

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        super(MultiAgentOrigEnv, self).__init__(
            world,
            reset_callback,
            reward_callback,
            observation_callback,
            info_callback,
            done_callback,
            shared_viewer,
            discrete_action,
            scenario_name,
        )

    def step(self, action_n: List) -> Tuple[List, List, List, List]:
        self.current_step += 1
        obs_n = []
        reward_n = []
        done_n = []
        info_n = []
        self.world.current_time_step += 1
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()
        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            reward = self._get_reward(agent)
            reward_n.append(reward)
            done_n.append(self._get_done(agent))
            info = {"individual_reward": reward}
            env_info = self._get_info(agent)
            info.update(env_info)  # nothing fancy here, just appending dict to dict
            info_n.append(info)

        # all agents get total reward in cooperative case
        reward = np.sum(reward_n)
        if self.shared_reward:
            reward_n = [reward] * self.n

        return obs_n, reward_n, done_n, info_n

    def reset(self) -> Tuple[List, Union[None, np.ndarray]]:
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
        return obs_n


class MultiAgentPPOEnv(MultiAgentBaseEnv):
    metadata = {"render.modes": ["human", "rgb_array"]}
    """
        Parameters:
        –––––––––––
        world: World
            World for the environment. Refer `multiagent/core.py`
        reset_callback: Callable
            Reset function for the environment. Refer `reset()` in 
            `multiagent/navigation.py`
        reward_callback: Callable
            Reward function for the environment. Refer `reward()` in 
            `multiagent/navigation.py`
        observation_callback: Callable
            Observation function for the environment. Refer `observation()` 
            in `multiagent/navigation.py`
        info_callback: Callable
            Reset function for the environment. Refer `info_callback()` in 
            `multiagent/navigation.py`
        done_callback: Callable
            Reset function for the environment. Refer `done()` in 
            `multiagent/navigation.py`
        shared_obs_callback: Callable
            If we want to concatenate common environment state along with
            the concatenation of the indidual agent states. This will return 
            a master state of the environment. Refer 'shared_observation()` in 
            `multiagent/navigation.py`
        shared_viewer: bool
            If we want a shared viewer for rendering the environment or 
            individual windows for each agent as the ego
        discrete_action: bool
            If the action space is discrete or not
        scenario_name: str
            Name of the scenario to be loaded. Refer `multiagent/custom_scenarios.py`
    """

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        super(MultiAgentPPOEnv, self).__init__(
            world,
            reset_callback,
            reward_callback,
            observation_callback,
            info_callback,
            done_callback,
            shared_viewer,
            discrete_action,
            scenario_name,
        )

    def step(self, action_n: List) -> Tuple[List, List, List, List]:
        self.current_step += 1
        obs_n = []
        reward_n = []
        done_n = []
        info_n = []
        self.world.current_time_step += 1
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()
        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            reward = self._get_reward(agent)
            reward_n.append(reward)
            done_n.append(self._get_done(agent))
            info = {"individual_reward": reward}
            env_info = self._get_info(agent)
            info.update(env_info)  # nothing fancy here, just appending dict to dict
            info_n.append(info)

        # all agents get total reward in cooperative case
        reward = np.sum(reward_n)
        if self.shared_reward:
            reward_n = [
                [reward]
            ] * self.n  # NOTE this line is different compared to origEnv

        return obs_n, reward_n, done_n, info_n

    def reset(self) -> Tuple[List, Union[None, np.ndarray]]:
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
        return obs_n


class MultiAgentGraphEnv(MultiAgentBaseEnv):
    metadata = {"render.modes": ["human", "rgb_array"]}
    """
        Parameters:
        –––––––––––
        world: World
            World for the environment. Refer `multiagent/core.py`
        reset_callback: Callable
            Reset function for the environment. Refer `reset()` in 
            `multiagent/navigation_graph.py`
        reward_callback: Callable
            Reward function for the environment. Refer `reward()` in 
            `multiagent/navigation_graph.py`
        observation_callback: Callable
            Observation function for the environment. Refer `observation()` 
            in `multiagent/navigation_graph.py`
        graph_observation_callback: Callable
            Observation function for graph_related stuff in the environment. 
            Refer `graph_observation()` in `multiagent/navigation_graph.py`
        id_callback: Callable
            A function to get the id of the agent in graph
            Refer `get_id()` in `multiagent/navigation_graph.py`
        info_callback: Callable
            Reset function for the environment. Refer `info_callback()` in 
            `multiagent/navigation_graph.py`
        done_callback: Callable
            Reset function for the environment. Refer `done()` in 
            `multiagent/navigation_graph.py`
        update_graph: Callable
            A function to update the graph structure in the environment
            Refer `update_graph()` in `multiagent/navigation_graph.py`
        shared_viewer: bool
            If we want a shared viewer for rendering the environment or 
            individual windows for each agent as the ego
        discrete_action: bool
            If the action space is discrete or not
        scenario_name: str
            Name of the scenario to be loaded. Refer `multiagent/custom_scenarios.py`
    """

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        graph_observation_callback: Callable = None,
        id_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        update_graph: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        super(MultiAgentGraphEnv, self).__init__(
            world,
            reset_callback,
            reward_callback,
            observation_callback,
            info_callback,
            done_callback,
            shared_viewer,
            discrete_action,
            scenario_name,
        )
        self.update_graph = update_graph
        self.graph_observation_callback = graph_observation_callback
        self.id_callback = id_callback
        self.set_graph_obs_space()

    def set_graph_obs_space(self):
        self.node_observation_space = []
        self.adj_observation_space = []
        self.edge_observation_space = []
        self.agent_id_observation_space = []
        self.share_agent_id_observation_space = []
        num_agents = len(self.agents)
        for agent in self.agents:
            node_obs, adj = self.graph_observation_callback(agent, self.world)
            node_obs_dim = node_obs.shape
            adj_dim = adj.shape
            edge_dim = 1  # NOTE hardcoding edge dimension
            agent_id_dim = 1  # NOTE hardcoding agent id dimension
            self.node_observation_space.append(
                spaces.Box(
                    low=-np.inf, high=+np.inf, shape=node_obs_dim, dtype=np.float32
                )
            )
            self.adj_observation_space.append(
                spaces.Box(low=-np.inf, high=+np.inf, shape=adj_dim, dtype=np.float32)
            )
            self.edge_observation_space.append(
                spaces.Box(
                    low=-np.inf, high=+np.inf, shape=(edge_dim,), dtype=np.float32
                )
            )
            self.agent_id_observation_space.append(
                spaces.Box(
                    low=-np.inf, high=+np.inf, shape=(agent_id_dim,), dtype=np.float32
                )
            )
            self.share_agent_id_observation_space.append(
                spaces.Box(
                    low=-np.inf,
                    high=+np.inf,
                    shape=(num_agents * agent_id_dim,),
                    dtype=np.float32,
                )
            )

    def step(self, action_n: List) -> Tuple[List, List, List, List, List, List, List]:
        if self.update_graph is not None:
            self.update_graph(self.world)
        self.current_step += 1
        obs_n, reward_n, done_n, info_n = [], [], [], []
        node_obs_n, adj_n, agent_id_n = [], [], []
        self.world.current_time_step += 1
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()
        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            agent_id_n.append(self._get_id(agent))
            node_obs, adj = self._get_graph_obs(agent)
            node_obs_n.append(node_obs)
            adj_n.append(adj)
            reward = self._get_reward(agent)
            reward_n.append(reward)
            done_n.append(self._get_done(agent))
            info = {"individual_reward": reward}
            env_info = self._get_info(agent)
            info.update(env_info)  # nothing fancy here, just appending dict to dict
            info_n.append(info)

        # all agents get total reward in cooperative case
        reward = np.sum(reward_n)
        if self.shared_reward:
            reward_n = [[reward]] * self.n  # NOTE this line is similar to PPOEnv

        return obs_n, agent_id_n, node_obs_n, adj_n, reward_n, done_n, info_n

    def reset(self) -> Tuple[List, List, List, List]:
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n, node_obs_n, adj_n, agent_id_n = [], [], [], []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            agent_id_n.append(self._get_id(agent))
            node_obs, adj = self._get_graph_obs(agent)
            node_obs_n.append(node_obs)
            adj_n.append(adj)
        return obs_n, agent_id_n, node_obs_n, adj_n

    def _get_graph_obs(self, agent: Agent):
        if self.graph_observation_callback is None:
            return None, None, None
        return self.graph_observation_callback(agent, self.world)

    def _get_id(self, agent: Agent):
        if self.id_callback is None:
            return None
        return self.id_callback(agent)





    # def compute_joint_state(self, agent_idx):
    #     if self.agents[agent_idx].done:
    #         return None
    #     else:
    #         from baselines.cadrl.cadrl_navigation.utils_cadrl import JointState
    #         return JointState(*(self.agents[agent_idx].get_full_state() +
    #                           self.agents[1-agent_idx].get_observable_state()))

    # def check_boundary(self, agent_idx):
    #     agent = self.agents[agent_idx]
    #     return self.xmin < agent.px < self.xmax and self.ymin < agent.py < self.ymax

    # def compute_reward(self, agent_idx, actions):
    #     """
    #     When performing one-step lookahead, only one action is known, the position of the other agent is approximate
    #     When called by step(), both actions are known, the position of the other agent is exact
    #     """
    #     agent = self.agents[agent_idx]
    #     other_agent = self.agents[1-agent_idx]
    #     # simple collision detection is done by checking the beginning and end position
    #     dmin = float('inf')
    #     dmin_time = 1
    #     for time in [0, 0.5, 1]:
    #         pos = agent.compute_position(time, actions[agent_idx])
    #         other_pos = other_agent.compute_position(time, actions[1-agent_idx])
    #         distance = math.sqrt((pos[0]-other_pos[0])**2 + (pos[1]-other_pos[1])**2)
    #         if distance < dmin:
    #             dmin = distance
    #             dmin_time = time
    #     final_pos = agent.compute_position(1, actions[agent_idx])
    #     reached_goal = math.sqrt((final_pos[0] - agent.pgx)**2 + (final_pos[1] - agent.pgy)**2) < self.radius

    #     if dmin < self.radius * 2:
    #         reward = -0.25
    #         end_time = dmin_time
    #     else:
    #         end_time = 1
    #         if dmin < self.radius * 2 + 0.2:
    #             reward = -0.1 - dmin/2
    #         elif reached_goal:
    #             reward = 1
    #         else:
    #             reward = 0

    #     return reward, end_time


# TODO: merge env.py into CADRL MPE env here? for reset.


class MultiAgentDGNEnv(MultiAgentGraphEnv):
    metadata = {"render.modes": ["human", "rgb_array"]}
    """ 
        Multi-agent Graph Convolutional RL Environment compatible with author's 
        official implementation: https://github.com/jiechuanjiang/pytorch_DGN
    """

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        graph_observation_callback: Callable = None,
        id_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        update_graph: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        super(MultiAgentDGNEnv, self).__init__(
            world,
            reset_callback,
            reward_callback,
            observation_callback,
            graph_observation_callback,
            id_callback,
            info_callback,
            done_callback,
            update_graph,
            shared_viewer,
            discrete_action,
            scenario_name,
        )

    def step(self, action_n: List) -> Tuple[List, List, List, List, List, List, List]:
        if self.update_graph is not None:
            self.update_graph(self.world)
        self.current_step += 1
        obs_n, adj_n, reward_n, done_n, info_n = [], [], [], [], []
        self.world.current_time_step += 1
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()
        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            node_obs, adj = self._get_graph_obs(agent)
            adj_n.append(adj)
            reward = self._get_reward(agent)
            reward_n.append(reward)
            done_n.append(self._get_done(agent))
            info = {"individual_reward": reward}
            env_info = self._get_info(agent)
            info.update(env_info)  # nothing fancy here, just appending dict to dict
            info_n.append(info)

        # all agents get total reward in cooperative case
        reward = np.sum(reward_n)
        reward_n = [
            reward
        ] * self.n  # NOTE this is so that all agents get the same reward
        done_n = np.array(done_n)

        # since adj and reward is same for all agents, just return adj_n[0]
        # done only if all agents are done

        return obs_n, adj_n[0], reward_n, done_n.all(), info_n

    def reset(self) -> Tuple[List, List, List, List]:
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n, adj_n = [], []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            node_obs, adj = self._get_graph_obs(agent)
            adj_n.append(adj)
        # since adj for all agents are same, only return adj_n[0]
        return obs_n, adj_n[0]


class MultiAgentDGN_ATOCEnv(MultiAgentGraphEnv):
    metadata = {"render.modes": ["human", "rgb_array"]}
    """ 
        Multi-agent Graph Convolutional RL Environment compatible with author's 
        official implementation: https://github.com/jiechuanjiang/pytorch_DGN
    """

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        graph_observation_callback: Callable = None,
        id_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        update_graph: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        super(MultiAgentDGN_ATOCEnv, self).__init__(
            world,
            reset_callback,
            reward_callback,
            observation_callback,
            graph_observation_callback,
            id_callback,
            info_callback,
            done_callback,
            update_graph,
            shared_viewer,
            discrete_action,
            scenario_name,
        )

    def step(self, action_n: List) -> Tuple[List, List, List, List, List, List, List]:
        if self.update_graph is not None:
            self.update_graph(self.world)
        self.current_step += 1
        obs_n, adj_n, reward_n, done_n, info_n = [], [], [], [], []
        self.world.current_time_step += 1
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()
        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            node_obs, adj = self._get_graph_obs(agent)
            adj_n.append(adj)
            reward = self._get_reward(agent)
            reward_n.append(reward)
            done_n.append(self._get_done(agent))
            info = {"individual_reward": reward}
            env_info = self._get_info(agent)
            info.update(env_info)  # nothing fancy here, just appending dict to dict
            info_n.append(info)

        # all agents get total reward in cooperative case
        reward = np.sum(reward_n)
        reward_n = [
            reward
        ] * self.n  # NOTE this is so that all agents get the same reward
        done_n = np.array(done_n)

        # since adj and reward is same for all agents, just return adj_n[0]
        # done only if all agents are done

        return obs_n, adj_n[0], reward_n[0], done_n.all(), info_n

    def reset(self) -> Tuple[List, List, List, List]:
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n, adj_n = [], []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            node_obs, adj = self._get_graph_obs(agent)
            adj_n.append(adj)
        # since adj for all agents are same, only return adj_n[0]
        return obs_n, adj_n[0]


class MultiAgentOffPolicyEnv(MultiAgentBaseEnv):
    metadata = {"render.modes": ["human", "rgb_array"]}
    """
        This Environment is only for the off-policy baselines
        The only difference is the way in which the `rewards` and `dones` 
        are returned. Here they are returned as a list of `dones` and `rewards` 
        instead of just scalars
        Parameters:
        –––––––––––
        world: World
            World for the environment. Refer `multiagent/core.py`
        reset_callback: Callable
            Reset function for the environment. Refer `reset()` in 
            `multiagent/navigation.py`
        reward_callback: Callable
            Reward function for the environment. Refer `reward()` in 
            `multiagent/navigation.py`
        observation_callback: Callable
            Observation function for the environment. Refer `observation()` 
            in `multiagent/navigation.py`
        info_callback: Callable
            Reset function for the environment. Refer `info_callback()` in 
            `multiagent/navigation.py`
        done_callback: Callable
            Reset function for the environment. Refer `done()` in 
            `multiagent/navigation.py`
        shared_viewer: bool
            If we want a shared viewer for rendering the environment or 
            individual windows for each agent as the ego
        discrete_action: bool
            If the action space is discrete or not
    """

    def __init__(
        self,
        world: World,
        reset_callback: Callable = None,
        reward_callback: Callable = None,
        observation_callback: Callable = None,
        info_callback: Callable = None,
        done_callback: Callable = None,
        shared_viewer: bool = True,
        discrete_action: bool = True,
        scenario_name: str = "navigation",
    ) -> None:
        super(MultiAgentOffPolicyEnv, self).__init__(
            world,
            reset_callback,
            reward_callback,
            observation_callback,
            info_callback,
            done_callback,
            shared_viewer,
            discrete_action,
            scenario_name,
        )

    def step(self, action_n: List) -> Tuple[List, List, List, List]:
        self.current_step += 1
        obs_n = []
        reward_n = []
        done_n = []
        info_n = []
        self.world.current_time_step += 1
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()
        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            reward = self._get_reward(agent)
            reward_n.append([reward])
            done_n.append([self._get_done(agent)])
            info = {"individual_reward": reward}
            env_info = self._get_info(agent)
            info.update(env_info)  # nothing fancy here, just appending dict to dict
            info_n.append(info)

        # all agents get total reward in cooperative case
        reward = np.sum(reward_n)
        if self.shared_reward:
            reward_n = [[reward]] * self.n

        return obs_n, reward_n, done_n, info_n

    def reset(self) -> Tuple[List, Union[None, np.ndarray]]:
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
        return obs_n




# vectorized wrapper for a batch of multi-agent environments
# assumes all environments have the same observation and action space
class BatchMultiAgentEnv(gym.Env):
    metadata = {"runtime.vectorized": True, "render.modes": ["human", "rgb_array"]}

    def __init__(self, env_batch):
        self.env_batch = env_batch

    @property
    def n(self):
        return np.sum([env.n for env in self.env_batch])

    @property
    def action_space(self):
        return self.env_batch[0].action_space

    @property
    def observation_space(self):
        return self.env_batch[0].observation_space

    def step(self, action_n, time):
        obs_n = []
        shared_obs_n = []
        reward_n = []
        done_n = []
        info_n = {"n": []}
        i = 0
        for env in self.env_batch:
            obs, shared_obs, reward, done, _ = env.step(action_n[i : (i + env.n)], time)
            i += env.n
            obs_n += obs
            shared_obs_n += shared_obs
            # reward = [r / len(self.env_batch) for r in reward]
            reward_n += reward
            done_n += done
        return obs_n, shared_obs_n, reward_n, done_n, info_n

    def reset(self):
        obs_n = []
        shared_obs_n = []
        for env in self.env_batch:
            obs, shared_obs = env.reset()
            obs_n += obs
            shared_obs_n += shared_obs
        return obs_n, shared_obs

    # render environment
    def render(self, mode="human", close=True):
        results_n = []
        for env in self.env_batch:
            results_n += env.render(mode, close)
        return results_n
