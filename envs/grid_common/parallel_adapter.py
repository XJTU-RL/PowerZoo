"""面向 PowerZoo 同步多智能体电力环境的通用 PettingZoo Parallel 协议适配器。"""

import numpy as np

from utils.capabilities import device_layout


def _resolve_agent_ids(wrapper, explicit_ids=None):
    if explicit_ids is not None:
        ids = list(explicit_ids)
        if len(ids) != len(wrapper.action_space):
            raise ValueError("显式 agent_ids 数量与环境动作空间数量不符")
        return ids
    try:
        ids = list(device_layout(wrapper).device_ids)
        if len(ids) == len(wrapper.action_space):
            return ids
    except Exception:
        pass
    if hasattr(wrapper, "agent_ids") and len(wrapper.agent_ids) == len(wrapper.action_space):
        return list(wrapper.agent_ids)
    return [f"agent_{i}" for i in range(len(wrapper.action_space))]


class GridCommonParallelAdapter:
    """将任意 PowerZoo 同步多智能体环境包装器适配为 PettingZoo Parallel 接口。"""

    metadata = {"name": "powerzoo_parallel_v0", "render_modes": []}
    render_mode = None

    def __init__(self, wrapper, *, agent_ids=None, strict_device_layout=False):
        self._wrapper = wrapper
        if strict_device_layout:
            self._ids = list(device_layout(wrapper).device_ids)
        else:
            self._ids = _resolve_agent_ids(wrapper, explicit_ids=agent_ids)
        self.possible_agents = list(self._ids)
        self.agents = []
        self.observation_spaces = dict(zip(self._ids, wrapper.observation_space))
        self.action_spaces = dict(zip(self._ids, wrapper.action_space))
        self.state_space = wrapper.share_observation_space[0]
        self._state = None
        self._closed = False

    @property
    def unwrapped(self):
        return self

    @property
    def num_agents(self):
        return len(self.agents)

    @property
    def max_num_agents(self):
        return len(self._ids)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def state(self):
        if self._state is None:
            raise RuntimeError("请先 reset")
        return np.asarray(self._state).copy()

    def _with_masks(self, infos, masks):
        if masks is None:
            return {agent: dict(infos[agent]) for agent in self._ids}
        return {
            agent: dict(infos[agent], structural_action_mask=np.asarray(mask).copy())
            if mask is not None
            else dict(infos[agent])
            for agent, mask in zip(self._ids, masks)
        }

    def reset(self, seed=None, options=None):
        if self._closed:
            raise RuntimeError("环境已关闭")
        scenario = (options or {}).get("scenario_index")
        if (
            scenario is not None
            and hasattr(self._wrapper, "env")
            and hasattr(self._wrapper, "_observations")
            and hasattr(self._wrapper, "_shared_observations")
        ):
            obs = self._wrapper.env.reset(load_profile_idx=scenario, seed=seed)
            observations = self._wrapper._observations(obs)
            states = self._wrapper._shared_observations(obs)
            masks = (
                self._wrapper.get_avail_actions()
                if hasattr(self._wrapper, "get_avail_actions")
                else None
            )
        else:
            if seed is not None and hasattr(self._wrapper, "seed"):
                self._wrapper.seed(seed)
            observations, states, masks = self._wrapper.reset()
        self._state = states[0]
        self.agents = list(self._ids)
        infos = {agent: {} for agent in self._ids}
        return dict(zip(self._ids, observations)), self._with_masks(infos, masks)

    def _validate_and_format_action(self, agent, action):
        space = self.action_spaces[agent]
        if space.__class__.__name__ == "Discrete":
            if isinstance(action, (list, tuple, np.ndarray)) and np.asarray(action).size == 1:
                scalar = int(np.asarray(action).ravel()[0])
            else:
                scalar = action
            if not space.contains(scalar):
                raise ValueError(f"动作超出设备声明空间：{agent} -> {action!r}")
            return scalar
        arr = np.asarray(action, dtype=space.dtype)
        if not space.contains(arr):
            raise ValueError(f"动作超出设备声明空间：{agent} -> {action!r}")
        return arr

    def step(self, actions):
        if not self.agents:
            if actions:
                raise ValueError("没有在场设备，请先 reset")
            return {}, {}, {}, {}, {}
        if set(actions) != set(self._ids):
            raise ValueError("必须一次提供全部在场设备的动作")

        frame = [self._validate_and_format_action(agent, actions[agent]) for agent in self._ids]
        observations, states, rewards, done, info, masks = self._wrapper.step(frame)

        done_flags = [bool(v) for v in np.asarray(done).ravel()]
        if len(done_flags) != len(self._ids):
            raise RuntimeError("环境返回的 done 长度与智能体数量不符")

        if isinstance(info, (list, tuple)) and len(info) == len(self._ids):
            info_list = list(info)
        else:
            shared = dict(info) if isinstance(info, dict) else {}
            info_list = [dict(shared) for _ in self._ids]

        if all("terminated" in item and "truncated" in item for item in info_list):
            pairs = [(bool(item["terminated"]), bool(item["truncated"])) for item in info_list]
            terminated, truncated = pairs[0]
            if any(pair != pairs[0] for pair in pairs) or any(
                flag != (terminated or truncated) for flag in done_flags
            ):
                raise RuntimeError("同步环境必须同步结束且显式提供一致的终止/截断标志")
        else:
            if any(flag != done_flags[0] for flag in done_flags):
                raise RuntimeError("同步环境必须同步结束")
            truncated = bool(info_list[0].get("TimeLimit.truncated", False))
            terminated = bool(done_flags[0]) and not truncated

        self._state = states[0]
        if terminated or truncated:
            self.agents = []

        reward_dict = {
            agent: float(np.asarray(value).ravel()[0])
            for agent, value in zip(self._ids, rewards)
        }
        return (
            dict(zip(self._ids, observations)),
            reward_dict,
            dict.fromkeys(self._ids, terminated),
            dict.fromkeys(self._ids, truncated),
            self._with_masks(dict(zip(self._ids, info_list)), masks),
        )

    def render(self):
        return None

    def close(self):
        if not self._closed:
            self._wrapper.close()
            self.agents = []
            self._state = None
            self._closed = True
