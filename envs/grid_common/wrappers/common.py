"""科研外层常用可组合 Wrapper：遥测延迟、局部电气图摘要、动作掩码与自定义奖励。"""

from collections import deque
from copy import deepcopy
from typing import Callable, Optional

import gymnasium
import numpy as np


class _BaseGridCommonWrapper:
    """透明代理 PowerZoo MARL 环境包装器的公共属性与生命周期。"""

    def __init__(self, env):
        self._env = env

    @property
    def unwrapped(self):
        return getattr(self._env, "unwrapped", self._env)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        return self._env.reset(*args, **kwargs)

    def step(self, actions):
        return self._env.step(actions)

    def close(self):
        return self._env.close()


class TelemetryDelayWrapper(_BaseGridCommonWrapper):
    """严格因果遥测延迟 Wrapper：延迟对外返回 ``delay_steps`` 拍观测，绝不偷看未来帧。"""

    def __init__(self, env, delay_steps: int = 1):
        super().__init__(env)
        if not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError(f"delay_steps 必须为非负整数，收到：{delay_steps!r}")
        self.delay_steps = delay_steps
        self._obs_queue: deque = deque()
        self._state_queue: deque = deque()
        self._step_index = 0

    def reset(self, *args, **kwargs):
        obs, share_obs, avail = self._env.reset(*args, **kwargs)
        self._step_index = 0
        self._obs_queue = deque(
            [deepcopy(obs) for _ in range(self.delay_steps + 1)],
            maxlen=self.delay_steps + 1,
        )
        self._state_queue = deque(
            [deepcopy(share_obs) for _ in range(self.delay_steps + 1)],
            maxlen=self.delay_steps + 1,
        )
        return deepcopy(self._obs_queue[0]), deepcopy(self._state_queue[0]), avail

    def step(self, actions):
        obs, share_obs, rewards, dones, infos, avail = self._env.step(actions)
        self._step_index += 1
        self._obs_queue.append(deepcopy(obs))
        self._state_queue.append(deepcopy(share_obs))
        delayed_obs = deepcopy(self._obs_queue[0])
        delayed_state = deepcopy(self._state_queue[0])
        effective_age = min(self.delay_steps, self._step_index)
        annotated = []
        for item in infos:
            entry = dict(item) if isinstance(item, dict) else {}
            entry["telemetry_delay_steps"] = self.delay_steps
            entry["delayed_observation_age"] = effective_age
            annotated.append(entry)
        return delayed_obs, delayed_state, rewards, dones, annotated, avail


class LocalGraphObservationWrapper(_BaseGridCommonWrapper):
    """基于底层 DSSSession 提取电气网络局部图摘要，并在 info 或观测尾部透传。"""

    def __init__(self, env, append_summary: bool = False):
        super().__init__(env)
        self.append_summary = bool(append_summary)
        self._obs_spaces = None
        if self.append_summary:
            extended = []
            for sp in self._env.observation_space:
                low = np.concatenate([np.asarray(sp.low, dtype=np.float32), np.full(4, -np.inf, dtype=np.float32)])
                high = np.concatenate([np.asarray(sp.high, dtype=np.float32), np.full(4, np.inf, dtype=np.float32)])
                extended.append(gymnasium.spaces.Box(low=low, high=high, dtype=np.float32))
            self._obs_spaces = extended

    @property
    def observation_space(self):
        return self._obs_spaces if self._obs_spaces is not None else self._env.observation_space

    def _build_graph_summary(self):
        core = getattr(self.unwrapped, "env", self.unwrapped)
        circuit = getattr(core, "circuit", None)
        if circuit is None or not hasattr(circuit, "native"):
            return None, np.zeros(4, dtype=np.float32)

        names = list(circuit.native.AllNodeNames)
        vals = list(circuit.native.AllBusVmagPu)
        phase_v = [
            float(v)
            for node, v in zip(names, vals)
            if node.rpartition(".")[2] in ("1", "2", "3")
        ]
        v_min = float(min(phase_v)) if phase_v else 1.0
        v_max = float(max(phase_v)) if phase_v else 1.0
        v_mean = float(np.mean(phase_v)) if phase_v else 1.0

        topo = getattr(circuit, "topology", None)
        edges = []
        bus_count = int(circuit.native.NumBuses)
        if topo is not None and hasattr(topo, "edges"):
            edges = [[str(u), str(v)] for u, v in list(topo.edges())]
        losses = getattr(getattr(core, "physical_state", None), "losses", None)
        loss_kw = float(losses[0]) if losses is not None and len(losses) >= 1 else 0.0

        graph_payload = {
            "num_buses": bus_count,
            "num_edges": len(edges),
            "phase_nodes": len(phase_v),
            "v_min_pu": round(v_min, 6),
            "v_max_pu": round(v_max, 6),
            "v_mean_pu": round(v_mean, 6),
            "loss_kw": round(loss_kw, 4),
        }
        vec = np.asarray([v_min, v_max, v_mean, loss_kw / 1000.0], dtype=np.float32)
        return graph_payload, vec

    def _augment_obs(self, obs, vec):
        if not self.append_summary:
            return obs
        return [
            np.concatenate([np.asarray(o, dtype=np.float32), vec]) for o in obs
        ]

    def reset(self, *args, **kwargs):
        obs, share_obs, avail = self._env.reset(*args, **kwargs)
        _, vec = self._build_graph_summary()
        return self._augment_obs(obs, vec), share_obs, avail

    def step(self, actions):
        obs, share_obs, rewards, dones, infos, avail = self._env.step(actions)
        payload, vec = self._build_graph_summary()
        annotated = []
        for item in infos:
            entry = dict(item) if isinstance(item, dict) else {}
            entry["local_graph"] = payload
            annotated.append(entry)
        return self._augment_obs(obs, vec), share_obs, rewards, dones, annotated, avail


class ActionMaskWrapper(_BaseGridCommonWrapper):
    """外层可行动作掩码叠加与强制执行 Wrapper。"""

    def __init__(
        self,
        env,
        mask_fn: Optional[Callable] = None,
        *,
        strict: bool = True,
    ):
        super().__init__(env)
        self.mask_fn = mask_fn
        self.strict = bool(strict)
        self._last_masks = None

    def _combine_masks(self, base_masks):
        masks = base_masks
        if self.mask_fn is not None:
            custom = self.mask_fn(self._env, base_masks)
            if base_masks is None:
                masks = custom
            else:
                merged = []
                for b, c in zip(base_masks, custom):
                    if b is None:
                        merged.append(c)
                    elif c is None:
                        merged.append(b)
                    else:
                        merged.append(np.asarray(b, dtype=np.float32) * np.asarray(c, dtype=np.float32))
                masks = merged
        if masks is not None:
            for idx, m in enumerate(masks):
                if m is not None and not np.any(np.asarray(m) > 0):
                    raise ValueError(f"智能体 {idx} 动作掩码全零，无可行动作")
        self._last_masks = masks
        return masks

    def get_avail_actions(self):
        base = (
            self._env.get_avail_actions()
            if hasattr(self._env, "get_avail_actions")
            else None
        )
        return self._combine_masks(base)

    def reset(self, *args, **kwargs):
        obs, share_obs, avail = self._env.reset(*args, **kwargs)
        return obs, share_obs, self._combine_masks(avail)

    def step(self, actions):
        if self.strict and self._last_masks is not None:
            for idx, (act, mask, space) in enumerate(
                zip(actions, self._last_masks, self._env.action_space)
            ):
                if mask is None or space.__class__.__name__ != "Discrete":
                    continue
                choice = int(np.asarray(act).ravel()[0])
                mask_arr = np.asarray(mask)
                if choice < 0 or choice >= mask_arr.size or mask_arr[choice] <= 0:
                    raise ValueError(
                        f"智能体 {idx} 提交了被掩码禁止的离散动作 {choice}"
                    )
        obs, share_obs, rewards, dones, infos, avail = self._env.step(actions)
        return obs, share_obs, rewards, dones, infos, self._combine_masks(avail)


class CustomRewardWrapper(_BaseGridCommonWrapper):
    """外层自定义奖励 Wrapper：保留 info['native_reward'] 不被篡改。"""

    def __init__(self, env, reward_fn: Callable):
        super().__init__(env)
        if not callable(reward_fn):
            raise TypeError("reward_fn 必须为可调用对象")
        self.reward_fn = reward_fn

    def step(self, actions):
        obs, share_obs, native_rewards, dones, infos, avail = self._env.step(actions)
        shaped = self.reward_fn(obs, actions, native_rewards, infos, self._env)
        native_scalar = float(np.asarray(native_rewards).ravel()[0])
        if np.ndim(shaped) == 0:
            shaped_arr = np.full_like(
                np.asarray(native_rewards, dtype=np.float32), float(shaped)
            )
        else:
            shaped_arr = np.asarray(shaped, dtype=np.float32).reshape(
                np.asarray(native_rewards).shape
            )
        annotated = []
        for item in infos:
            entry = dict(item) if isinstance(item, dict) else {}
            entry.setdefault("native_reward", native_scalar)
            annotated.append(entry)
        return obs, share_obs, shaped_arr, dones, annotated, avail
