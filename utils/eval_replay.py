"""统一独立进程策略回放与标准物理账本引擎。

从磁盘加载固定权重（或运行固定动作基线），在原生仿真器上重新求解物理量，
严格禁止参数更新，并导出结构化 JSON/CSV 物理账本供平台验收与科研制表复用。
"""

from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

import yaml

from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.physics_manifest import validate_checkpoint, validate_sidecar
from utils.training_setup import prepare_run

ON_POLICY_ALGOS = frozenset(
    {"happo", "mappo", "ippo", "coma", "hatrpo", "haa2c", "shom", "sn_mappo", "dan_happo"}
)
OFF_POLICY_ALGOS = frozenset(
    {"maddpg", "matd3", "hasac", "haddpg", "hatd3", "had3qn"}
)
VALUE_DECOMP_ALGOS = frozenset({"qmix", "vdn"})
CENTRALIZED_BACKENDS = frozenset({"sb3_ppo", "sb3_sac", "sb3_td3"})


def _param_digest(modules) -> str:
    """计算一组 PyTorch 模块全部参数的确定性 SHA-256 摘要。"""
    digest = sha256()
    for idx, module in enumerate(modules):
        for name, param in sorted(module.named_parameters()):
            digest.update(f"{idx}:{name}".encode("utf-8"))
            digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _hold_action_for_core(core, action_spaces):
    """为任意支持 hold 基线的设备控制环境构造原生保持动作。"""
    if hasattr(core, "cap_names") and hasattr(core, "circuit") and hasattr(core, "reg_act_num"):
        circuit = core.circuit
        actions = [int(circuit.capacitor_state(n)[0]) for n in core.cap_names]
        actions += [
            round(
                (r.initial - r.mintap)
                / (r.maxtap - r.mintap)
                * (core.reg_act_num - 1)
            )
            for r in circuit.regulators.values()
        ]
        if getattr(core, "continuous_storage_only", False):
            return [np.zeros(sp.shape, dtype=np.float32) for sp in action_spaces]
        if getattr(core, "bat_act_num", 0) == float("inf"):
            actions += [np.zeros((1,), dtype=np.float32) for _ in range(core.bat_num)]
        else:
            actions += [int(core.bat_act_num) // 2] * core.bat_num
        if len(actions) == len(action_spaces):
            return [
                [a] if sp.__class__.__name__ == "Discrete" else np.asarray(a, dtype=np.float32)
                for a, sp in zip(actions, action_spaces)
            ]
    # 通用回退：Discrete 取中位档，Box 取零点/中点
    out = []
    for sp in action_spaces:
        if sp.__class__.__name__ == "Discrete":
            out.append([int(sp.n // 2)])
        elif sp.__class__.__name__ == "Box":
            mid = np.where(
                np.isfinite(sp.low) & np.isfinite(sp.high),
                0.5 * (sp.low + sp.high),
                0.0,
            )
            out.append(np.asarray(mid, dtype=np.float32))
        else:
            out.append(sp.sample())
    return out


def _valid_discrete_indices(sp, avail_i) -> list[int]:
    if avail_i is None:
        return list(range(int(sp.n)))
    arr = np.asarray(avail_i).reshape(-1)
    valid = [idx for idx, flag in enumerate(arr[: int(sp.n)]) if float(flag) > 0.5]
    return valid if valid else list(range(int(sp.n)))


def _baseline_policy_fn(name: str, core, action_spaces) -> Callable:
    name = name.lower()
    if name == "hold":
        def _act(obs, avail, reset_flag):
            raw = _hold_action_for_core(core, action_spaces)
            if avail is None:
                return raw
            out = []
            for idx, (sp, act) in enumerate(zip(action_spaces, raw)):
                if sp.__class__.__name__ == "Discrete" and idx < len(avail):
                    valid = _valid_discrete_indices(sp, avail[idx])
                    target = int(np.asarray(act).reshape(-1)[0])
                    chosen = min(valid, key=lambda v: abs(v - target))
                    out.append([chosen])
                else:
                    out.append(act)
            return out
        return _act
    if name == "all_low":
        def _act(obs, avail, reset_flag):
            acts = []
            for idx, sp in enumerate(action_spaces):
                if sp.__class__.__name__ == "Discrete":
                    av = avail[idx] if (avail is not None and idx < len(avail)) else None
                    valid = _valid_discrete_indices(sp, av)
                    acts.append([valid[0]])
                else:
                    val = np.where(np.isfinite(sp.low), sp.low, -1.0)
                    acts.append(np.asarray(val, dtype=np.float32))
            return acts
        return _act
    if name == "all_high":
        def _act(obs, avail, reset_flag):
            acts = []
            for idx, sp in enumerate(action_spaces):
                if sp.__class__.__name__ == "Discrete":
                    av = avail[idx] if (avail is not None and idx < len(avail)) else None
                    valid = _valid_discrete_indices(sp, av)
                    acts.append([valid[-1]])
                else:
                    val = np.where(np.isfinite(sp.high), sp.high, 1.0)
                    acts.append(np.asarray(val, dtype=np.float32))
            return acts
        return _act
    raise ValueError(f"不支持的基线策略：{name}（支持 hold / all_low / all_high）")


def _extract_step_physics(wrapper, info: dict[str, Any], v_min_limit: float, v_max_limit: float) -> dict[str, Any]:
    """从原生仿真环境与 step info 提取标准化物理指标（缺测记为 None，不伪造零）。"""
    core = getattr(wrapper, "env", wrapper)
    circuit = getattr(core, "circuit", None)
    v_min = v_max = v_mean = None
    violated_nodes = 0
    total_nodes = 0

    if circuit is not None and hasattr(circuit, "native"):
        names = list(circuit.native.AllNodeNames)
        vals = list(circuit.native.AllBusVmagPu)
        phase_v = [
            float(v)
            for node, v in zip(names, vals)
            if node.rpartition(".")[2] in ("1", "2", "3")
        ]
        if phase_v:
            total_nodes = len(phase_v)
            v_min = float(min(phase_v))
            v_max = float(max(phase_v))
            v_mean = float(np.mean(phase_v))
            violated_nodes = sum(
                1 for v in phase_v if v < v_min_limit or v > v_max_limit
            )

    soc_values = []
    if circuit is not None and hasattr(circuit, "batteries"):
        soc_values = [float(b.soc) for b in circuit.batteries.values()]

    loss_kw = info.get("power_loss_kw")
    if loss_kw is None:
        loss_kw = info.get("losses_kw")
    if loss_kw is None:
        losses = getattr(getattr(core, "physical_state", None), "losses", None)
        if losses is not None and len(losses) >= 1:
            loss_kw = float(losses[0])
    else:
        loss_kw = float(loss_kw)

    balance = info.get("active_balance_error_kw")
    if balance is None:
        balance = info.get("balance_error_kw")
    balance = float(balance) if balance is not None else None

    converged = info.get("dss_converged")
    if converged is None and circuit is not None and hasattr(circuit, "native"):
        converged = bool(circuit.native.Solution.Converged)
    else:
        converged = bool(converged) if converged is not None else None

    return {
        "converged": converged,
        "active_balance_error_kw": balance,
        "loss_kw": loss_kw,
        "v_min_pu": v_min,
        "v_max_pu": v_max,
        "v_mean_pu": v_mean,
        "violated_nodes": violated_nodes,
        "total_nodes": total_nodes,
        "soc_min": float(min(soc_values)) if soc_values else None,
        "soc_max": float(max(soc_values)) if soc_values else None,
    }


def _aggregate_episodes(episode_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_steps = sum(r["steps"] for r in episode_rows)
    conv_known = [r for r in episode_rows if r["converged_steps"] is not None]
    conv_steps = sum(r["converged_steps"] for r in conv_known) if conv_known else None
    conv_denom = sum(r["steps"] for r in conv_known) if conv_known else 0

    balances = [
        r["max_abs_balance_error_kw"]
        for r in episode_rows
        if r["max_abs_balance_error_kw"] is not None
    ]
    v_mins = [r["v_min_pu"] for r in episode_rows if r["v_min_pu"] is not None]
    v_maxs = [r["v_max_pu"] for r in episode_rows if r["v_max_pu"] is not None]
    v_means = [r["v_mean_pu"] for r in episode_rows if r["v_mean_pu"] is not None]
    losses = [r["mean_loss_kw"] for r in episode_rows if r["mean_loss_kw"] is not None]
    soc_mins = [r["soc_min"] for r in episode_rows if r["soc_min"] is not None]
    soc_maxs = [r["soc_max"] for r in episode_rows if r["soc_max"] is not None]
    viol_steps = sum(r["voltage_violation_steps"] for r in episode_rows)

    return {
        "episodes": len(episode_rows),
        "total_steps": total_steps,
        "converged_steps": conv_steps,
        "convergence_rate": round(conv_steps / conv_denom, 6)
        if conv_steps is not None and conv_denom > 0
        else None,
        "max_abs_balance_error_kw": round(max(balances), 6) if balances else None,
        "v_min_pu": round(min(v_mins), 6) if v_mins else None,
        "v_max_pu": round(max(v_maxs), 6) if v_maxs else None,
        "v_mean_pu": round(float(np.mean(v_means)), 6) if v_means else None,
        "voltage_violation_step_rate": round(viol_steps / total_steps, 6)
        if total_steps > 0
        else None,
        "mean_loss_kw": round(float(np.mean(losses)), 4) if losses else None,
        "soc_min": round(min(soc_mins), 6) if soc_mins else None,
        "soc_max": round(max(soc_maxs), 6) if soc_maxs else None,
        "episode_reward_mean": round(
            float(np.mean([r["episode_reward"] for r in episode_rows])), 6
        )
        if episode_rows
        else None,
    }


def _detect_checkpoint_kind(checkpoint: Path, algo: str) -> tuple[str, Path]:
    """根据 checkpoint 路径和算法名称识别加载类型。"""
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint 路径不存在：{checkpoint}")
    if checkpoint.is_file() and checkpoint.suffix == ".zip":
        return "centralized", checkpoint
    if checkpoint.is_dir():
        if (checkpoint / "policy.zip").is_file():
            return "centralized", checkpoint / "policy.zip"
        if (checkpoint / "value_decomposition.pt").is_file():
            return "value_decomposition", checkpoint
        if (checkpoint / "actor_agent0.pt").is_file():
            if algo in OFF_POLICY_ALGOS:
                return "off_policy", checkpoint
            return "on_policy", checkpoint
        # 支持传入 run_dir 根目录（自动查找 models/）
        models_dir = checkpoint / "models"
        if models_dir.is_dir():
            return _detect_checkpoint_kind(models_dir, algo)
    raise ValueError(f"无法识别的 checkpoint 结构：{checkpoint}")


def _load_on_policy_policy(checkpoint_dir: Path, algo: str, algo_args: dict, wrapper, device):
    from algorithms.actors import ALGO_REGISTRY

    manifest = getattr(wrapper, "get_physics_manifest", lambda: None)()
    validate_checkpoint(checkpoint_dir, manifest)

    model_args = {**algo_args["model"], **algo_args["algo"]}
    actor_cls = ALGO_REGISTRY[algo]
    actors = []
    for agent_id in range(wrapper.n_agents):
        actor = actor_cls(
            model_args,
            wrapper.observation_space[agent_id],
            wrapper.action_space[agent_id],
            device=device,
        )
        state_dict = torch.load(
            checkpoint_dir / f"actor_agent{agent_id}.pt",
            map_location=device,
            weights_only=True,
        )
        actor.actor.load_state_dict(state_dict)
        actor.prep_rollout()
        actors.append(actor)

    recurrent_n = int(algo_args["model"].get("recurrent_n", 1))
    hidden_size = int(algo_args["model"]["hidden_sizes"][-1])
    rnn_states = [
        np.zeros((1, recurrent_n, hidden_size), dtype=np.float32)
        for _ in range(wrapper.n_agents)
    ]

    def _act(obs, avail, reset_flag):
        if reset_flag:
            for i in range(wrapper.n_agents):
                rnn_states[i].fill(0.0)
        masks = np.ones((1, 1), dtype=np.float32)
        actions = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                ob = np.asarray(obs[i], dtype=np.float32)[None, :]
                av = None
                if avail is not None and avail[i] is not None:
                    av = np.asarray(avail[i], dtype=np.float32)[None, :]
                act, rnn_out = actor.act(
                    ob, rnn_states[i], masks, av, deterministic=True
                )
                rnn_states[i] = rnn_out.detach().cpu().numpy()
                act_np = act.detach().cpu().numpy()[0]
                if wrapper.action_space[i].__class__.__name__ == "Discrete":
                    actions.append([int(np.asarray(act_np).ravel()[0])])
                else:
                    actions.append(np.asarray(act_np, dtype=np.float32))
        return actions

    modules = [a.actor for a in actors]
    return _act, modules


def _load_off_policy_policy(checkpoint_dir: Path, algo: str, algo_args: dict, wrapper, device):
    from algorithms.actors import ALGO_REGISTRY

    manifest = getattr(wrapper, "get_physics_manifest", lambda: None)()
    if (checkpoint_dir / "physics.manifest.json").is_file() or (
        checkpoint_dir.parent / "physics.manifest.json"
    ).is_file():
        validate_checkpoint(checkpoint_dir, manifest)

    model_args = {**algo_args["model"], **algo_args["algo"]}
    actor_cls = ALGO_REGISTRY[algo]
    actors = []
    for agent_id in range(wrapper.n_agents):
        actor = actor_cls(
            model_args,
            wrapper.observation_space[agent_id],
            wrapper.action_space[agent_id],
            device=device,
        )
        actor.restore(str(checkpoint_dir), agent_id)
        actor.turn_off_grad()
        if hasattr(actor, "actor"):
            actor.actor.eval()
        actors.append(actor)

    import inspect

    def _act(obs, avail, reset_flag):
        actions = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                ob = np.asarray(obs[i], dtype=np.float32)[None, :]
                av = None
                if avail is not None and avail[i] is not None:
                    av = np.asarray(avail[i], dtype=np.float32)[None, :]
                sig = inspect.signature(actor.get_actions)
                kwargs = {}
                if "available_actions" in sig.parameters:
                    kwargs["available_actions"] = av
                if "add_noise" in sig.parameters:
                    kwargs["add_noise"] = False
                if "add_random" in sig.parameters:
                    kwargs["add_random"] = False
                if "stochastic" in sig.parameters:
                    kwargs["stochastic"] = False
                act = actor.get_actions(ob, **kwargs)
                act_np = (
                    act.detach().cpu().numpy()[0]
                    if torch.is_tensor(act)
                    else np.asarray(act)[0]
                )
                if wrapper.action_space[i].__class__.__name__ == "Discrete":
                    actions.append([int(np.asarray(act_np).ravel()[0])])
                else:
                    actions.append(np.asarray(act_np, dtype=np.float32))
        return actions

    modules = [a.actor for a in actors if hasattr(a, "actor")]
    return _act, modules


def _load_value_decomp_policy(checkpoint_dir: Path, algo: str, algo_args: dict, wrapper, device):
    from algorithms.actors.discrete_value_decomposition import DiscreteValueDecomposition

    manifest = getattr(wrapper, "get_physics_manifest", lambda: None)()
    validate_checkpoint(checkpoint_dir, manifest)

    learner = DiscreteValueDecomposition(
        algo,
        algo_args["model"],
        algo_args["algo"],
        wrapper.observation_space,
        wrapper.action_space,
        wrapper.share_observation_space[0].shape[0],
        device,
    )
    payload = torch.load(
        checkpoint_dir / "value_decomposition.pt",
        map_location=device,
        weights_only=True,
    )
    if payload["algo"] != algo:
        raise ValueError(
            f"checkpoint 算法为 {payload['algo']}，与当前指定的 {algo} 不一致"
        )
    learner.policies.load_state_dict(payload["policies"])
    learner.policies.eval()

    def _act(obs, avail, reset_flag):
        obs_batch = [obs]
        masks_batch = [avail] if avail is not None else None
        with torch.no_grad():
            acts = learner.predict(obs_batch, masks_batch, exploration_step=None)[0]
        return [[int(np.asarray(a).ravel()[0])] for a in acts]

    return _act, [learner.policies]


def _run_marl_episodes(wrapper, policy_fn, episodes: int, seed: int, v_min_limit: float, v_max_limit: float):
    rows = []
    for ep in range(episodes):
        core = getattr(wrapper, "env", wrapper)
        if hasattr(wrapper, "seed"):
            wrapper.seed(seed + ep)
        if hasattr(core, "reset") and hasattr(wrapper, "_observations"):
            # 若存在可复现场景序列，按回合索引确定性选取
            try:
                raw_obs = core.reset(load_profile_idx=ep, seed=seed + ep)
                obs = wrapper._observations(raw_obs)
                avail = wrapper.get_avail_actions()
            except TypeError:
                obs, _, avail = wrapper.reset()
        else:
            obs, _, avail = wrapper.reset()

        ep_reward = 0.0
        steps = 0
        conv_steps = 0
        conv_seen = False
        balances = []
        losses = []
        v_mins, v_maxs, v_means = [], [], []
        viol_steps = 0
        soc_mins, soc_maxs = [], []

        reset_flag = True
        while True:
            actions = policy_fn(obs, avail, reset_flag)
            reset_flag = False
            obs, _, rewards, dones, infos, avail = wrapper.step(actions)
            info = infos[0] if isinstance(infos, (list, tuple)) else infos
            rew = float(np.asarray(rewards).ravel()[0])
            ep_reward += rew
            steps += 1

            phys = _extract_step_physics(wrapper, info, v_min_limit, v_max_limit)
            if phys["converged"] is not None:
                conv_seen = True
                if phys["converged"]:
                    conv_steps += 1
            if phys["active_balance_error_kw"] is not None:
                balances.append(abs(phys["active_balance_error_kw"]))
            if phys["loss_kw"] is not None:
                losses.append(phys["loss_kw"])
            if phys["v_min_pu"] is not None:
                v_mins.append(phys["v_min_pu"])
                v_maxs.append(phys["v_max_pu"])
                v_means.append(phys["v_mean_pu"])
                if phys["violated_nodes"] > 0:
                    viol_steps += 1
            if phys["soc_min"] is not None:
                soc_mins.append(phys["soc_min"])
                soc_maxs.append(phys["soc_max"])

            done_arr = np.asarray(dones, dtype=bool)
            if bool(done_arr.all()) or steps >= int(getattr(core, "horizon", 10000)):
                break

        rows.append(
            {
                "episode": ep,
                "scenario_id": getattr(core, "entry", {}).get("id")
                if isinstance(getattr(core, "entry", None), dict)
                else None,
                "steps": steps,
                "converged_steps": conv_steps if conv_seen else None,
                "max_abs_balance_error_kw": round(max(balances), 6) if balances else None,
                "v_min_pu": round(min(v_mins), 6) if v_mins else None,
                "v_max_pu": round(max(v_maxs), 6) if v_maxs else None,
                "v_mean_pu": round(float(np.mean(v_means)), 6) if v_means else None,
                "voltage_violation_steps": viol_steps,
                "mean_loss_kw": round(float(np.mean(losses)), 4) if losses else None,
                "soc_min": round(min(soc_mins), 6) if soc_mins else None,
                "soc_max": round(max(soc_maxs), 6) if soc_maxs else None,
                "episode_reward": round(ep_reward, 6),
            }
        )
    return rows


def _run_centralized_episodes(
    model_path: Path, backend: str, wrapper, episodes: int, seed: int, v_min_limit: float, v_max_limit: float
):
    from envs.powergrid.adapters import CentralizedAdapter
    from stable_baselines3 import PPO, SAC, TD3

    cls_map = {"sb3_ppo": PPO, "sb3_sac": SAC, "sb3_td3": TD3}
    if backend not in cls_map:
        raise ValueError(f"不支持的集中式评估后端：{backend}")

    manifest = getattr(wrapper, "get_physics_manifest", lambda: None)()
    sidecar = model_path.with_suffix(".physics.json")
    if sidecar.is_file():
        validate_sidecar(model_path, manifest)

    adapter = CentralizedAdapter(wrapper.env)
    model = cls_map[backend].load(str(model_path), env=adapter, device="cpu")
    model.policy.set_training_mode(False)

    digest_before = _param_digest([model.policy])
    rows = []
    for ep in range(episodes):
        obs, _ = adapter.reset(seed=seed + ep, options={"load_profile_idx": ep})
        ep_reward = 0.0
        steps = 0
        conv_steps = 0
        conv_seen = False
        balances, losses, v_mins, v_maxs, v_means = [], [], [], [], []
        viol_steps = 0
        soc_mins, soc_maxs = [], []

        while True:
            with torch.no_grad():
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = adapter.step(action)
            ep_reward += float(reward)
            steps += 1
            phys = _extract_step_physics(wrapper, info, v_min_limit, v_max_limit)
            if phys["converged"] is not None:
                conv_seen = True
                if phys["converged"]:
                    conv_steps += 1
            if phys["active_balance_error_kw"] is not None:
                balances.append(abs(phys["active_balance_error_kw"]))
            if phys["loss_kw"] is not None:
                losses.append(phys["loss_kw"])
            if phys["v_min_pu"] is not None:
                v_mins.append(phys["v_min_pu"])
                v_maxs.append(phys["v_max_pu"])
                v_means.append(phys["v_mean_pu"])
                if phys["violated_nodes"] > 0:
                    viol_steps += 1
            if phys["soc_min"] is not None:
                soc_mins.append(phys["soc_min"])
                soc_maxs.append(phys["soc_max"])
            if terminated or truncated:
                break

        rows.append(
            {
                "episode": ep,
                "scenario_id": getattr(wrapper.env, "entry", {}).get("id")
                if isinstance(getattr(wrapper.env, "entry", None), dict)
                else None,
                "steps": steps,
                "converged_steps": conv_steps if conv_seen else None,
                "max_abs_balance_error_kw": round(max(balances), 6) if balances else None,
                "v_min_pu": round(min(v_mins), 6) if v_mins else None,
                "v_max_pu": round(max(v_maxs), 6) if v_maxs else None,
                "v_mean_pu": round(float(np.mean(v_means)), 6) if v_means else None,
                "voltage_violation_steps": viol_steps,
                "mean_loss_kw": round(float(np.mean(losses)), 4) if losses else None,
                "soc_min": round(min(soc_mins), 6) if soc_mins else None,
                "soc_max": round(max(soc_maxs), 6) if soc_maxs else None,
                "episode_reward": round(ep_reward, 6),
            }
        )
    digest_after = _param_digest([model.policy])
    return rows, digest_before, digest_after


def _sequential_baseline_actions(name: str, action_spaces) -> tuple[int, list[int]]:
    name = name.lower()
    if name == "hold":
        picks = [int(sp.n // 2) for sp in action_spaces]
    elif name == "all_low":
        picks = [0 for _ in action_spaces]
    elif name == "all_high":
        picks = [int(sp.n - 1) for sp in action_spaces]
    else:
        raise ValueError(f"不支持的基线策略：{name}（支持 hold / all_low / all_high）")
    return picks[0], picks[1:]


def _run_sequential_episodes(
    env,
    *,
    episodes: int,
    seed: int,
    v_min_limit: float,
    v_max_limit: float,
    baseline: Optional[str] = None,
    models: Optional[list] = None,
) -> list[dict[str, Any]]:
    """执行顺序博弈环境（如 Stackelberg）的确定性独立回放并返回标准物理账本行。"""
    from envs.stackelberg.training import sample as seq_sample

    rows = []
    n_avail = len(env.dataset.episodes)
    for ep in range(episodes):
        leader_obs = env.reset(load_profile_idx=ep % n_avail, seed=seed + ep)
        ep_reward = 0.0
        steps = 0
        conv_steps = 0
        conv_seen = False
        balances, losses, v_mins, v_maxs, v_means = [], [], [], [], []
        viol_steps = 0
        soc_mins, soc_maxs = [], []

        while True:
            if models is not None:
                leader_act, _, _ = seq_sample(models[0], leader_obs, deterministic=True)
                follower_obs = env.publish_price(leader_act)
                follower_acts = [
                    seq_sample(m, o, deterministic=True)[0]
                    for m, o in zip(models[1:], follower_obs)
                ]
            else:
                leader_act, follower_acts = _sequential_baseline_actions(
                    baseline or "hold", env.action_spaces
                )
                env.publish_price(leader_act)
            leader_obs, utilities, done, info = env.respond(follower_acts)
            ep_reward += float(np.sum(utilities))
            steps += 1
            phys = _extract_step_physics(env, info, v_min_limit, v_max_limit)
            if phys["converged"] is not None:
                conv_seen = True
                if phys["converged"]:
                    conv_steps += 1
            if phys["active_balance_error_kw"] is not None:
                balances.append(abs(phys["active_balance_error_kw"]))
            if phys["loss_kw"] is not None:
                losses.append(phys["loss_kw"])
            if phys["v_min_pu"] is not None:
                v_mins.append(phys["v_min_pu"])
                v_maxs.append(phys["v_max_pu"])
                v_means.append(phys["v_mean_pu"])
                if phys["violated_nodes"] > 0:
                    viol_steps += 1
            if phys["soc_min"] is not None:
                soc_mins.append(phys["soc_min"])
                soc_maxs.append(phys["soc_max"])
            if done or steps >= int(getattr(env, "horizon", 10000)):
                break

        rows.append(
            {
                "episode": ep,
                "scenario_id": getattr(env, "entry", {}).get("id")
                if isinstance(getattr(env, "entry", None), dict)
                else None,
                "steps": steps,
                "converged_steps": conv_steps if conv_seen else None,
                "max_abs_balance_error_kw": round(max(balances), 6) if balances else None,
                "v_min_pu": round(min(v_mins), 6) if v_mins else None,
                "v_max_pu": round(max(v_maxs), 6) if v_maxs else None,
                "v_mean_pu": round(float(np.mean(v_means)), 6) if v_means else None,
                "voltage_violation_steps": viol_steps,
                "mean_loss_kw": round(float(np.mean(losses)), 4) if losses else None,
                "soc_min": round(min(soc_mins), 6) if soc_mins else None,
                "soc_max": round(max(soc_maxs), 6) if soc_maxs else None,
                "episode_reward": round(ep_reward, 6),
            }
        )
    return rows


def _compute_delta(summary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    delta = {}
    for key in ("v_min_pu", "v_max_pu", "v_mean_pu", "mean_loss_kw", "episode_reward_mean"):
        a, b = summary.get(key), baseline.get(key)
        delta[f"{key}_diff"] = round(a - b, 6) if (a is not None and b is not None) else None
    return delta


def evaluate_replay(
    *,
    config_path: Optional[str] = None,
    algo: Optional[str] = None,
    env_name: Optional[str] = None,
    checkpoint: Optional[Path] = None,
    baseline: Optional[str] = None,
    compare_baseline: Optional[str] = None,
    backend: Optional[str] = None,
    split: str = "validation",
    episodes: int = 2,
    seed: int = 0,
    output_dir: Optional[Path] = None,
    overrides: Optional[list[str]] = None,
) -> dict[str, Any]:
    """执行确定性独立回放，并可选导出 JSON/CSV 物理账本。"""
    if checkpoint is None and baseline is None:
        raise ValueError("必须指定 --checkpoint 或 --baseline 之一")
    if checkpoint is not None and baseline is not None:
        raise ValueError("--checkpoint 与 --baseline 互斥；对照请使用 --compare-baseline")

    loader = ConfigLoader()
    parsed_overrides: dict[str, Any] = {}
    if isinstance(overrides, (list, tuple)):
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"--set 参数须为 key=value 格式：{item!r}")
            key, raw_val = item.split("=", 1)
            parsed_overrides[key.strip()] = yaml.safe_load(raw_val)
    elif overrides:
        parsed_overrides = dict(overrides)
    override_values: dict[str, Any] = {"env": {"data": {"split": split}}}
    loaded = loader.load(
        algo=algo,
        env=env_name,
        experiment=config_path,
        values=override_values,
        overrides=parsed_overrides,
    )
    prepare_run(loaded)
    env_family = loaded.main_args["env"]
    algo_name = loaded.main_args["algo"]
    v_min_lim = float(loaded.env_args.get("voltage_min", 0.95))
    v_max_lim = float(loaded.env_args.get("voltage_max", 1.05))
    device = torch.device("cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)

    from utils.environment_registry import environment_spec

    spec = environment_spec(env_family)
    if spec.interaction == "sequential":
        from envs.stackelberg.pricing_env import SequentialPricingEnv
        from envs.stackelberg.training import _space_env
        from stable_baselines3 import PPO

        with closing(SequentialPricingEnv(loaded.env_args)) as seq_env:
            manifest = getattr(seq_env, "physics_manifest", lambda: {})() or {}
            if baseline is not None:
                mode = f"baseline:{baseline}"
                episode_rows = _run_sequential_episodes(
                    seq_env,
                    episodes=episodes,
                    seed=seed,
                    v_min_limit=v_min_lim,
                    v_max_limit=v_max_lim,
                    baseline=baseline,
                )
                digest_before = digest_after = None
                ckpt_label = None
            else:
                ckpt_dir = Path(checkpoint)
                if not ckpt_dir.is_dir():
                    raise FileNotFoundError(f"sequential_ppo checkpoint 目录不存在：{ckpt_dir}")
                manifest_file = ckpt_dir / "physics_manifest.json"
                if manifest_file.is_file():
                    expected_m = json.loads(manifest_file.read_text(encoding="utf-8"))
                    if manifest != expected_m:
                        raise ValueError("sequential_ppo checkpoint 物理/经济契约与当前环境不一致")
                models = [
                    PPO.load(
                        ckpt_dir / f"agent_{idx}.zip",
                        env=_space_env(obs_sp, act_sp),
                        device="cpu",
                    )
                    for idx, (obs_sp, act_sp) in enumerate(
                        zip(seq_env.observation_spaces, seq_env.action_spaces)
                    )
                ]
                try:
                    for m in models:
                        m.policy.set_training_mode(False)
                    mode = "checkpoint:sequential_ppo"
                    ckpt_label = ckpt_dir.name
                    digest_before = _param_digest([m.policy for m in models])
                    episode_rows = _run_sequential_episodes(
                        seq_env,
                        episodes=episodes,
                        seed=seed,
                        v_min_limit=v_min_lim,
                        v_max_limit=v_max_lim,
                        models=models,
                    )
                    digest_after = _param_digest([m.policy for m in models])
                finally:
                    for m in models:
                        m.get_env().close()

            if digest_before is not None and digest_before != digest_after:
                raise RuntimeError("回放期间模型参数发生变化，违反固定权重独立回放契约")

            summary = _aggregate_episodes(episode_rows)
            baseline_report = None
            delta_vs_baseline = None
            if compare_baseline:
                b_rows = _run_sequential_episodes(
                    seq_env,
                    episodes=episodes,
                    seed=seed,
                    v_min_limit=v_min_lim,
                    v_max_limit=v_max_lim,
                    baseline=compare_baseline,
                )
                baseline_summary = _aggregate_episodes(b_rows)
                baseline_report = {
                    "name": compare_baseline,
                    "summary": baseline_summary,
                    "episodes": b_rows,
                }
                delta_vs_baseline = _compute_delta(summary, baseline_summary)
    else:
        with closing(make_power_env(env_family, loaded.env_args, rank=0, seed=seed)) as wrapper:
            manifest = getattr(wrapper, "get_physics_manifest", lambda: None)() or {}
            if baseline is not None:
                mode = f"baseline:{baseline}"
                policy_fn = _baseline_policy_fn(baseline, getattr(wrapper, "env", wrapper), wrapper.action_space)
                episode_rows = _run_marl_episodes(wrapper, policy_fn, episodes, seed, v_min_lim, v_max_lim)
                digest_before = digest_after = None
                ckpt_label = None
            else:
                ckpt_path = Path(checkpoint)
                kind, resolved_ckpt = _detect_checkpoint_kind(ckpt_path, algo_name)
                ckpt_label = resolved_ckpt.name
                if kind == "centralized":
                    chosen_backend = backend or "sb3_ppo"
                    mode = f"checkpoint:{chosen_backend}"
                    episode_rows, digest_before, digest_after = _run_centralized_episodes(
                        resolved_ckpt, chosen_backend, wrapper, episodes, seed, v_min_lim, v_max_lim
                    )
                else:
                    mode = f"checkpoint:{kind}"
                    if kind == "on_policy":
                        policy_fn, modules = _load_on_policy_policy(
                            resolved_ckpt, algo_name, loaded.algo_args, wrapper, device
                        )
                    elif kind == "off_policy":
                        policy_fn, modules = _load_off_policy_policy(
                            resolved_ckpt, algo_name, loaded.algo_args, wrapper, device
                        )
                    else:
                        policy_fn, modules = _load_value_decomp_policy(
                            resolved_ckpt, algo_name, loaded.algo_args, wrapper, device
                        )
                    digest_before = _param_digest(modules)
                    episode_rows = _run_marl_episodes(
                        wrapper, policy_fn, episodes, seed, v_min_lim, v_max_lim
                    )
                    digest_after = _param_digest(modules)

            if digest_before is not None and digest_before != digest_after:
                raise RuntimeError("回放期间模型参数发生变化，违反固定权重独立回放契约")

            summary = _aggregate_episodes(episode_rows)
            baseline_report = None
            delta_vs_baseline = None
            if compare_baseline:
                b_fn = _baseline_policy_fn(
                    compare_baseline, getattr(wrapper, "env", wrapper), wrapper.action_space
                )
                b_rows = _run_marl_episodes(
                    wrapper, b_fn, episodes, seed, v_min_lim, v_max_lim
                )
                baseline_summary = _aggregate_episodes(b_rows)
                baseline_report = {
                    "name": compare_baseline,
                    "summary": baseline_summary,
                    "episodes": b_rows,
                }
                delta_vs_baseline = _compute_delta(summary, baseline_summary)

    ledger = {
        "schema_version": 1,
        "mode": mode,
        "algo": algo_name,
        "env": env_family,
        "system_name": loaded.env_args.get("system_name"),
        "split": split,
        "seed": seed,
        "checkpoint_label": ckpt_label,
        "parameter_digest": digest_before,
        "parameter_unchanged": (digest_before == digest_after)
        if digest_before is not None
        else None,
        "model_sha256": manifest.get("model_sha256"),
        "data_manifest_sha256": loaded.env_args.get("data", {}).get("manifest_sha256"),
        "summary": summary,
        "episodes": episode_rows,
        "baseline": baseline_report,
        "delta_vs_baseline": delta_vs_baseline,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_ledger.json").write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if episode_rows:
            fieldnames = list(episode_rows[0].keys())
            with (out / "eval_episodes.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(episode_rows)

    return ledger
