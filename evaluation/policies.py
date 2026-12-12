"""固定权重策略加载。权重格式、物理绑定和推理入口在同一处核验。"""

from contextlib import contextmanager, ExitStack
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from utils.physics_manifest import validate_checkpoint
from utils.plugin_registry import list_registered_plugins

ON_POLICY_ALGOS = frozenset(
    {"happo", "mappo", "ippo", "coma", "hatrpo", "haa2c", "shom", "sn_mappo", "dan_happo"}
)
OFF_POLICY_ALGOS = frozenset({"maddpg", "matd3", "hasac", "haddpg", "hatd3", "had3qn"})


def parameter_digest(modules) -> str:
    """计算一组 PyTorch 模块全部参数的确定性 SHA-256 摘要。"""
    digest = sha256()
    has_weights = False
    for idx, module in enumerate(modules):
        for name, param in sorted(module.named_parameters()):
            has_weights = True
            digest.update(f"{idx}:{name}:{param.dtype}:{tuple(param.shape)}".encode("utf-8"))
            digest.update(
                param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            )
    if not has_weights:
        raise ValueError("回放没有可核验的模型参数")
    return digest.hexdigest()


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
            if algo in ON_POLICY_ALGOS:
                return "on_policy", checkpoint
            raise ValueError(f"不支持的回放算法：{algo}")
        # 支持传入 run_dir 根目录（自动查找 models/）
        models_dir = checkpoint / "models"
        if models_dir.is_dir():
            return _detect_checkpoint_kind(models_dir, algo)
    raise ValueError(f"无法识别的 checkpoint 结构：{checkpoint}")


def _load_on_policy_policy(checkpoint_dir: Path, algo: str, algo_args: dict, wrapper, device):
    from algorithms.actors import ALGO_REGISTRY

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
        np.zeros((1, recurrent_n, hidden_size), dtype=np.float32) for _ in range(wrapper.n_agents)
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
                act, rnn_out = actor.act(ob, rnn_states[i], masks, av, deterministic=True)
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

    signatures = [inspect.signature(actor.get_actions) for actor in actors]

    def _act(obs, avail, reset_flag):
        actions = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                ob = np.asarray(obs[i], dtype=np.float32)[None, :]
                av = None
                if avail is not None and avail[i] is not None:
                    av = np.asarray(avail[i], dtype=np.float32)[None, :]
                sig = signatures[i]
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
                    act.detach().cpu().numpy()[0] if torch.is_tensor(act) else np.asarray(act)[0]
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
        raise ValueError(f"checkpoint 算法为 {payload['algo']}，与当前指定的 {algo} 不一致")
    learner.policies.load_state_dict(payload["policies"])
    learner.policies.eval()

    def _act(obs, avail, reset_flag):
        obs_batch = [obs]
        masks_batch = [avail] if avail is not None else None
        with torch.no_grad():
            acts = learner.predict(obs_batch, masks_batch, exploration_step=None)[0]
        return [[int(np.asarray(a).ravel()[0])] for a in acts]

    return _act, [learner.policies]


def load_policy(checkpoint, algo, algo_args, wrapper, manifest):
    device = torch.device("cpu")
    plugin = list_registered_plugins().get(algo)
    if plugin is not None:
        if plugin.replay_loader is None:
            raise ValueError(f"插件 {algo} 未声明 replay_loader，不能独立回放")
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"插件 checkpoint 应为目录：{checkpoint}")
        validate_checkpoint(checkpoint, manifest)
        policy, modules = plugin.replay_loader(
            checkpoint_dir=checkpoint, algo_args=algo_args, wrapper=wrapper, device=device
        )
        modules = list(modules)
        if (
            not callable(policy)
            or not modules
            or not all(isinstance(m, torch.nn.Module) for m in modules)
        ):
            raise ValueError("插件须返回动作函数与非空 PyTorch 模块序列")
        for module in modules:
            module.eval()
        return "plugin", checkpoint, policy, modules

    kind, path = _detect_checkpoint_kind(checkpoint, algo)
    if kind == "centralized":
        return kind, path, None, []
    validate_checkpoint(path, manifest)
    loaders = {
        "on_policy": _load_on_policy_policy,
        "off_policy": _load_off_policy_policy,
        "value_decomposition": _load_value_decomp_policy,
    }
    policy, modules = loaders[kind](path, algo, algo_args, wrapper, device)
    return kind, path, policy, modules


def frozen(modules, rollout):
    before = parameter_digest(modules)
    with torch.no_grad():
        rows = rollout()
    if before != parameter_digest(modules):
        raise RuntimeError("回放期间模型参数发生变化，违反固定权重独立回放契约")
    return rows, before


@contextmanager
def pricing_policy(checkpoint, manifest, env):
    from envs.stackelberg.training import _space_env, sample
    from stable_baselines3 import PPO

    expected = json.loads((checkpoint / "physics_manifest.json").read_text(encoding="utf-8"))
    if manifest != expected:
        raise ValueError("sequential_ppo checkpoint 物理/经济契约与当前环境不一致")
    with ExitStack() as stack:
        models = []
        for index, (obs, act) in enumerate(
            zip(env.observation_spaces, env.action_spaces, strict=True)
        ):
            model = PPO.load(
                checkpoint / f"agent_{index}.zip", env=_space_env(obs, act), device="cpu"
            )
            stack.callback(model.get_env().close)
            model.policy.set_training_mode(False)
            models.append(model)

        def predict(index, obs):
            return sample(models[index], obs, deterministic=True)[0]

        yield predict, [m.policy for m in models]
