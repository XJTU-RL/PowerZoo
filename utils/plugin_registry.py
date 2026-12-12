"""外部科研算法与策略插件注册 API（无需修改 runners/ 或 algorithms/ 源码）。"""

import copy
from dataclasses import dataclass
import importlib
from typing import Any, Callable, Optional

from utils.config_validation import ConfigError

ALGORITHM_SECTIONS = (
    "seed",
    "device",
    "train",
    "eval",
    "render",
    "model",
    "algo",
    "logger",
)


@dataclass(frozen=True)
class PluginSpec:
    name: str
    runner_cls: type
    actor_cls: Optional[type] = None
    default_config: Optional[dict[str, Any]] = None
    description: str = ""
    replay_loader: Optional[Callable] = None


_REGISTERED_PLUGINS: dict[str, PluginSpec] = {}
_PREVIOUS_RUNNERS: dict[str, Any] = {}
_PREVIOUS_ACTORS: dict[str, Any] = {}


def _validate_default_config(name: str, default_config: dict[str, Any]) -> None:
    if not isinstance(default_config, dict):
        raise ConfigError(f"插件 {name!r} 的 default_config 必须是映射")
    missing = [
        section
        for section in ALGORITHM_SECTIONS
        if not isinstance(default_config.get(section), dict)
    ]
    if missing:
        raise ConfigError(
            f"插件 {name!r} 的 default_config 缺少八节配置契约字段：{missing}"
        )


def register_algorithm(
    name: str,
    *,
    runner_cls: type,
    actor_cls: Optional[type] = None,
    default_config: Optional[dict[str, Any]] = None,
    description: str = "",
    override: bool = False,
    replay_loader: Optional[Callable] = None,
) -> PluginSpec:
    """将外部科研算法/策略注册到 PowerZoo 公共运行器与配置管线。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("插件算法名称必须为非空字符串")
    name = name.strip()
    if not callable(runner_cls):
        raise TypeError("runner_cls 必须为可调用类或工厂函数")
    if replay_loader is not None and not callable(replay_loader):
        raise TypeError("replay_loader 必须为可调用的冻结策略加载器")
    if default_config is not None:
        _validate_default_config(name, default_config)

    from runners import RUNNER_REGISTRY

    if (name in RUNNER_REGISTRY or name in _REGISTERED_PLUGINS) and not override:
        raise ValueError(
            f"算法 {name!r} 已存在；如需覆盖请显式传入 override=True"
        )

    if name in RUNNER_REGISTRY and name not in _PREVIOUS_RUNNERS:
        _PREVIOUS_RUNNERS[name] = RUNNER_REGISTRY[name]
    RUNNER_REGISTRY[name] = runner_cls

    if actor_cls is not None:
        from algorithms import ALGO_REGISTRY
        from algorithms.actors import ALGO_REGISTRY as ACTOR_REGISTRY

        if name in ALGO_REGISTRY and name not in _PREVIOUS_ACTORS:
            _PREVIOUS_ACTORS[name] = (
                ALGO_REGISTRY.get(name),
                ACTOR_REGISTRY.get(name),
            )
        ACTOR_REGISTRY[name] = actor_cls
        ALGO_REGISTRY[name] = actor_cls

    spec = PluginSpec(
        name=name,
        runner_cls=runner_cls,
        actor_cls=actor_cls,
        default_config=copy.deepcopy(default_config) if default_config is not None else None,
        description=description,
        replay_loader=replay_loader,
    )
    _REGISTERED_PLUGINS[name] = spec
    return spec


def unregister_algorithm(name: str) -> None:
    """卸载已注册的外部插件并恢复原有注册表状态。"""
    if name not in _REGISTERED_PLUGINS:
        raise KeyError(f"未注册的插件算法：{name!r}")

    from runners import RUNNER_REGISTRY

    if name in _PREVIOUS_RUNNERS:
        RUNNER_REGISTRY[name] = _PREVIOUS_RUNNERS.pop(name)
    else:
        RUNNER_REGISTRY.pop(name, None)

    spec = _REGISTERED_PLUGINS.pop(name)
    if spec.actor_cls is not None:
        from algorithms import ALGO_REGISTRY
        from algorithms.actors import ALGO_REGISTRY as ACTOR_REGISTRY

        if name in _PREVIOUS_ACTORS:
            prev_algo, prev_actor = _PREVIOUS_ACTORS.pop(name)
            if prev_algo is not None:
                ALGO_REGISTRY[name] = prev_algo
            else:
                ALGO_REGISTRY.pop(name, None)
            if prev_actor is not None:
                ACTOR_REGISTRY[name] = prev_actor
            else:
                ACTOR_REGISTRY.pop(name, None)
        else:
            ALGO_REGISTRY.pop(name, None)
            ACTOR_REGISTRY.pop(name, None)


def get_plugin_default_config(name: str) -> Optional[dict[str, Any]]:
    """查询外部插件声明的默认八节配置；未注册返回 None。"""
    spec = _REGISTERED_PLUGINS.get(name)
    if spec is None or spec.default_config is None:
        return None
    return copy.deepcopy(spec.default_config)


def list_registered_plugins() -> dict[str, PluginSpec]:
    """返回当前会话已注册外部插件的只读快照。"""
    return dict(_REGISTERED_PLUGINS)


def load_plugin_module(module_spec: str) -> Any:
    """按 'pkg.module' 或 'pkg.module:callable' 形式加载并初始化外部插件。"""
    if ":" in module_spec:
        mod_name, attr = module_spec.split(":", 1)
        module = importlib.import_module(mod_name)
        hook = getattr(module, attr)
        if not callable(hook):
            raise TypeError(f"插件入口 {module_spec!r} 不可调用")
        hook()
        return module
    module = importlib.import_module(module_spec)
    hook = getattr(module, "register_plugins", None)
    if callable(hook):
        hook()
    return module
