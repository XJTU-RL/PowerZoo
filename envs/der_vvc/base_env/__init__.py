"""公共 API 按需导入，配置预览不加载训练或 OpenDSS 运行时。"""

from importlib import import_module

_EXPORTS = {
    "Env": ("envs.der_vvc.base_env.env", "Env"),
    "VVCEnv": ("envs.der_vvc.base_env.vvc_env", "VVCEnv"),
    "OptimizedVVCEnv": ("envs.der_vvc.base_env.vvc_env", "OptimizedVVCEnv"),
    "make_base_env": ("envs.der_vvc.base_env.env_register", "make_base_env"),
    "make_env": ("envs.der_vvc.base_env.env_register", "make_env"),
    "remove_parallel_dss": (
        "envs.der_vvc.base_env.env_register",
        "remove_parallel_dss",
    ),
    "DerVVCConfig": ("envs.der_vvc.base_env.env_config", "DerVVCConfig"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(module, __name__), symbol)
    globals()[name] = value
    return value
