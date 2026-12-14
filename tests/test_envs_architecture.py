"""守卫 envs/ 的分层依赖与目录架构契约（静态 AST 校验，不启动 DSS 或 Torch）。"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVS_ROOT = ROOT / "envs"

COMMON_PACKAGES = {"grid_common", "render_common"}
SCENARIO_PACKAGES = {
    "vvc",
    "der_vvc",
    "dsr",
    "district_dispatch",
    "cbess",
    "lfc",
    "distribution_sandbox",
}
RETIRED_PREFIXES = ("envs.powergrid", "envs.smartgrid", "envs.stackelberg")


def _iter_imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def test_envs_has_no_retired_package_imports():
    """envs/ 下不得残留已更名或已移除的旧包导入。"""
    offenders = []
    for py in sorted(ENVS_ROOT.rglob("*.py")):
        for module in _iter_imported_modules(py):
            if any(module == p or module.startswith(p + ".") for p in RETIRED_PREFIXES):
                offenders.append((py.relative_to(ROOT).as_posix(), module))
    assert not offenders, f"发现已退役包导入：{offenders}"


def test_common_packages_never_import_scenario_packages():
    """公共底座（grid_common / render_common）禁止反向依赖任何任务场景包。"""
    offenders = []
    for pkg in COMMON_PACKAGES:
        for py in sorted((ENVS_ROOT / pkg).rglob("*.py")):
            for module in _iter_imported_modules(py):
                if module.startswith("envs."):
                    target = module.split(".")[1]
                    if target in SCENARIO_PACKAGES:
                        offenders.append((py.relative_to(ROOT).as_posix(), module))
    assert not offenders, f"公共底座反向依赖场景包：{offenders}"


def test_scenario_packages_do_not_cross_import():
    """任务场景之间禁止横向耦合导入，共享逻辑须下沉至公共底座。"""
    offenders = []
    for pkg in SCENARIO_PACKAGES:
        for py in sorted((ENVS_ROOT / pkg).rglob("*.py")):
            for module in _iter_imported_modules(py):
                if module.startswith("envs."):
                    target = module.split(".")[1]
                    if target in SCENARIO_PACKAGES and target != pkg:
                        offenders.append((py.relative_to(ROOT).as_posix(), module))
    assert not offenders, f"任务场景之间存在横向导入：{offenders}"


def test_every_active_env_package_has_readme():
    """envs/ 根目录、公共底座与每个保留的场景包都应提供简明 README。"""
    required = [
        ENVS_ROOT / "README.md",
        *(ENVS_ROOT / pkg / "README.md" for pkg in sorted(COMMON_PACKAGES | SCENARIO_PACKAGES)),
    ]
    missing = [p.relative_to(ROOT).as_posix() for p in required if not p.is_file()]
    assert not missing, f"缺少目录说明文档：{missing}"
