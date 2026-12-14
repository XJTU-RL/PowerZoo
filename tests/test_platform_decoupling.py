"""平台核与科研线解耦架构守卫测试。

确保平台核心代码包不反向依赖 ``research/``，且公共实验配置不硬编码本机绝对路径。
"""

import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_PACKAGES = (
    "powerzoo", "envs", "algorithms", "models", "runners", "utils", "common",
    "scripts", "evaluation", "benchmarks",
)
PRIVATE_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:\\|/Users/|/home/|/root/)"
)


def find_research_imports(source: str, filename: str = "<memory>"):
    """返回源码中所有导入 ``research`` 或 ``research.*`` 的 (行号, 模块名) 列表。"""
    tree = ast.parse(source, filename=filename)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "research" or alias.name.startswith("research."):
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.module and (
                node.module == "research" or node.module.startswith("research.")
            ):
                hits.append((node.lineno, node.module))
    return hits


def test_find_research_imports_detects_direct_and_submodule_imports():
    """负例验证：守卫函数必须能稳定捕获直接与子模块反向导入。"""
    sample = (
        "import os\n"
        "import research\n"
        "from research.lfc_dual_pcc import study_policy\n"
        "from envs.vvc import vvc_env\n"
    )
    hits = find_research_imports(sample)
    assert hits == [(2, "research"), (3, "research.lfc_dual_pcc")]


def test_platform_packages_do_not_import_research():
    """平台核心包与公共脚本严禁反向依赖 research/。"""
    violations = []
    for package in PLATFORM_PACKAGES:
        base = ROOT / package
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8-sig")
            for lineno, module in find_research_imports(text, str(py_file)):
                rel = py_file.relative_to(ROOT).as_posix()
                violations.append(f"{rel}:{lineno} -> {module}")
    assert not violations, "平台核心代码存在反向导入 research/：\n" + "\n".join(violations)


def test_experiment_configs_contain_no_machine_specific_absolute_paths():
    """公共实验配置不得包含本机绝对路径，以保证跨平台与跨机器复现。"""
    violations = []
    for folder in (ROOT / "configs/experiments", ROOT / "configs/envs_cfgs"):
        if not folder.exists():
            continue
        for cfg in sorted(folder.rglob("*.yaml")):
            text = cfg.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                stripped = line.split("#", 1)[0]
                if PRIVATE_PATH_PATTERN.search(stripped):
                    rel = cfg.relative_to(ROOT).as_posix()
                    violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert not violations, "公共配置包含本机绝对路径：\n" + "\n".join(violations)
