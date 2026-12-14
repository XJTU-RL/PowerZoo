"""打包边界与依赖分层契约测试。"""

import ast
from pathlib import Path
import subprocess
import sys

from setuptools import find_packages

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_TOP_LEVEL = {
    "archive",
    "docs",
    "huggingface_spaces",
    "papers-repro",
    "research",
    "templates",
    "tests",
}


def _load_setup_constants():
    source = (ROOT / "setup.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="setup.py")
    excludes = None
    extras_keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PACKAGE_EXCLUDES":
                    excludes = ast.literal_eval(node.value)
        elif isinstance(node, ast.keyword) and node.arg == "extras_require":
            if isinstance(node.value, ast.Dict):
                for key in node.value.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        extras_keys.add(key.value)
    return excludes, extras_keys


def test_setup_packages_exclude_non_runtime_directories():
    """分发包须包含平台核心包，且不得打入 tests/templates/research/archive 等目录。"""
    excludes, extras_keys = _load_setup_constants()
    assert excludes is not None, "setup.py 缺少 PACKAGE_EXCLUDES 声明"
    discovered = set(find_packages(where=str(ROOT), exclude=excludes))
    for core in ("powerzoo", "powerzoo.api", "envs", "algorithms", "runners", "utils", "common", "evaluation", "benchmarks"):
        assert core in discovered, f"平台核心包未被打包：{core}"
    leaked = [
        pkg
        for pkg in discovered
        if pkg.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL
    ]
    assert not leaked, f"非运行时目录被误打入分发包：{leaked}"
    assert {"dev", "pettingzoo", "viz", "docs"}.issubset(extras_keys)


def test_setup_metadata_queries_cleanly():
    """setup.py 元数据命令须跨平台干净退出并返回正确包名与版本。"""
    result = subprocess.run(
        [sys.executable, "setup.py", "--name", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines[-2:] == ["PowerZoo", "1.0.0"]
