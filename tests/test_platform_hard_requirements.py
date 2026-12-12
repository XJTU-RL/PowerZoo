"""平台跨平台硬要求的静态守卫。

公共模块和脚本不得在顶层无条件导入单一平台专有的模块；文本读写显式指定编码；
缩进不引入制表符。PR #79 的 Windows 导入失败属于同一类问题，这里防止回归。
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_PACKAGES = (
    "envs",
    "algorithms",
    "runners",
    "utils",
    "common",
    "models",
    "scripts",
    "training_ui",
    "evaluation",
    "benchmarks",
)
POSIX_ONLY = frozenset({"resource", "fcntl", "pwd", "grp", "termios", "posix", "tty", "pty"})
WINDOWS_ONLY = frozenset({"msvcrt", "winreg", "_winapi", "winsound"})
TEXT_MODE_OPENERS = ("read_text", "write_text")


def public_python_files():
    for package in PUBLIC_PACKAGES:
        yield from sorted((ROOT / package).rglob("*.py"))


def imported_names(node):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module]
    return []


def unconditional_platform_imports(source, filename="<memory>"):
    """返回模块顶层无条件导入的平台专用模块 (行号, 模块名)。

    包在 ``try``、``if TYPE_CHECKING`` 或函数内部的导入不在此列。
    """
    tree = ast.parse(source, filename=filename)
    hits = []
    for node in tree.body:
        for name in imported_names(node):
            if name.split(".")[0] in POSIX_ONLY | WINDOWS_ONLY:
                hits.append((node.lineno, name))
    return hits


def text_io_without_encoding(source, filename="<memory>"):
    """返回未显式给出编码的文本读写调用行号（二进制模式不计）。"""
    tree = ast.parse(source, filename=filename)
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_open = isinstance(func, ast.Name) and func.id == "open"
        pathlib_receiver = (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "Path"
        )
        if not is_open and not (
            isinstance(func, ast.Attribute)
            and (func.attr in TEXT_MODE_OPENERS or (func.attr == "open" and pathlib_receiver))
        ):
            continue
        keywords = {keyword.arg for keyword in node.keywords}
        if "encoding" in keywords:
            continue
        mode = None
        if is_open and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            mode = node.args[1].value
        for keyword in node.keywords:
            if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
                mode = keyword.value.value
        if isinstance(mode, str) and "b" in mode:
            continue
        lines.append(node.lineno)
    return sorted(lines)


def test_unconditional_platform_imports_are_detected_with_negative_examples():
    conditional = (
        "import sys\n"
        "try:\n"
        "    import resource\n"
        "except ImportError:\n"
        "    resource = None\n"
        "if sys.platform == 'win32':\n"
        "    import msvcrt\n"
        "def read_fd():\n"
        "    import fcntl\n"
    )
    assert unconditional_platform_imports(conditional) == []
    broken = "import resource\nfrom fcntl import ioctl\nimport winreg\nfrom typing import TYPE_CHECKING\n"
    assert unconditional_platform_imports(broken) == [
        (1, "resource"),
        (2, "fcntl"),
        (3, "winreg"),
    ]


def test_public_code_has_no_unconditional_platform_imports():
    violations = []
    for path in public_python_files():
        source = path.read_text(encoding="utf-8-sig")
        for lineno, module in unconditional_platform_imports(source, str(path)):
            violations.append(f"{path.relative_to(ROOT).as_posix()}:{lineno} -> {module}")
    assert not violations, "公共代码在顶层无条件导入平台专用模块：\n" + "\n".join(violations)


def test_text_io_encoding_detection_distinguishes_modes():
    source = (
        "from pathlib import Path\n"
        "open('a.txt')\n"
        "open('b.txt', encoding='utf-8')\n"
        "open('c.bin', 'rb')\n"
        "Path('d').read_text()\n"
        "Path('e').write_text('x', encoding='utf-8')\n"
        "Path('f').open(mode='rb')\n"
    )
    assert text_io_without_encoding(source) == [2, 5]


def test_public_text_io_without_explicit_encoding_does_not_grow():
    """既有调用作为上限；新增读写必须写明 encoding。"""
    baseline = 21
    violations = []
    for path in public_python_files():
        for lineno in text_io_without_encoding(
            path.read_text(encoding="utf-8-sig"), str(path)
        ):
            violations.append(f"{path.relative_to(ROOT).as_posix()}:{lineno}")
    assert len(violations) <= baseline, (
        "新增了未显式指定编码的文本读写（请补 encoding=），"
        f"当前 {len(violations)} 处，上限 {baseline}：\n" + "\n".join(violations)
    )


def test_public_indentation_does_not_introduce_tabs():
    """既有文件作为上限；新增 Python 代码使用 4 个空格缩进。"""
    baseline = 64
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in public_python_files()
        if re.search(r"(?m)^[ \t]*\t", path.read_text(encoding="utf-8-sig"))
    ]
    assert len(offenders) <= baseline, (
        f"含制表符缩进的文件增加到 {len(offenders)} 个，上限 {baseline}：\n"
        + "\n".join(offenders)
    )


def test_ci_runs_the_minimum_supported_python():
    setup = (ROOT / "setup.py").read_text(encoding="utf-8")
    minimum = re.search(r"python_requires\s*=\s*\">=\s*(\d+\.\d+)\"", setup).group(1)
    for name in ("python-app.yml", "windows-runtime.yml"):
        workflow = yaml.safe_load(
            (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        )
        assert minimum in json.dumps(workflow), (
            f"{name} 未在最低支持版本 Python {minimum} 上运行"
        )
    assert sys.version_info >= tuple(map(int, minimum.split(".")))


def test_shared_worktree_directory_is_ignored():
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", ".claude/worktrees/probe"],
    )
    assert result.returncode == 0, ".claude/worktrees/ 应被 Git 忽略"
