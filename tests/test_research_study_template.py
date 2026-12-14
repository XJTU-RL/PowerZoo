"""独立科研仓脚手架模板的结构与真实物理冒烟回归测试。"""

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates/research-study-template"
PRIVATE_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/|/root/)")


def test_research_study_template_structure_and_pinning():
    """模板须包含版本锁定、协议、配置、外层 Wrapper 示例及独立 Overleaf 规范。"""
    required = [
        "README.md",
        "STUDY_PROTOCOL.md",
        "pyproject.toml",
        ".gitignore",
        "configs/study_vvc_13bus.yaml",
        "src/study_example/__init__.py",
        "src/study_example/wrapper.py",
        "src/study_example/run_study.py",
        "OVERLEAF.md",
    ]
    for rel in required:
        path = TEMPLATE / rel
        assert path.is_file(), f"模板缺失必要文件：{rel}"
        text = path.read_text(encoding="utf-8")
        assert not PRIVATE_PATH_PATTERN.search(text), f"模板含本机绝对路径：{rel}"

    assert not (TEMPLATE / "paper").exists(), "模板须为 Git 子模块预留空路径"
    pyproject = (TEMPLATE / "pyproject.toml").read_text(encoding="utf-8")
    assert "PowerZoo @ git+https://github.com/XJTU-RL/PowerZoo.git@" in pyproject


def test_research_study_template_runs_real_ieee13_paired_control_check(tmp_path):
    """端到端运行模板脚本：外层 Wrapper 须真实观测到 IEEE 13 双动作物理变化并输出账本。"""
    output = tmp_path / "ledger.json"
    result = subprocess.run(
        [
            sys.executable,
            str(TEMPLATE / "src/study_example/run_study.py"),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.is_file()

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["system_name"] == "13Bus"
    low = report["arms"]["all_low"]
    high = report["arms"]["all_high"]
    assert low["dss_converged"] and high["dss_converged"]
    assert abs(low["active_balance_error_kw"]) < 0.05
    assert abs(high["active_balance_error_kw"]) < 0.05
    assert low["cap_status"] != high["cap_status"]
    assert low["reg_taps"] != high["reg_taps"]
    assert high["v_mean"] > low["v_mean"] + 0.05
    assert report["delta"]["v_mean_diff_pu"] > 0.05
