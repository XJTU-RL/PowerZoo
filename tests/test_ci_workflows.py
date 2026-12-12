"""跨平台分层 CI 工作流配置语法与核心门禁契约校验。"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"


def _load_workflow(name: str) -> dict:
    path = WORKFLOWS / name
    assert path.is_file(), f"缺少工作流文件：{path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_all_workflows_are_valid_yaml():
    files = sorted(WORKFLOWS.glob("*.yml"))
    assert len(files) >= 3
    for wf in files:
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        assert "jobs" in parsed and parsed["jobs"]


def test_pr_ci_enforces_decoupling_packaging_and_pip_check():
    ci_text = (WORKFLOWS / "python-app.yml").read_text(encoding="utf-8")
    win_text = (WORKFLOWS / "windows-runtime.yml").read_text(encoding="utf-8")

    for text in (ci_text, win_text):
        assert "pip check" in text
        assert "check_runtime.py --train" in text
        assert "test_platform_decoupling.py" in text
        assert "test_packaging_contract.py" in text
        assert "test_ci_workflows.py" in text

    # Windows PR 门禁应覆盖 IEEE34 参考与多会话快照回归，且不在特征分支 push 重复触发
    assert "test_vvc_ieee34_native_reference.py" in win_text
    assert "test_multi_session_snapshot.py" in win_text
    assert "test_benchmark_vvc.py" in win_text
    assert "test_plugin_replay.py" in win_text
    assert "test_evaluation_metrics.py" in win_text
    assert "test_grid_measurements.py" in win_text
    assert "test_smartds_source.py" in win_text
    assert "test_scale_optimizations.py" in win_text
    win_data = _load_workflow("windows-runtime.yml")
    triggers = win_data.get(True) or win_data.get("on")
    assert triggers["push"]["branches"] == ["main"]


def test_nightly_matrix_covers_pettingzoo_and_scale_benchmark():
    nightly = _load_workflow("nightly-full-matrix.yml")
    triggers = nightly.get(True) or nightly.get("on")
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers

    text = (WORKFLOWS / "nightly-full-matrix.yml").read_text(encoding="utf-8")
    assert "pettingzoo" in text
    assert "test_vvc_parallel_protocol.py" in text
    assert "test_parallel_and_wrappers.py" in text
    assert "POWERZOO_DISCRETE_VVC_SMOKE" in text
    assert "benchmark_scale.py" in text
