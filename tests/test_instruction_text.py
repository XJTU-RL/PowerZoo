"""根指令文本的预算与新鲜度守卫。

AGENTS.md 只保留自动检查覆盖不到的判断；可机械执行的约定住在
scripts/check_repo_conventions.py 和各守卫测试里。这里防止规则说明重新长回根指令，
其他工具的专属指令文件重新出现，或留下过期的任务指针（失效的分支、不存在的文件、
本机路径、提交号）。
"""

import re
from pathlib import Path

import pytest

from utils.config_validation import environment_family
from utils.environment_registry import ENVIRONMENTS

ROOT = Path(__file__).resolve().parents[1]
BYTE_BUDGET = {"AGENTS.md": 1536}
# 其他工具的根指令文件若被重新引入，只能是不超过此预算、指向 AGENTS.md 的指针。
POINTER_BUDGET = 256
TOOL_ONLY_FILES = (
    "CLAUDE.md",
    ".claude/agents/*.md",
    ".github/instructions/*.instructions.md",
    ".copilot-*.md",
)
# 被忽略的共享目录在全新检出里不存在，不能按“文件必须存在”核对。
IGNORED_PATHS = (".claude/worktrees", ".claude/worktrees/")
COMMIT_SHA = re.compile(r"(?<![0-9a-zA-Z])(?=[0-9a-f]{7,40}(?![0-9a-zA-Z]))(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}")
MACHINE_PATH = re.compile(
    r"(?:[A-Za-z]:\\[^\s`\"'<>]*|/Users/[^\s`\"'<>]*|/home/[^\s`\"'<>]*|/tmp/[^\s`\"'<>]*)"
)
BACKTICK = re.compile(r"`([^`\n]+)`")
SLASH_PATH = re.compile(r"(?:\.?[\w-]+/)+[\w.-]+")


def root_instruction(name):
    return (ROOT / name).read_text(encoding="utf-8")


def repo_paths(text):
    """返回文本中反引号里写出的仓库相对路径。"""
    found = set()
    for token in BACKTICK.findall(text):
        if any(char in token for char in "<>{}*"):
            continue
        token = re.sub(r"https?://\S+", " ", token)
        for path in SLASH_PATH.findall(token):
            found.add(path.rstrip("/.,;:"))
    return found


def test_repo_path_extraction_ignores_placeholders_and_urls():
    text = "见 `docs/a.md`、`sheldon123z/<topic>`、`.claude/worktrees/` 与 `https://x/y.md`。"
    assert repo_paths(text) == {"docs/a.md", ".claude/worktrees"}


@pytest.mark.parametrize("name", sorted(BYTE_BUDGET))
def test_root_instruction_fits_its_byte_budget(name):
    size = len((ROOT / name).read_bytes())
    assert size <= BYTE_BUDGET[name], (
        f"{name} 为 {size} 字节，超出预算 {BYTE_BUDGET[name]}："
        "可机械执行的规则应写成检查或测试，而不是加回根指令"
    )


@pytest.mark.parametrize("name", sorted(BYTE_BUDGET))
def test_root_instruction_only_references_existing_paths(name):
    missing = [
        path
        for path in sorted(repo_paths(root_instruction(name)))
        if not path.startswith(IGNORED_PATHS) and not (ROOT / path).exists()
    ]
    assert not missing, f"{name} 引用了仓库里不存在的路径：{missing}"


@pytest.mark.parametrize("name", sorted(BYTE_BUDGET))
def test_root_instruction_carries_no_session_debris(name):
    text = root_instruction(name)
    assert not COMMIT_SHA.findall(text), f"{name} 不应写死提交号"
    assert not MACHINE_PATH.findall(text), f"{name} 不应包含本机路径"


def test_agents_md_is_the_only_root_instruction_source():
    """约定只有 AGENTS.md 一份：其他工具的专属指令文件不随仓库维护。

    Claude Code 与 Copilot 的指令文件不被当前工具链加载，子代理人格也没有被任何入口
    引用；它们只会在别处留下一份会过期的规则。CLAUDE.md 若被重新引入，只能是指针。
    """
    pointer = ROOT / "CLAUDE.md"
    if pointer.exists():
        assert len(pointer.read_bytes()) <= POINTER_BUDGET and "AGENTS.md" in pointer.read_text(
            encoding="utf-8"
        ), "CLAUDE.md 只能是指向 AGENTS.md 的一行指针，不再复述规则"
    stray = [pattern for pattern in TOOL_ONLY_FILES[1:] if any(ROOT.glob(pattern))]
    assert not stray, f"仓库不再维护其他工具的指令文件，请删除：{stray}"


def test_root_instruction_points_at_the_conventions_check():
    assert "check_repo_conventions.py" in root_instruction("AGENTS.md")


def docs_linked_from_root_instructions():
    """根指令要求阅读的文档：Markdown 链接与反引号里的 .md 路径。"""
    linked = set()
    for name in BYTE_BUDGET:
        text = root_instruction(name)
        for target in re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", text):
            if not target.startswith(("http:", "https:", "#")):
                linked.add(target.split("#", 1)[0])
        linked.update(
            path
            for path in repo_paths(text)
            if path.startswith("docs/") and path.endswith((".md", ".html"))
        )
    return sorted(
        path
        for path in linked
        if path not in BYTE_BUDGET and (ROOT / path).is_file()
    )


@pytest.mark.parametrize("path", docs_linked_from_root_instructions())
def test_docs_linked_from_root_instructions_carry_no_session_debris(path):
    """被指定阅读的文档不能是带本机路径和提交号的历史记录。"""
    text = (ROOT / path).read_text(encoding="utf-8")
    shas, paths = COMMIT_SHA.findall(text), MACHINE_PATH.findall(text)
    assert not shas and not paths, (
        f"{path} 是根指令要求阅读的文档，却含有 {len(paths)} 处本机路径和 {len(shas)} 个提交号；"
        "历史验证记录不应被指定为必读"
    )


def test_navigation_doc_lists_every_environment_family():
    """《环境说明》的任务表必须覆盖注册表里的每个家族，且不列未注册的家族。"""
    text = (ROOT / "PowerZoo环境说明.md").read_text(encoding="utf-8")
    table = text.split("## 任务与入口", 1)[1].split("\n## ", 1)[0]
    listed = {
        environment_family(token)
        for row in table.splitlines()
        if row.startswith("|")
        for token in re.findall(r"`([\w]+)`", row.split("|")[1])
    }
    assert listed == set(ENVIRONMENTS), (
        f"环境说明的任务表与 ENVIRONMENTS 不一致：缺少 {sorted(set(ENVIRONMENTS) - listed)}，"
        f"多出 {sorted(listed - set(ENVIRONMENTS))}"
    )


def test_ci_wires_the_conventions_and_simulation_input_guards():
    import yaml

    conventions_wf = yaml.safe_load(
        (ROOT / ".github/workflows/repo-conventions.yml").read_text(encoding="utf-8")
    )
    triggers = conventions_wf.get(True) or conventions_wf.get("on")
    pr_types = set(triggers["pull_request"].get("types", ()))
    assert {"opened", "synchronize", "reopened", "edited"} <= pr_types, (
        "PR 正文章节检查必须在编辑正文（edited）时重新触发"
    )
    conventions = "\n".join(
        step.get("run", "") for step in conventions_wf["jobs"]["conventions"]["steps"]
    )
    assert "check_repo_conventions.py commits" in conventions
    assert "check_repo_conventions.py pr-body" in conventions
    app = yaml.safe_load((ROOT / ".github/workflows/python-app.yml").read_text(encoding="utf-8"))
    for name, job in (
        ("python-app.yml", "test"),
        ("windows-runtime.yml", "windows-cpu"),
    ):
        workflow = app if name == "python-app.yml" else yaml.safe_load(
            (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
        )
        runs = [step.get("run", "") for step in workflow["jobs"][job]["steps"]]
        guard = "git status --porcelain --untracked-files=all -- node_systems scenarios data"
        assert guard in "\n".join(runs), f"{name} 缺少“受控算例与研究数据未被改写”的检查步骤"
        after = runs[1 + next(i for i, run in enumerate(runs) if guard in run):]
        assert not any("pytest" in run or "check_runtime" in run for run in after), (
            f"{name} 的检查步骤必须排在会运行仿真的步骤之后"
        )


def test_scripts_index_names_every_script_and_nothing_else():
    """按仓库相对路径逐项核对，防止子目录脚本漏登记或同名误判。"""
    scripts = ROOT / "scripts"
    readme = (scripts / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"\bscripts/[\w./-]+\.(?:py|ps1)\b", readme))
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in scripts.rglob("*")
        if path.is_file() and path.suffix in {".py", ".ps1"}
    }
    assert named == actual, (
        f"未登记脚本：{sorted(actual - named)}；无效入口：{sorted(named - actual)}"
    )


def test_tests_readme_only_uses_registered_markers():
    """tests/README.md 示例里的 -m 表达式必须只用 pytest.ini 登记过的标记。"""
    ini = (ROOT / "pytest.ini").read_text(encoding="utf-8")
    block = re.search(r"(?m)^markers\s*=\s*\n((?:[ \t]+[^\n]*\n?)+)", ini)
    registered = {line.split(":", 1)[0].strip() for line in block.group(1).splitlines()}
    readme = (ROOT / "tests" / "README.md").read_text(encoding="utf-8")
    used = set()
    for expression in re.findall(r"pytest -m ([^\n`]*)", readme):
        used.update(
            token
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
            if token not in ("not", "and", "or")
        )
    assert used <= registered, f"tests/README.md 用了未登记的标记：{sorted(used - registered)}"


TOP_LEVEL = frozenset(
    "configs docs envs scripts tests utils runners algorithms models common node_systems "
    "scenarios data examples research archive .github .claude tools "
    "huggingface_spaces papers-repro constraints".split()
)
EXTERNAL_PATHS = ("data/external", ".claude/worktrees")


def test_reference_docs_only_mention_existing_repo_paths():
    """参考文档里写出的仓库路径必须存在：文档复述代码时最容易在这里腐烂。"""
    violations = []
    for doc in sorted((ROOT / "docs").rglob("*.md")):
        for path in sorted(repo_paths(doc.read_text(encoding="utf-8"))):
            if path.startswith(EXTERNAL_PATHS) or path.split("/")[0] not in TOP_LEVEL:
                continue
            if not (ROOT / path).exists():
                violations.append(f"{doc.relative_to(ROOT).as_posix()}: {path}")
    assert not violations, "参考文档引用了不存在的仓库路径：\n" + "\n".join(violations)


def test_pull_request_template_lists_the_four_sections():
    from scripts import check_repo_conventions

    template = (ROOT / ".github/PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert check_repo_conventions.missing_pr_sections(template) == []


def test_roadmap_records_no_machine_specific_paths():
    roadmap = (ROOT / "docs/development-roadmap.html").read_text(encoding="utf-8")
    assert not MACHINE_PATH.findall(roadmap), "路线图不应记录本机路径"


def test_docs_links_and_showcase_assets_exist():
    """检查相对链接和 Pages 指回主分支的链接，不向外部站点发送请求。"""
    from urllib.parse import unquote, urlsplit

    docs = ROOT / "docs"
    sources = [ROOT / "README.md", ROOT / "PowerZoo环境说明.md", *docs.rglob("*.md")]
    sources.extend([docs / "index.html", docs / "zh/index.html", docs / "development-roadmap.html"])
    missing = []
    for source in sources:
        text = source.read_text(encoding="utf-8")
        if source.suffix == ".md":
            links = re.findall(r"\]\(([^)\s]+)\)", text)
        else:
            links = re.findall(r'(?:src=|href=|"url":\s*)"([^"]+)"', text)
        for link in links:
            url = urlsplit(link)
            target = unquote(url.path)
            if not target:
                continue
            if url.netloc or url.scheme:
                match = re.fullmatch(r"/XJTU-RL/PowerZoo/(?:blob|tree)/main/(.+)", target)
                if url.netloc != "github.com" or not match:
                    continue
                path = ROOT / match.group(1)
            else:
                path = source.parent / target
            if not path.resolve().is_relative_to(ROOT) or not path.exists():
                missing.append(f"{source.relative_to(ROOT)} -> {link}")
    assert not missing, "\n".join(missing)
