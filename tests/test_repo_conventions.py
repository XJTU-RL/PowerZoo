"""仓库约定检查脚本的行为回归：分支命名、提交署名和 PR 正文章节。"""

import os
import subprocess

import pytest

from scripts import check_repo_conventions as conventions

OWNER = (conventions.EXPECTED_NAME, conventions.EXPECTED_EMAIL)
ALICE = ("Alice", "alice@example.com")


def run_git(root, *args, env=None):
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch):
    """屏蔽用户与系统 Git 配置，临时仓库的行为不依赖本机设置。"""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def commit(root, message, identity=OWNER):
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": identity[0],
        "GIT_AUTHOR_EMAIL": identity[1],
        "GIT_COMMITTER_NAME": identity[0],
        "GIT_COMMITTER_EMAIL": identity[1],
    }
    run_git(root, "commit", "-q", "--allow-empty", "-m", message, env=env)


def make_repo(tmp_path, name, identity):
    root = tmp_path / name
    run_git(tmp_path, "init", "-q", "-b", "main", str(root))
    run_git(root, "config", "user.name", identity[0])
    run_git(root, "config", "user.email", identity[1])
    (root / "file.txt").write_text("x\n", encoding="utf-8")
    run_git(root, "add", "file.txt")
    commit(root, "初始提交", identity)
    return root


def levels(findings):
    return [level for level, _ in findings]


def set_identity(repo):
    run_git(repo, "config", "user.name", OWNER[0])
    run_git(repo, "config", "user.email", OWNER[1])


def test_new_branch_must_use_the_topic_prefix(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    run_git(root, "checkout", "-q", "-b", "codex/old-style")
    assert levels(conventions.check_branch(root)) == ["error"]
    run_git(root, "branch", "-m", "sheldon123z/config-pipeline")
    assert levels(conventions.check_branch(root)) == ["ok"]


def test_existing_remote_branch_keeps_its_name(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    run_git(root, "update-ref", "refs/remotes/origin/benchmark/legacy", "HEAD")
    run_git(root, "checkout", "-q", "-b", "benchmark/legacy")
    assert levels(conventions.check_branch(root)) == ["ok"]


def test_main_must_not_carry_unpushed_commits(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    assert levels(conventions.check_branch(root)) == ["skip"]
    run_git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    commit(root, "本地开发提交")
    assert levels(conventions.check_branch(root)) == ["error"]
    run_git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    assert levels(conventions.check_branch(root)) == ["ok"]


def test_main_worktree_must_stay_on_main(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    (root / ".claude" / "worktrees").mkdir(parents=True)
    task = root / ".claude" / "worktrees" / "task"
    run_git(root, "worktree", "add", "-q", "-b", "sheldon123z/task", str(task))
    assert conventions.check_worktree(task) == []
    run_git(root, "checkout", "-q", "-b", "sheldon123z/other")
    assert levels(conventions.check_worktree(root)) == ["error"]
    assert conventions.check_worktree(task) == []


def test_standalone_clone_may_work_on_a_task_branch(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    clone = tmp_path / "clone"
    run_git(root, "branch", "sheldon123z/task")
    run_git(tmp_path, "clone", "-q", "--single-branch", "-b", "sheldon123z/task", str(root), str(clone))
    set_identity(clone)
    assert levels(conventions.check_worktree(clone)) == []
    assert conventions.is_primary_workspace(root) is False


@pytest.mark.parametrize(
    "message",
    [
        "修复问题\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        "修复问题\n\nco-authored-by: Codex <noreply@openai.com>",
        "🤖 Generated with [Claude Code](https://claude.com/claude-code)\n\n修复问题",
    ],
)
def test_tool_attribution_in_commit_messages_is_rejected(tmp_path, message):
    root = make_repo(tmp_path, "repo", ALICE)
    commit(root, message, ALICE)
    findings = conventions.check_commits(root, "HEAD~1", "HEAD")
    assert levels(findings) == ["error"]
    assert "工具署名" in findings[0][1]


def test_tool_or_bot_identities_are_rejected_for_everyone(tmp_path):
    root = make_repo(tmp_path, "repo", ALICE)
    commit(root, "自动修复", ("Copilot", "198982749+Copilot@users.noreply.github.com"))
    findings = conventions.check_commits(root, "HEAD~1", "HEAD")
    assert levels(findings) == ["error", "error"]
    assert {text.split("身份为工具或机器人")[0].rsplit(" ", 1)[-1] for _, text in findings} == {
        "作者",
        "提交者",
    }


def test_owner_checkout_requires_matching_identity_and_chinese_subject(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    commit(root, "修复问题", ("Someone", "someone@example.com"))
    commit(root, "fix the bug")
    findings = conventions.check_commits(root, "HEAD~2", "HEAD")
    assert levels(findings) == ["error", "error"]
    assert any("署名应为" in text and "Someone" in text for _, text in findings)
    assert any("应使用中文" in text for _, text in findings)
    commit(root, "修复问题")
    assert levels(conventions.check_commits(root, "HEAD~1", "HEAD")) == ["ok"]


def test_other_checkouts_only_check_identity_free_rules(tmp_path):
    root = make_repo(tmp_path, "repo", ALICE)
    commit(root, "fix the bug", ALICE)
    assert levels(conventions.check_commits(root, "HEAD~1", "HEAD")) == ["ok"]


def test_missing_base_is_a_warning_not_a_crash(tmp_path):
    root = make_repo(tmp_path, "repo", OWNER)
    assert levels(conventions.check_commits(root, "origin/absent", "HEAD")) == ["warning"]


def test_pr_body_requires_all_four_sections():
    body = "\n".join(f"## {section}\n\n说明" for section in conventions.PR_SECTIONS)
    assert levels(conventions.check_pr_body(body)) == ["ok"]
    assert conventions.missing_pr_sections("## 变更摘要\n\n### 验证记录") == [
        "Mock 与真实数据状态",
        "风险与回滚",
    ]


def test_cli_exits_nonzero_on_error(tmp_path, capsys):
    body = tmp_path / "pr.md"
    body.write_text("## 变更摘要\n", encoding="utf-8")
    assert conventions.main(["pr-body", "--pr-body", str(body)]) == 1
    body.write_text(
        "\n".join(f"## {section}\n\n说明" for section in conventions.PR_SECTIONS),
        encoding="utf-8",
    )
    assert conventions.main(["pr-body", "--pr-body", str(body)]) == 0
    assert "[ok]" in capsys.readouterr().out
