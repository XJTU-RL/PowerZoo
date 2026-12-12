"""核对分支、提交署名和 PR 正文的仓库约定；只读，不修改 Git 状态。

仓库身份配置为本人的检出检查全部规则；CI 或他人的检出只检查与身份无关的规则
（工具署名和 PR 正文章节）。用法::

    python scripts/check_repo_conventions.py              # 全部适用检查
    python scripts/check_repo_conventions.py commits      # 仅提交
    python scripts/check_repo_conventions.py pr-body --pr-body FILE
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys

EXPECTED_NAME = "sheldon123z"
EXPECTED_EMAIL = "zhengxiaodongfl@gmail.com"
BRANCH_PATTERN = re.compile(r"^sheldon123z/[A-Za-z0-9][A-Za-z0-9._/-]*$")
PR_SECTIONS = ("变更摘要", "Mock 与真实数据状态", "验证记录", "风险与回滚")
HEADING = re.compile(r"(?m)^#{1,6}[ \t]*(.+?)[ \t]*$")
TOOL_ATTRIBUTION = re.compile(
    r"(?im)^[ \t]*(?:co-authored-by|generated-(?:with|by))[ \t]*:"
    r"|generated (?:with|by)\b|🤖"
)
TOOL_IDENTITY = re.compile(r"(?i)\b(claude|codex|copilot|openai|anthropic|chatgpt|glm|zcode)\b")
CJK = re.compile(r"[\u4e00-\u9fff]")
MAIN_BRANCH = "main"
REMOTE_MAIN = "refs/remotes/origin/main"


def git(root, *args):
    """运行 git 并返回去除首尾空白的输出；失败时返回 None。"""
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def current_branch(root):
    """返回当前分支名；游离 HEAD 时返回 None。"""
    return git(root, "branch", "--show-current") or None


def configured_identity(root):
    """返回检出配置的 (姓名, 邮箱)；任一缺失时返回 None。"""
    name = git(root, "config", "user.name")
    email = git(root, "config", "user.email")
    if name and email:
        return name, email
    return None


def is_owner_checkout(root):
    """检出身份是否就是约定的提交身份。"""
    return configured_identity(root) == (EXPECTED_NAME, EXPECTED_EMAIL)


def is_main_worktree(root):
    """是否位于共享 Git 目录所在的主工作区（而非任务 worktree 或独立克隆）。"""
    common = git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    inner = git(root, "rev-parse", "--path-format=absolute", "--git-dir")
    if common is None or inner is None:
        return False
    return os.path.normcase(common) == os.path.normcase(inner)


def branch_exists_on_remote(root, branch):
    """既有分支（已在远端）保留原名，不套用新命名规则。"""
    return bool(git(root, "branch", "-r", "--list", f"*/{branch}"))


def check_branch(root):
    """新分支使用 sheldon123z/<topic>；main 不带未推送的开发提交。"""
    branch = current_branch(root)
    if branch is None:
        return [("skip", "游离 HEAD：跳过分支命名检查")]
    if branch == MAIN_BRANCH:
        ahead = git(root, "rev-list", "--count", f"{REMOTE_MAIN}..{MAIN_BRANCH}")
        if ahead is None:
            return [("skip", f"找不到 {REMOTE_MAIN}：跳过 main 领先检查")]
        if ahead != "0":
            return [
                (
                    "error",
                    f"main 领先 {REMOTE_MAIN} {ahead} 个提交：开发改动应放在任务分支",
                )
            ]
        return [("ok", "main 不含未推送提交")]
    if BRANCH_PATTERN.match(branch):
        return [("ok", f"分支名 `{branch}` 符合约定")]
    if branch_exists_on_remote(root, branch):
        return [("ok", f"分支 `{branch}` 已在远端，保留原名")]
    return [("error", f"新分支 `{branch}` 应命名为 `sheldon123z/<topic>`")]


def is_primary_workspace(root):
    """是否为承载 main 与共享任务 worktree 目录的主工作区。

    独立克隆或任务 worktree 在自己的分支上工作属于正常情况，不适用主工作区只读规则。
    """
    if not is_main_worktree(root):
        return False
    has_main = git(root, "rev-parse", "--verify", "--quiet", "refs/heads/main")
    return has_main is not None and (root / ".claude" / "worktrees").is_dir()


def check_worktree(root):
    """主工作区保持 main；任务分支在独立 worktree 检出。"""
    branch = current_branch(root)
    if branch and branch != MAIN_BRANCH and is_primary_workspace(root):
        return [
            (
                "error",
                f"主工作区只读：任务分支 `{branch}` 应在独立 worktree 中检出",
            )
        ]
    return []


def commit_records(root, base, head):
    """返回 base..head 内每个非合并提交的 (sha, 作者, 提交者, 标题, 正文)。"""
    shas = git(root, "rev-list", "--no-merges", f"{base}..{head}")
    if shas is None:
        return None
    records = []
    for sha in filter(None, shas.splitlines()):
        raw = git(
            root, "show", "-s", "--format=%an%x00%ae%x00%cn%x00%ce%x00%s%x00%b", sha
        )
        if raw is None:
            continue
        author_name, author_email, committer_name, committer_email, subject, body = raw.split(
            "\x00", 5
        )
        records.append(
            (
                sha[:10],
                (author_name, author_email),
                (committer_name, committer_email),
                subject,
                body,
            )
        )
    return records


def check_commits(root, base, head):
    """提交不带工具署名；本人的检出还须署名一致、标题使用中文。"""
    records = commit_records(root, base, head)
    if records is None:
        return [
            (
                "warning",
                f"找不到基线 {base}：先 git fetch，或用 --base 指定基线后再检查提交",
            )
        ]
    if not records:
        return [("ok", f"{base}..{head} 没有待检查的提交")]
    owner = is_owner_checkout(root)
    expected = (EXPECTED_NAME, EXPECTED_EMAIL)
    findings = []
    for sha, author, committer, subject, body in records:
        message = f"{subject}\n{body}"
        if TOOL_ATTRIBUTION.search(message):
            findings.append(("error", f"{sha} 提交说明含工具署名或 Co-authored-by 尾注"))
        for role, (name, email) in (("作者", author), ("提交者", committer)):
            if TOOL_IDENTITY.search(f"{name} {email}"):
                findings.append(("error", f"{sha} {role}身份为工具或机器人：{name} <{email}>"))
        if not owner:
            continue
        if author != expected or committer != expected:
            findings.append(
                (
                    "error",
                    f"{sha} 署名应为 {EXPECTED_NAME} <{EXPECTED_EMAIL}>，"
                    f"实际作者 {author[0]} <{author[1]}>、提交者 {committer[0]} <{committer[1]}>",
                )
            )
        if not CJK.search(subject):
            findings.append(("error", f"{sha} 提交标题应使用中文：{subject}"))
    if not findings:
        scope = "全部规则" if owner else "与身份无关的规则"
        findings.append(("ok", f"{len(records)} 个提交通过检查（{scope}）"))
    return findings


def missing_pr_sections(body):
    """返回 PR 正文缺少的必备章节。"""
    headings = {" ".join(title.split()) for title in HEADING.findall(body)}
    return [section for section in PR_SECTIONS if section not in headings]


def check_pr_body(body):
    """PR 正文包含四章节。"""
    missing = missing_pr_sections(body)
    if missing:
        return [("error", "PR 正文缺少章节：" + "、".join(f"「{m}」" for m in missing))]
    return [("ok", "PR 正文包含全部四个章节")]


def collect(args):
    root = pathlib.Path(args.root).resolve()
    checks = {
        "branch": lambda: check_branch(root),
        "worktree": lambda: check_worktree(root),
        "commits": lambda: check_commits(root, args.base, args.head),
    }
    if args.command == "pr-body":
        body = (
            sys.stdin.read()
            if args.pr_body == "-"
            else pathlib.Path(args.pr_body).read_text(encoding="utf-8")
        )
        return check_pr_body(body)
    names = ("branch", "worktree", "commits") if args.command == "all" else (args.command,)
    findings = []
    for name in names:
        for level, message in checks[name]():
            findings.append((level, f"[{name}] {message}"))
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", default="all", choices=("all", "branch", "worktree", "commits", "pr-body"))
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    parser.add_argument("--base", default=REMOTE_MAIN, help="已合并基线（默认 origin/main）")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--pr-body", help="PR 正文文件；`-` 表示从标准输入读取")
    args = parser.parse_args(argv)
    failed = False
    for level, message in collect(args):
        failed |= level == "error"
        print(f"[{level}] {message}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
