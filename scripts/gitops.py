#!/usr/bin/env python3
"""GitHub worktree and pull-request workflow helper.

The commands in this file deliberately keep the mechanical parts of a PR
workflow in one place: create an isolated worktree, publish its branch,
create or update a GitHub pull request, and clean up after merge or closure.
GitHub API commands require ``GITHUB_TOKEN`` (``GH_TOKEN`` is accepted too).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class FlowError(RuntimeError):
    """An expected workflow failure with a user-facing message."""


@dataclass(frozen=True)
class GitHubRepo:
    owner: str
    repo: str

    @property
    def api_base(self) -> str:
        return f"https://api.github.com/repos/{self.owner}/{self.repo}"

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


def run(
    command: list[str],
    *,
    cwd: Path,
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if check and result.returncode:
        detail = ""
        if capture:
            detail = f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        raise FlowError(f"命令失败: {' '.join(command)}{detail}")
    return result


def git(
    repo: Path, args: list[str], *, capture: bool = False, check: bool = True
) -> str:
    return run(["git", *args], cwd=repo, capture=capture, check=check).stdout.strip() if capture else ""


def command_detail(result: subprocess.CompletedProcess[str]) -> str:
    parts = []
    if result.stdout:
        parts.append(f"stdout:\n{result.stdout.rstrip()}")
    if result.stderr:
        parts.append(f"stderr:\n{result.stderr.rstrip()}")
    return "\n".join(parts)


def repo_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FlowError(f"仓库目录不存在: {path}")
    try:
        top = git(path, ["rev-parse", "--show-toplevel"], capture=True)
    except FlowError as exc:
        raise FlowError(f"不是 Git 仓库: {path}") from exc
    return Path(top).resolve()


def common_git_dir(repo: Path) -> Path:
    return Path(
        git(repo, ["rev-parse", "--path-format=absolute", "--git-common-dir"], capture=True)
    ).resolve()


def worktree_root(repo: Path) -> Path:
    return common_git_dir(repo).parent / ".worktrees"


def pr_body_root(repo: Path) -> Path:
    return repo / "docs" / "tmp"


def parse_github_remote(url: str) -> GitHubRepo:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme in {"http", "https", "ssh"} and parsed.hostname:
        path = parsed.path.lstrip("/")
    elif "@" in url and ":" in url:
        path = url.split(":", 1)[1]
    else:
        raise FlowError(f"无法解析 GitHub remote URL: {url}")
    path = path.removesuffix(".git")
    parts = path.split("/")
    if len(parts) != 2 or not all(parts):
        raise FlowError(f"remote URL 必须指向 github.com/owner/repo: {url}")
    return GitHubRepo(parts[0], parts[1])


def github_request(
    method: str,
    github_repo: GitHubRepo,
    path: str,
    *,
    token: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Authorization": f"Bearer {token}",
        "User-Agent": "gitops.py",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    url = f"{github_repo.api_base}{path}"
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request) as response:
            content = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise FlowError(f"GitHub API 失败: {method} {url} -> {exc.code}\n{detail}") from exc
    return json.loads(content) if content else None


def github_token() -> str:
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if not token:
        raise FlowError("需要设置环境变量 GITHUB_TOKEN 或 GH_TOKEN")
    return token


def canonical_github_repo(github_repo: GitHubRepo, token: str) -> GitHubRepo:
    """Follow GitHub repository moves before making a mutating API request."""
    metadata = github_request("GET", github_repo, "", token=token)
    full_name = metadata.get("full_name") if isinstance(metadata, dict) else None
    if not isinstance(full_name, str) or full_name.count("/") != 1:
        raise FlowError("GitHub API 仓库信息缺少有效的 full_name")
    owner, name = full_name.split("/", 1)
    return GitHubRepo(owner, name)


def remote_url(repo: Path) -> str:
    return git(repo, ["remote", "get-url", "origin"], capture=True)


def current_branch(repo: Path) -> str:
    return git(repo, ["branch", "--show-current"], capture=True)


def detect_base_branch(repo: Path) -> str:
    detected = git(
        repo,
        ["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
        capture=True,
        check=False,
    )
    return detected.removeprefix("origin/") if detected.startswith("origin/") else "main"


def branch_exists(repo: Path, branch: str) -> bool:
    return run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=repo, check=False).returncode == 0


def remote_branch_exists(repo: Path, branch: str) -> bool:
    return run(["git", "ls-remote", "--exit-code", "--heads", "origin", branch], cwd=repo, check=False).returncode == 0


def safe_worktree_name(branch: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", branch).strip("-") or "worktree"


def worktree_for_branch(repo: Path, branch: str) -> Path | None:
    output = git(repo, ["worktree", "list", "--porcelain"], capture=True)
    path: Path | None = None
    found_branch: str | None = None
    for line in [*output.splitlines(), ""]:
        if line.startswith("worktree "):
            path = Path(line.removeprefix("worktree ")).resolve()
            found_branch = None
        elif line.startswith("branch "):
            found_branch = line.removeprefix("branch refs/heads/")
        elif not line and path and found_branch == branch:
            return path
    return None


def read_body(path_value: str) -> tuple[Path, str]:
    path = Path(path_value).expanduser().resolve()
    try:
        body = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise FlowError(f"无法读取 PR 描述文件: {path}: {exc}") from exc
    if not body:
        raise FlowError("PR 描述不能为空")
    return path, body


def cmd_status(args: argparse.Namespace) -> None:
    repo = repo_path(args.repo)
    parsed = parse_github_remote(remote_url(repo))
    status = git(repo, ["status", "--short"], capture=True)
    print(f"仓库: {repo}")
    print(f"当前分支: {current_branch(repo) or '(detached)'}")
    print(f"默认基线分支: {detect_base_branch(repo)}")
    print(f"GitHub: https://github.com/{parsed.full_name}")
    print("worktree: clean" if not status else f"worktree: dirty\n{status}")
    print("worktrees:")
    print(git(repo, ["worktree", "list"], capture=True))


def cmd_start(args: argparse.Namespace) -> None:
    repo = repo_path(args.repo)
    branch = args.branch.strip()
    if not branch or branch.startswith("-"):
        raise FlowError("分支名不能为空或以 '-' 开头")
    if branch_exists(repo, branch):
        raise FlowError(f"本地分支已存在: {branch}")
    if remote_branch_exists(repo, branch):
        raise FlowError(f"远程分支已存在: origin/{branch}")
    path = worktree_root(repo) / safe_worktree_name(branch)
    if path.exists():
        raise FlowError(f"worktree 路径已存在: {path}")
    base = detect_base_branch(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "fetch", "origin", base], cwd=repo)
    run(["git", "worktree", "add", "-b", branch, str(path), f"origin/{base}"], cwd=repo)
    print(f"已创建 worktree: {path}")
    print(f"分支: {branch}")
    print(f"基线: origin/{base}")


def push_branch(repo: Path, branch: str) -> None:
    result = run(["git", "push", "--set-upstream", "origin", branch], cwd=repo, capture=True, check=False)
    if result.returncode:
        detail = command_detail(result)
        raise FlowError(f"推送分支失败: origin/{branch}\n{detail}" if detail else f"推送分支失败: origin/{branch}")
    print(f"已推送分支: origin/{branch}")


def cmd_pr(args: argparse.Namespace) -> None:
    repo = repo_path(args.repo)
    token = github_token()
    title = args.title.strip()
    if not title:
        raise FlowError("PR 标题不能为空")
    body_path, body = read_body(args.body_file)
    head = current_branch(repo)
    if not head:
        raise FlowError("无法确定源分支: 当前处于 detached HEAD")
    base = detect_base_branch(repo)
    github_repo = canonical_github_repo(parse_github_remote(remote_url(repo)), token)
    push_branch(repo, head)
    query = urllib.parse.urlencode({"state": "open", "head": f"{github_repo.owner}:{head}", "base": base, "per_page": 100})
    pulls = github_request("GET", github_repo, f"/pulls?{query}", token=token)
    if not isinstance(pulls, list):
        raise FlowError("GitHub API 返回的开放 PR 列表格式无效")
    if len(pulls) > 1:
        raise FlowError(f"找到多个相同 head/base 的开放 PR: {head} -> {base}")
    if pulls:
        pr = pulls[0]
        number = pr.get("number")
        if not isinstance(number, int):
            raise FlowError("开放 PR 缺少有效编号")
        payload: dict[str, Any] = {}
        if str(pr.get("title") or "").strip() != title:
            payload["title"] = title
        if str(pr.get("body") or "").strip() != body:
            payload["body"] = body
        if payload:
            updated = github_request("PATCH", github_repo, f"/pulls/{number}", token=token, payload=payload)
            print(f"已更新开放 PR #{number}: {updated.get('html_url', '(无链接)')}")
        else:
            print(f"开放 PR #{number} 已是最新: {pr.get('html_url', '(无链接)')}")
    else:
        pr = github_request("POST", github_repo, "/pulls", token=token, payload={"head": head, "base": base, "title": title, "body": body})
        if not isinstance(pr, dict) or not isinstance(pr.get("number"), int):
            raise FlowError("GitHub API 创建 PR 的返回格式无效")
        print(f"已创建 PR #{pr['number']}: {pr.get('html_url', '(无链接)')}")
    try:
        body_path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"警告: PR 已提交，但无法删除描述文件: {body_path}: {exc}", file=sys.stderr)
    print(f"源分支: {head}")
    print(f"目标分支: {base}")


def delete_remote_branch(repo: Path, branch: str) -> None:
    result = run(["git", "push", "origin", "--delete", branch], cwd=repo, capture=True, check=False)
    if result.returncode:
        print(f"远程分支删除失败或已不存在: origin/{branch}", file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
    else:
        print(f"已删除远程分支: origin/{branch}")


def remove_worktree(repo: Path, branch: str) -> None:
    path = worktree_for_branch(repo, branch)
    if not path:
        print(f"未找到分支对应 worktree，跳过: {branch}")
        return
    try:
        path.relative_to(worktree_root(repo))
    except ValueError as exc:
        raise FlowError(f"分支对应 worktree 位于受控目录外: {path}") from exc
    result = run(["git", "worktree", "remove", str(path)], cwd=repo, capture=True, check=False)
    if result.returncode:
        detail = command_detail(result)
        raise FlowError(f"无法移除 worktree: {path}\n{detail}")
    print(f"已移除 worktree: {path}")


def delete_local_branch(repo: Path, branch: str) -> None:
    result = run(["git", "branch", "-D", branch], cwd=repo, capture=True, check=False)
    if result.returncode:
        print(f"本地分支删除失败或已不存在: {branch}", file=sys.stderr)
    else:
        print(f"已删除本地分支: {branch}")


def update_base(repo: Path, base: str) -> None:
    if current_branch(repo) != base:
        run(["git", "switch", base], cwd=repo)
    run(["git", "pull", "--ff-only", "origin", base], cwd=repo)
    print(f"已更新本地 {base}: {git(repo, ['log', '--oneline', '-1'], capture=True)}")


def get_pr(repo: Path, number: int, token: str) -> dict[str, Any]:
    result = github_request("GET", parse_github_remote(remote_url(repo)), f"/pulls/{number}", token=token)
    if not isinstance(result, dict):
        raise FlowError("GitHub API 返回的 PR 格式无效")
    return result


def cmd_merge_cleanup(args: argparse.Namespace) -> None:
    repo = repo_path(args.repo)
    token = github_token()
    github_repo = canonical_github_repo(parse_github_remote(remote_url(repo)), token)
    pr = get_pr(repo, args.pr, token)
    branch = pr.get("head", {}).get("ref")
    base = pr.get("base", {}).get("ref")
    if not isinstance(branch, str) or not isinstance(base, str):
        raise FlowError("PR 缺少有效的 head/base 分支")
    if not pr.get("merged"):
        result = github_request("PUT", github_repo, f"/pulls/{args.pr}/merge", token=token, payload={"merge_method": args.method})
        if not result.get("merged"):
            raise FlowError(f"GitHub 未合并 PR #{args.pr}: {result.get('message', '未知原因')}")
        print(f"已使用 {args.method} 合并 PR #{args.pr}: {result.get('sha', '(无 SHA)')}")
    else:
        print(f"PR #{args.pr} 已经合并: {pr.get('merge_commit_sha')}")
    delete_remote_branch(repo, branch)
    remove_worktree(repo, branch)
    delete_local_branch(repo, branch)
    update_base(repo, base)


def cmd_close_cleanup(args: argparse.Namespace) -> None:
    repo = repo_path(args.repo)
    token = github_token()
    github_repo = canonical_github_repo(parse_github_remote(remote_url(repo)), token)
    pr = get_pr(repo, args.pr, token)
    branch = pr.get("head", {}).get("ref")
    base = pr.get("base", {}).get("ref")
    if not isinstance(branch, str) or not isinstance(base, str):
        raise FlowError("PR 缺少有效的 head/base 分支")
    if pr.get("state") != "closed":
        github_request("PATCH", github_repo, f"/pulls/{args.pr}", token=token, payload={"state": "closed"})
        print(f"已关闭未合并 PR #{args.pr}")
    if args.delete_branch:
        delete_remote_branch(repo, branch)
        remove_worktree(repo, branch)
        delete_local_branch(repo, branch)
    update_base(repo, base)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GitHub Git worktree、PR 与清理流程")
    subparsers = parser.add_subparsers(dest="command", required=True)
    status = subparsers.add_parser("status", help="检查仓库、分支、worktree 和 GitHub remote")
    status.add_argument("--repo", required=True)
    status.set_defaults(func=cmd_status)
    start = subparsers.add_parser("start", help="从远程基线创建 worktree 和新分支")
    start.add_argument("--repo", required=True)
    start.add_argument("--branch", required=True)
    start.set_defaults(func=cmd_start)
    pr = subparsers.add_parser("pr", help="推送当前分支并创建或更新开放 PR")
    pr.add_argument("--repo", required=True)
    pr.add_argument("--title", required=True)
    pr.add_argument("--body-file", required=True)
    pr.set_defaults(func=cmd_pr)
    merge = subparsers.add_parser("merge-cleanup", help="合并 PR 并清理分支/worktree")
    merge.add_argument("--repo", required=True)
    merge.add_argument("--pr", required=True, type=int)
    merge.add_argument("--method", choices=("merge", "squash", "rebase"), default="squash")
    merge.set_defaults(func=cmd_merge_cleanup)
    close = subparsers.add_parser("close-cleanup", help="关闭 PR，并可清理分支/worktree")
    close.add_argument("--repo", required=True)
    close.add_argument("--pr", required=True, type=int)
    close.add_argument("--delete-branch", action="store_true")
    close.set_defaults(func=cmd_close_cleanup)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command in {"pr", "merge-cleanup", "close-cleanup"}:
            github_token()
        args.func(args)
    except FlowError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
