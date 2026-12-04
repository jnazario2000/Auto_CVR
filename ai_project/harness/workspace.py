"""Workspace manager: writes iteration files & reports, commits to Git,
supports diff/replay across iterations, and pushes to the configured GitHub repository.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from harness.config import GitConfig

PROTECTED_TOP_LEVEL = {".git", "reports"}


@dataclass
class CommitResult:
    iteration: int
    commit_sha: str
    tag: str
    branch: str
    pushed: bool
    push_message: str = ""


class WorkspaceManager:
    """Manages a per-run Git workspace containing generated code and iteration reports."""

    def __init__(
        self,
        repo_dir: Path,
        git_config: GitConfig,
        branch_name: str,
    ) -> None:
        self.repo_dir = repo_dir.resolve()
        self.git_config = git_config
        self.branch_name = branch_name
        self.reports_dir = self.repo_dir / "reports"
        self._initialized = False

    def initialize(self) -> None:
        """Create workspace directory and initialize a Git repo with configured remote."""
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        if not self.git_config.enabled:
            self._initialized = True
            return

        if not (self.repo_dir / ".git").exists():
            self._git(["init", "-b", self.branch_name])
        else:
            # Ensure we are on the target branch
            self._git(["checkout", "-B", self.branch_name])

        self._git(["config", "user.name", self.git_config.author_name])
        self._git(["config", "user.email", self.git_config.author_email])

        # Configure GitHub remote URL cleanly (never embedding tokens in .git/config)
        if self.git_config.remote_url:
            remotes = self._git(["remote"]).stdout.splitlines()
            if "origin" in remotes:
                self._git(["remote", "set-url", "origin", self.git_config.remote_url])
            else:
                self._git(["remote", "add", "origin", self.git_config.remote_url])

        # Ensure workspace .gitignore prevents committing sqlite DBs / pycache
        gitignore = self.repo_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(
                "__pycache__/\n*.py[cod]\n.pytest_cache/\n.coverage\ndata/\n",
                encoding="utf-8",
            )
        self._initialized = True

    def write_files(self, files: dict[str, str], *, clean_existing: bool = True) -> list[str]:
        """Write generated project files safely inside repo_dir."""
        if not self._initialized:
            self.initialize()

        if clean_existing:
            for item in list(self.repo_dir.iterdir()):
                if item.name in PROTECTED_TOP_LEVEL or item.name == ".gitignore":
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()

        written: list[str] = []
        for raw_rel, content in sorted(files.items()):
            rel = Path(raw_rel.replace("\\", "/").lstrip("/"))
            if ".." in rel.parts or not rel.parts:
                raise ValueError(f"Unsafe generated file path rejected: {raw_rel}")
            if rel.parts[0] in PROTECTED_TOP_LEVEL:
                continue  # Never allow generated code to overwrite .git or reports/
            target = (self.repo_dir / rel).resolve()
            if not str(target).startswith(str(self.repo_dir)):
                raise ValueError(f"Path escapes workspace root: {raw_rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            written.append(rel.as_posix())
        return written

    def write_iteration_report(
        self,
        iteration: int,
        report_json: str,
        report_markdown: str,
        graph_json: str | None = None,
    ) -> dict[str, Path]:
        """Persist iteration report artifacts inside repo/reports/ for retrospective auditing."""
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        json_path = self.reports_dir / f"iteration_{iteration:02d}_report.json"
        md_path = self.reports_dir / f"iteration_{iteration:02d}_report.md"
        latest_md = self.reports_dir / "latest_report.md"

        json_path.write_text(report_json, encoding="utf-8")
        md_path.write_text(report_markdown, encoding="utf-8")
        latest_md.write_text(report_markdown, encoding="utf-8")
        paths["json"] = json_path
        paths["markdown"] = md_path

        if graph_json is not None:
            graph_path = self.reports_dir / f"iteration_{iteration:02d}_graph.json"
            graph_path.write_text(graph_json, encoding="utf-8")
            paths["graph"] = graph_path
        return paths

    def commit_iteration(
        self,
        iteration: int,
        summary_line: str,
        *,
        push: bool | None = None,
    ) -> CommitResult:
        """Stage generated files + reports, commit, tag iter-XX, and optionally push to GitHub."""
        tag = f"iter-{iteration:02d}"
        if not self.git_config.enabled:
            return CommitResult(
                iteration=iteration,
                commit_sha="",
                tag=tag,
                branch=self.branch_name,
                pushed=False,
                push_message="git disabled",
            )

        self._git(["add", "-A"])
        commit_msg = f"Iteration {iteration:02d}: {summary_line}"
        self._git(["commit", "--allow-empty", "-m", commit_msg])
        sha = self._git(["rev-parse", "HEAD"]).stdout.strip()
        self._git(["tag", "-f", tag, sha])

        should_push = self.git_config.push_to_remote if push is None else push
        pushed = False
        push_msg = ""
        if should_push and self.git_config.remote_url:
            pushed, push_msg = self._push_to_github()
            if not pushed and self.git_config.require_push:
                raise RuntimeError(
                    f"Failed to push iteration {iteration} to {self.git_config.remote_url}: {push_msg}"
                )
        elif not should_push:
            push_msg = "Local commit only (GitHub upload off)"

        return CommitResult(
            iteration=iteration,
            commit_sha=sha,
            tag=tag,
            branch=self.branch_name,
            pushed=pushed,
            push_message=push_msg,
        )

    def diff_iterations(self, iter_a: int, iter_b: int) -> str:
        """Return unified git diff between two iteration tags."""
        res = self._git(["diff", f"iter-{iter_a:02d}", f"iter-{iter_b:02d}"], check=False)
        return res.stdout

    def list_source_files(self) -> dict[str, str]:
        """Read current generated text files in the workspace (excluding .git and reports/)."""
        files: dict[str, str] = {}
        for path in sorted(self.repo_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.repo_dir)
            if rel.parts[0] in PROTECTED_TOP_LEVEL or rel.name == ".gitignore":
                continue
            if "__pycache__" in rel.parts or path.suffix == ".pyc":
                continue
            try:
                files[rel.as_posix()] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
        return files

    def _push_to_github(self) -> tuple[bool, str]:
        """Push branch and tags to GitHub using a temporary GIT_ASKPASS helper if GITHUB_TOKEN is set."""
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        askpass_path: Path | None = None

        try:
            if token:
                # Write ephemeral askpass script (POSIX shell inside Docker, .cmd on Windows)
                is_windows = os.name == "nt"
                suffix = ".cmd" if is_windows else ".sh"
                fd, tmp_name = tempfile.mkstemp(prefix="git_askpass_", suffix=suffix)
                askpass_path = Path(tmp_name)
                os.close(fd)
                if is_windows:
                    askpass_path.write_text(
                        "@echo off\r\n"
                        "echo %1 | findstr /i \"Username\" >nul && (echo x-access-token) || (echo %GITHUB_TOKEN%)\r\n",
                        encoding="utf-8",
                    )
                else:
                    askpass_path.write_text(
                        "#!/bin/sh\n"
                        "case \"$1\" in\n"
                        "  *Username*) echo \"x-access-token\" ;;\n"
                        "  *) echo \"$GITHUB_TOKEN\" ;;\n"
                        "esac\n",
                        encoding="utf-8",
                    )
                    askpass_path.chmod(stat.S_IRWXU)
                env["GIT_ASKPASS"] = str(askpass_path)

            # Push ONLY the unique per-run branch (avoiding global tag collisions
            # across multiple runs pushed to the same GitHub repository).
            proc = subprocess.run(
                ["git", "push", "-u", "origin", self.branch_name],
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0:
                return True, f"Pushed branch '{self.branch_name}' to {self.git_config.remote_url}"
            msg = (proc.stderr or proc.stdout).strip()
            if not token:
                msg = f"Push skipped/failed (GITHUB_TOKEN not set): {msg}"
            return False, msg
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)
        finally:
            if askpass_path and askpass_path.exists():
                askpass_path.unlink(missing_ok=True)

    def _git(self, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        return proc
