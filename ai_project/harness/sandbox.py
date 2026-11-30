"""Isolated Docker sandbox runner for executing generated code and verification tools.

Uses `docker create` + in-memory tar `docker cp` + `docker start -a` + artifact
extraction + `docker rm -f`. This guarantees complete filesystem isolation and
zero host/container path-translation issues when running inside Docker Compose
(Docker-out-of-Docker via /var/run/docker.sock).
"""

from __future__ import annotations

import io
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from harness.config import SandboxConfig

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "reports",
    ".venv",
    "venv",
}

SANDBOX_UID = 1000
SANDBOX_GID = 1000


@dataclass
class SandboxResult:
    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_sec: float
    artifacts: dict[str, bytes] = field(default_factory=dict)


def _build_tar_bytes(
    workspace_dir: Path,
    extra_files: dict[str, bytes] | None = None,
) -> bytes:
    """Create a tar archive owned by sandboxuser (1000:1000) containing workspace + injected files."""
    buf = io.BytesIO()
    seen_dirs: set[str] = set()

    def _ensure_parent_dirs(tf: tarfile.TarFile, rel_posix: str) -> None:
        parts = rel_posix.split("/")[:-1]
        acc = ""
        for part in parts:
            acc = f"{acc}/{part}" if acc else part
            if acc not in seen_dirs:
                seen_dirs.add(acc)
                dinfo = tarfile.TarInfo(name=acc)
                dinfo.type = tarfile.DIRTYPE
                dinfo.mode = 0o755
                dinfo.uid = SANDBOX_UID
                dinfo.gid = SANDBOX_GID
                tf.addfile(dinfo)

    added_paths: set[str] = set()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        # 1. Inject authoritative extra files first (e.g. benchmark tests) so generated code cannot overwrite them
        for rel_path, content in (extra_files or {}).items():
            clean = rel_path.lstrip("/")
            _ensure_parent_dirs(tf, clean)
            info = tarfile.TarInfo(name=clean)
            info.size = len(content)
            info.mode = 0o644
            info.uid = SANDBOX_UID
            info.gid = SANDBOX_GID
            tf.addfile(info, io.BytesIO(content))
            added_paths.add(clean)

        # 2. Add generated workspace files
        if workspace_dir.exists():
            for path in sorted(workspace_dir.rglob("*")):
                if any(part in EXCLUDED_DIRS for part in path.relative_to(workspace_dir).parts):
                    continue
                if not path.is_file():
                    continue
                rel = path.relative_to(workspace_dir).as_posix()
                if rel in added_paths:
                    continue
                _ensure_parent_dirs(tf, rel)
                data = path.read_bytes()
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mode = 0o644
                info.uid = SANDBOX_UID
                info.gid = SANDBOX_GID
                tf.addfile(info, io.BytesIO(data))
                added_paths.add(rel)

    return buf.getvalue()


def _extract_single_file_from_docker_cp(container_id: str, container_path: str) -> bytes | None:
    """Copy a single file from a stopped container using `docker cp <id>:<path> -`."""
    proc = subprocess.run(
        ["docker", "cp", f"{container_id}:{container_path}", "-"],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:*") as tf:
            for member in tf.getmembers():
                if member.isfile():
                    extracted = tf.extractfile(member)
                    return extracted.read() if extracted else None
    except tarfile.TarError:
        return None
    return None


class DockerSandbox:
    """Runs commands against generated projects inside hardened ephemeral Docker containers."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config

    def check_available(self) -> tuple[bool, str]:
        """Verify Docker daemon is reachable and the sandbox image exists."""
        try:
            info = subprocess.run(
                ["docker", "image", "inspect", self.config.image],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if info.returncode == 0:
                return True, f"Sandbox image '{self.config.image}' is ready."
            return False, (info.stderr or info.stdout).strip()
        except FileNotFoundError:
            return False, "Docker CLI is not installed or not in PATH."
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    def run(
        self,
        workspace_dir: Path,
        command: list[str],
        *,
        extra_files: dict[str, bytes] | None = None,
        collect_artifacts: list[str] | None = None,
        timeout_sec: int | None = None,
        env: dict[str, str] | None = None,
    ) -> SandboxResult:
        """Execute a command inside a fresh, resource-limited Docker container."""
        effective_timeout = timeout_sec or self.config.timeout_sec
        container_name = f"ai-sandbox-{uuid.uuid4().hex[:12]}"

        create_cmd = [
            "docker",
            "create",
            "--name",
            container_name,
            "--workdir",
            self.config.workdir,
            "--memory",
            self.config.memory_limit,
            "--memory-swap",
            self.config.memory_limit,
            "--cpus",
            str(self.config.cpu_limit),
            "--pids-limit",
            str(self.config.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--tmpfs",
            f"/tmp:rw,size={self.config.tmpfs_size}",
        ]
        if self.config.network_disabled:
            create_cmd.extend(["--network", "none"])
        for k, v in (env or {}).items():
            create_cmd.extend(["-e", f"{k}={v}"])
        create_cmd.append(self.config.image)
        create_cmd.extend(command)

        t0 = time.monotonic()
        container_id = ""
        try:
            created = subprocess.run(
                create_cmd,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if created.returncode != 0:
                return SandboxResult(
                    command=command,
                    exit_code=created.returncode or 1,
                    stdout=created.stdout,
                    stderr=f"[sandbox create error] {created.stderr}",
                    timed_out=False,
                    duration_sec=round(time.monotonic() - t0, 4),
                )
            container_id = created.stdout.strip()

            # Copy workspace + injected tests into container:/app via tar stream
            tar_payload = _build_tar_bytes(workspace_dir, extra_files=extra_files)
            cp_proc = subprocess.run(
                ["docker", "cp", "-", f"{container_id}:{self.config.workdir}"],
                input=tar_payload,
                capture_output=True,
                timeout=60,
                check=False,
            )
            if cp_proc.returncode != 0:
                return SandboxResult(
                    command=command,
                    exit_code=cp_proc.returncode or 1,
                    stdout="",
                    stderr=f"[sandbox cp error] {cp_proc.stderr.decode('utf-8', errors='replace')}",
                    timed_out=False,
                    duration_sec=round(time.monotonic() - t0, 4),
                )

            # Start container and stream stdout/stderr with hard timeout
            timed_out = False
            try:
                run_proc = subprocess.run(
                    ["docker", "start", "-a", container_id],
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                exit_code = run_proc.returncode
                stdout = run_proc.stdout
                stderr = run_proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                subprocess.run(
                    ["docker", "kill", container_id],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                exit_code = 124
                stdout = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                stderr = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                stderr += f"\n[sandbox] Command timed out after {effective_timeout}s."

            # Extract requested verification artifacts from container before deletion
            artifacts: dict[str, bytes] = {}
            for art_path in collect_artifacts or []:
                blob = _extract_single_file_from_docker_cp(container_id, art_path)
                if blob is not None:
                    artifacts[art_path] = blob

            return SandboxResult(
                command=command,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                duration_sec=round(time.monotonic() - t0, 4),
                artifacts=artifacts,
            )
        finally:
            if container_id:
                subprocess.run(
                    ["docker", "rm", "-f", container_id],
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
