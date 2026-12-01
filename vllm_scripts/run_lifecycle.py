"""Manage serving subprocesses, readiness and run logs."""

import contextlib
import datetime
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from preset_config.base import ROOT
from serving_http import api_json

PYTHON = sys.executable

ERROR_PATTERN = re.compile(
    r"\b(ERROR|CRITICAL|FATAL)\b|Traceback \(most recent call last\)|"
    r"(RuntimeError|AssertionError|ValueError|KeyError|TypeError|ImportError|ModuleNotFoundError):"
    r"|Segmentation fault|Fatal Python error|terminate called after throwing|c10::Error"
    r"|Exception raised from|ServerDisconnectedError|ConnectionRefusedError|Connection reset by peer|Aborted"
)


class ServiceExited(RuntimeError):
    def __init__(self, status, detail):
        self.status = (128 - status if status < 0 else status) or 1
        super().__init__(f"Service exited with status {status}. {detail or ''}")


class RunInterrupted(Exception):
    def __init__(self, signum):
        self.status = 128 + signum


def interrupted(signum, frame):
    raise RunInterrupted(signum)


class Run:
    def __init__(self, root, preset, *, path=None):
        self.root = root
        self.stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", preset).strip("_") or "default"
        if path is None:
            for subdir in ("runs", "failed", "success", "stopped"):
                (root / subdir).mkdir(parents=True, exist_ok=True)
            path = Path(tempfile.mkdtemp(prefix=f"{self.stamp}_{tag}.", dir=root / "runs"))
        self.path = path
        self.children = []

    def start(self, argv, env, log, cwd=ROOT, *, service=False):
        with (self.path / log).open("ab") as out:
            process = subprocess.Popen(argv, env=env, cwd=cwd, stdout=out,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append((process, service))
        return process

    def errors(self):
        files = ("run_vllm_test.log", "vllm_serve_log.txt", "vllm_head_log.txt", "mpi_workers.log")
        paths = [self.path / filename for filename in files]
        pd_root = self.path / "pd"
        if pd_root.is_dir():
            paths.extend(pd_root.rglob("*.log"))
            paths.extend(pd_root.rglob("vllm_*_log*.txt"))
        for path in paths:
            if path.is_file():
                with path.open(errors="replace") as log:
                    for line in log:
                        if ERROR_PATTERN.search(line) and not (
                            "Qwen3VLVideoProcessorInitKwargs" in line and "but not documented." in line
                        ):
                            return f"{path.name}: {line.strip()}"
        return None

    def check_services(self):
        for process, service in self.children:
            if service and process.poll() is not None:
                raise ServiceExited(process.returncode, self.errors())

    def ready(self, env):
        deadline = time.monotonic() + int(env.get("VLLM_TEST_MAX_WAIT") or 300)
        while time.monotonic() < deadline:
            self.check_services()
            try:
                response = api_json(env["USER_VLLM_PORT"], "v1/models", timeout=2)
                if isinstance(response, dict) and any(
                    item.get("id") == env["USER_VLLM_MODEL"] for item in response.get("data", [])
                ):
                    return
            except (OSError, ValueError):
                pass
            if details := self.errors():
                raise RuntimeError(details)
            time.sleep(1)
        raise RuntimeError("Timed out waiting for the configured model on /v1/models")

    def cleanup(self, env, hosts):
        def send_group(process, signum):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)

        def cleanup_af(action, host):
            script = ROOT / "mpi_tools/cleanup_af_run.py"
            args = [env["VLLM_AF_RUN_ID"], action]
            with (self.path / "mpi_cleanup.log").open("ab") as log:
                if host in {"localhost", socket.gethostname()}:
                    return subprocess.call([PYTHON, str(script), *args], stdout=log, stderr=subprocess.STDOUT)
                with script.open("rb") as source:
                    return subprocess.call(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                            host, "python3", "-", *args], stdin=source, stdout=log,
                                           stderr=subprocess.STDOUT, timeout=30)

        rc = 0
        try:
            if env.get("VLLM_AF_RUN_ID"):
                for action in ("TERM", "KILL", "CHECK"):
                    for host in dict.fromkeys([socket.gethostname(), *hosts]):
                        try:
                            code = cleanup_af(action, host)
                        except (OSError, subprocess.TimeoutExpired) as exc:
                            print(f"AFD cleanup on {host}: {exc}", file=sys.stderr)
                            code = 1
                        if action == "CHECK" and code:
                            rc = 1
                    if action == "TERM":
                        time.sleep(5)
        finally:
            for process, _ in self.children:
                send_group(process, signal.SIGTERM)
            deadline = time.monotonic() + 3
            for process, _ in self.children:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=max(0, deadline - time.monotonic()))
            for process, _ in self.children:
                send_group(process, signal.SIGKILL)
                process.wait()
        return rc

    def archive(self, run_code, cleanup_code, mode):
        status = run_code or cleanup_code
        category = "failed" if status else "stopped" if mode == "none" else "success"
        result = {"run_exit_code": run_code, "cleanup_exit_code": cleanup_code, "exit_code": status}
        result_file = self.path / "run_result.json"
        result_file.write_text(json.dumps(result) + "\n")
        try:
            shutil.copytree(self.path, self.root / category / self.path.name, symlinks=True)
        except OSError as exc:
            print(f"Unable to archive run {self.path}: {exc}", file=sys.stderr)
            result.update(exit_code=status or 1, archive_exit_code=1)
            result_file.write_text(json.dumps(result) + "\n")
        return result["exit_code"]
