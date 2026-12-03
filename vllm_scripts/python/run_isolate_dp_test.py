#!/usr/bin/env python3
"""Run an API head and isolated data-parallel engines on SSH hosts."""

import argparse
import contextlib
import datetime
import ipaddress
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from config import load_config, preset_name
from paths import ROOT
from run_lifecycle import Run, RunInterrupted, interrupted
from serving_tests import run_test
from serving import serve_command


def first_ip(text):
    for candidate in text.split():
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if not address.is_loopback and not address.is_link_local and not candidate.startswith("172.17."):
            return candidate
    raise ValueError("No usable IP address found for isolate DP")


def engine_command(env, role, rank=None):
    command = serve_command(env, role, rank)
    command[3:3] = ["--api-server-count", "1" if role == "head" else "0"]
    return command


def stop_group(pid):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGTERM)


def remote_role(args, env):
    if args.role == "stop":
        if args.pid_file and args.pid_file.is_file():
            stop_group(int(args.pid_file.read_text()))
        return 0
    if any(value is None for value in (args.dp_rank, args.api_ip, args.dp0_ip, args.log_file, args.pid_file)):
        raise ValueError("dp-engine requires --dp-rank, --api-ip, --dp0-ip, --log-file, and --pid-file")
    env.update(USER_VLLM_DATA_PARALLEL_ADDRESS=args.dp0_ip, USER_VLLM_DATA_PARALLEL_RPC_IP=args.api_ip)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("ab") as log:
        worker = subprocess.Popen(engine_command(env, "worker", args.dp_rank), env=env, cwd=ROOT,
                                  start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
    try:
        args.pid_file.write_text(f"{worker.pid}\n")
        return worker.wait()
    finally:
        if worker.poll() is None:
            stop_group(worker.pid)
        args.pid_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-e", "--preset")
    parser.add_argument("--config")
    parser.add_argument("--dp-hosts", default=os.environ.get("ISOLATE_DP_DP_HOSTS", "wzk-vllm-xcpu-03-c8,wzk-vllm-xcpu-03-c7"))
    parser.add_argument("--dp-ips", default=os.environ.get("ISOLATE_DP_DP_IPS", ""))
    parser.add_argument("--api-ip", default=os.environ.get("ISOLATE_DP_API_IP"))
    parser.add_argument("--remote-dir", type=Path, default=Path(os.environ.get("ISOLATE_DP_REMOTE_DIR", ROOT)))
    parser.add_argument("--remote-venv-bin", type=Path, default=os.environ.get("ISOLATE_DP_REMOTE_VENV_BIN"))
    parser.add_argument("--ssh-opts", default=os.environ.get("ISOLATE_DP_SSH_OPTS"))
    parser.add_argument("--no-test", dest="mode", action="store_const", const="none")
    parser.add_argument("--multi-test", dest="mode", action="store_const", const="multi")
    parser.set_defaults(mode="test")
    parser.add_argument("--multi-test-max-tokens", type=int, default=16)
    parser.add_argument("--keep-running", action="store_true")
    parser.add_argument("--run-id", default=os.environ.get("ISOLATE_DP_RUN_ID") or datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--role", choices=["main", "dp-engine", "stop"], default="main")
    parser.add_argument("--dp-rank", type=int)
    parser.add_argument("--dp0-ip")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--pid-file", type=Path)
    args = parser.parse_args()
    if args.role == "stop":
        return remote_role(args, {})
    env = load_config(args.preset, args.config, cwd=ROOT)
    if (env["USER_VLLM_TP_SIZE"], env["USER_VLLM_PP_SIZE"]) != ("1", "1"):
        raise ValueError("Isolate DP requires TP=1 and PP=1")
    if args.multi_test_max_tokens < 1:
        parser.error("--multi-test-max-tokens must be positive")
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env["PATH"]])
    env["VLLM_LOGGING_LEVEL"] = env["USER_VLLM_LOGGING_LEVEL"]
    if args.role == "dp-engine":
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupted)
        return remote_role(args, env)

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id) or args.run_id in {".", ".."}:
        parser.error("Invalid run ID")
    hosts = args.dp_hosts.replace(",", " ").split()
    if len(hosts) != int(env["USER_VLLM_DATA_PARALLEL_SIZE"]):
        parser.error("DP host count must equal USER_VLLM_DATA_PARALLEL_SIZE")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-@_:]*", host) for host in hosts):
        parser.error("Invalid SSH host")
    ssh_options = (
        shlex.split(args.ssh_opts) if args.ssh_opts is not None
        else ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    )
    ssh = ["ssh", *ssh_options]
    ips = args.dp_ips.replace(",", " ").split()
    if not ips:
        ips = [first_ip(subprocess.check_output([*ssh, host, "hostname -I"], text=True)) for host in hosts]
    if len(ips) != len(hosts):
        parser.error("DP IP count must equal DP host count")
    addr = args.api_ip or first_ip(subprocess.check_output(["hostname", "-I"], text=True))
    env.update(USER_VLLM_DATA_PARALLEL_ADDRESS=ips[0], USER_VLLM_DATA_PARALLEL_RPC_IP=addr,
               VLLM_SCRIPTS_CONFIG_RESOLVED="1")

    root = ROOT / "logs/isolate_dp" / args.run_id
    pids = root / "pids"
    pids.mkdir(parents=True)
    run = Run(root.parent, args.run_id, path=root)
    remote_python = (args.remote_venv_bin or args.remote_dir.parent / ".venv/bin") / "python3"
    launcher_path = Path(__file__).resolve().relative_to(ROOT)
    remote = [str(remote_python), str(args.remote_dir / launcher_path)]
    started = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        local = run.start(engine_command(env, "head"), env, "api_server.log", service=True)
        (pids / "api_server.pid").write_text(f"{local.pid}\n")
        time.sleep(2)
        for rank, host in enumerate(hosts):
            label = f"dp_rank{rank}_{host}"
            pid = pids / f"{label}.pid"
            cmd = [*remote, "--role", "dp-engine", "--dp-rank", str(rank), "--api-ip", addr,
                   "--dp0-ip", ips[0], "--log-file", str(root / f"{label}.log"), "--pid-file", str(pid)]
            if args.preset:
                preset = preset_name(args.preset)
                selected = Path(args.preset)
                if selected.suffix == ".py":
                    preset = str(selected if selected.is_absolute() else args.remote_dir / selected)
                cmd.extend(["--preset", preset])
            if args.config:
                path = Path(args.config)
                cmd.extend(["--config", str(path if path.is_absolute() else args.remote_dir / path)])
            # OpenSSH passes a command string to the remote shell.
            remote_command = "cd " + shlex.quote(str(args.remote_dir)) + " && " + shlex.join(cmd)
            started.append((host, pid))
            run.start([*ssh, host, remote_command], env, f"ssh_{label}.log", service=True)
        run.ready(env)
        print(f"Service ready on port {env['USER_VLLM_PORT']}. Logs at {root}", flush=True)
        code = 0
        if args.mode != "none":
            code = run_test(run, env, args.mode, max_tokens=args.multi_test_max_tokens)
        if not code and args.keep_running:
            while True:
                run.check_services()
                time.sleep(1)
        return code
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        for host, pid in started:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run([*ssh, host, shlex.join([*remote, "--role", "stop", "--pid-file", str(pid)])],
                               timeout=15, capture_output=True)
        run.cleanup(env, [])


if __name__ == "__main__":
    try:
        status = main()
    except RunInterrupted as exc:
        status = exc.status
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        status = 1
    raise SystemExit(128 - status if status < 0 else status)
