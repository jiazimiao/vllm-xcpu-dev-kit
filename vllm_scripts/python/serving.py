"""vLLM commands and per-rank entry points."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from cli_arguments import serve_options, split_options
from config import load_config
from serving_http import chat_completion
from paths import ROOT
from preset_config.base import default_host

PYTHON = sys.executable
MPI_RANK_ENV = (
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
    ("PMIX_RANK", "PMIX_SIZE"),
    ("PMI_RANK", "PMI_SIZE"),
    ("CRAY_MPICH_RANK", "CRAY_MPICH_SIZE"),
    ("SLURM_PROCID", "SLURM_NPROCS"),
)


def reserve_ports(starts, count, reserved, available):
    for start in starts:
        ports = range(start, start + count)
        if reserved.isdisjoint(ports) and all(map(available, ports)):
            reserved.update(ports)
            return str(start)
    return None


def serve_command(env, role, dp_rank=None):
    cmd = ["vllm", "serve", env["USER_VLLM_MODEL"]]
    if role == "worker":
        cmd.append("--headless")
    cmd.extend([
        "--max-model-len", env["USER_VLLM_MAX_MODEL_LEN"],
        "--max-num-batched-tokens", env["USER_VLLM_MAX_NUM_BATCHED_TOKENS"],
        f'-tp={env["USER_VLLM_TP_SIZE"]}', f'-pp={env["USER_VLLM_PP_SIZE"]}',
        "--distributed-executor-backend", "mp",
    ])
    if role != "worker":
        cmd.extend(["--port", env["USER_VLLM_PORT"]])
    cmd.extend(split_options(env.get("USER_VLLM_EAGER_OR_NOT", "")))
    cmd.extend(serve_options(env))
    cmd.extend(["--data-parallel-size", env["USER_VLLM_DATA_PARALLEL_SIZE"]])
    if role != "mp":
        cmd.extend(["--data-parallel-size-local", "0" if role == "head" else "1"])
        if role == "worker":
            cmd.extend(["--data-parallel-start-rank", str(dp_rank)])
        for flag, name in [
            ("--data-parallel-address", "USER_VLLM_DATA_PARALLEL_ADDRESS"),
            ("--data-parallel-rpc-ip", "USER_VLLM_DATA_PARALLEL_RPC_IP"),
            ("--data-parallel-rpc-port", "USER_VLLM_DATA_PARALLEL_RPC_PORT"),
        ]:
            cmd.extend([flag, env[name]])
    return cmd


def mpi_rank(env):
    for rank_name, size_name in MPI_RANK_ENV:
        if env.get(rank_name) and env.get(size_name):
            return int(env[rank_name]), int(env[size_name])
    raise ValueError("MPI rank and world size are missing")


def topology(env):
    mpc = int(env["USER_VLLM_MPC_SIZE"])
    dp = int(env["USER_VLLM_DATA_PARALLEL_SIZE"])
    if mpc <= 0 or dp <= 0 or mpc != int(env["USER_VLLM_TP_SIZE"]) * int(env["USER_VLLM_PP_SIZE"]):
        raise ValueError("Invalid DP/TP/PP topology")
    return dp * mpc, int(env.get("USER_VLLM_EP_SIZE") or 0), int(env.get("USER_VLLM_ENGRAM_SIZE") or 0)


def role_for_rank(env, rank, size, mpmd):
    attention, expert, engram = topology(env)
    if not mpmd:
        return "A", rank
    if min(expert, engram) < 0 or not (expert or engram):
        raise ValueError("MPMD requires AF-EP and/or Engram ranks")
    if engram and (env.get("VLLM_XCPU_ENABLE_ENGRAM_DISAGG") != "1" or env.get("VLLM_CPU_USE_MPI") != "1"):
        raise ValueError("Engram ranks require VLLM_XCPU_ENABLE_ENGRAM_DISAGG=1 and VLLM_CPU_USE_MPI=1")
    if size != attention + expert + engram or not 0 <= rank < size:
        raise ValueError(f"MPMD world size mismatch: rank={rank}, MPI size={size}, expected A{attention}+F{expert}+E{engram}")
    if rank < attention:
        return "A", rank
    if rank < attention + expert:
        return "F", rank - attention
    return "E", rank - attention - expert


def model_load_args(env, *, engram=False):
    keep = {"--revision", "--trust-remote-code", "--no-trust-remote-code"}
    if not engram:
        keep.add("--all2all-backend")
    options = iter(serve_options(env))
    result = []
    for option in options:
        name, equals, _ = option.partition("=")
        if name in keep:
            result.append(option)
            if not equals and name in {"--revision", "--all2all-backend"}:
                value = next(options, None)
                if value is None:
                    raise ValueError(f"{name} requires a value")
                result.append(value)
    return result


def coord(env, log_dir, rank=None):
    if env.get("VLLM_USE_MPI_COORD") != "1":
        return
    tmp = log_dir / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    name = "server" if rank is None else f"rank_{rank}"
    export = tmp / f"vllm_mpi_env_{name}.json"
    cmd = [PYTHON, str(ROOT / "mpi_tools/mpi_coord_setup.py"), "--port",
           env.get("VLLM_MPI_COORD_PORT") or "15555"]
    if rank is None:
        cmd.extend(["--server", "--expected-ranks",
                    env.get("VLLM_MPI_COORD_EXPECTED_RANKS") or str(topology(env)[0])])
    else:
        cmd.extend(["--client", "--rank", str(rank), "--ip", env["VLLM_LOOPBACK_IP"]])
    with (log_dir / f"coord_{name}.log").open("ab") as out:
        subprocess.run(cmd, env=env | {"VLLM_MPI_ENV_EXPORT_FILE": str(export)},
                       check=True, stdout=out, stderr=subprocess.STDOUT)
    env.update(json.loads(export.read_text()))


def run_logged(cmd, env, path):
    with path.open("ab") as out:
        return subprocess.call(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)


def run_rank(env, log_dir, mpmd):
    rank, size = mpi_rank(env)
    role, role_rank = role_for_rank(env, rank, size, mpmd)
    if mpmd:
        label = {"A": "MPMD", "F": "AFD", "E": "Engram"}[role]
        print(f"{label} placement role={role} host={socket.gethostname()} global_rank={rank} role_rank={role_rank}", flush=True)
    if role != "A":
        module = "vllm_xcpu_plugin.af_ep.moe" if role == "F" else "vllm_xcpu_plugin.engram_disagg.server"
        cmd = [PYTHON, "-m", module, "--model", env["USER_VLLM_MODEL"],
               "--load-format", env.get("USER_VLLM_LOAD_FORMAT") or "auto"]
        cmd.extend(model_load_args(env, engram=role == "E"))
        if role == "F":
            cmd.extend(["--max-num-batched-tokens", env["USER_VLLM_MAX_NUM_BATCHED_TOKENS"]])
            compile_mode = env.get("USER_VLLM_AFD_F_COMPILE") or "0"
            if compile_mode not in {"0", "1"}:
                raise ValueError("USER_VLLM_AFD_F_COMPILE must be 0 or 1")
            if compile_mode == "1":
                cmd.append("--compile")
        else:
            env["OMP_NUM_THREADS"] = env.get("USER_VLLM_ENGRAM_OMP_NUM_THREADS") or "8"
        os.execvpe(cmd[0], cmd, env)

    if env.get("VLLM_USE_MPI_COORD") == "1":
        env["VLLM_LOOPBACK_IP"] = default_host(env)
    coord(env, log_dir, rank)
    mpc = int(env["USER_VLLM_MPC_SIZE"])
    dp_rank, mpc_rank = divmod(rank, mpc)
    local_rank = rank % int(env["USER_VLLM_MP_RPC_WORKER_PER_NODE"])
    env["VLLM_MP_RPC_READY_BASE_PORT"] = str(int(env.get("VLLM_MP_RPC_READY_PORT_BASE") or 28888) + dp_rank * mpc)
    cmd = [PYTHON, "-m", "vllm.v1.executor.run_mp_rpc_worker",
           "--rank", str(mpc_rank), "--local-rank", str(local_rank), "--executor-ip", env["ExecutorIP"]]
    with (log_dir / f"vllm_worker_log_rank{rank}.txt").open("ab") as log:
        worker = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if mpc_rank:
        return worker.wait()
    server = None
    try:
        try:
            return worker.wait(timeout=10) or 1
        except subprocess.TimeoutExpired:
            pass
        with (log_dir / f"vllm_serve_log_dp_rank{dp_rank}.txt").open("ab") as log:
            server = subprocess.Popen(serve_command(env, "worker", dp_rank),
                                      env=env | {"VLLM_USE_MP_RPC_WORKERS": "1"},
                                      stdout=log, stderr=subprocess.STDOUT)
        while worker.poll() is None and server.poll() is None:
            time.sleep(0.25)
        return (server.returncode if server.returncode is not None else worker.returncode) or 0
    finally:
        for process in (server, worker):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["mp", "head", "rank", "mpmd", "af-moe", "request"])
    parser.add_argument("-e", "--preset")
    parser.add_argument("--config")
    args = parser.parse_args()
    env = load_config(args.preset, args.config, cwd=ROOT, resolve_aoti=args.role != "request")
    if args.role == "request":
        chat_completion(env)
        return 0
    if args.role == "af-moe":
        cmd = [PYTHON, "-m", "vllm_xcpu_plugin.af_ep.moe", "--model", env["USER_VLLM_MODEL"],
               "--max-num-batched-tokens", env["USER_VLLM_MAX_NUM_BATCHED_TOKENS"],
               "--load-format", env.get("USER_VLLM_LOAD_FORMAT") or "auto", *model_load_args(env)]
        os.execvpe(PYTHON, cmd, env)
    env["VLLM_LOGGING_LEVEL"] = env["USER_VLLM_LOGGING_LEVEL"]
    log_dir = Path(env.get("VLLM_RUN_LOG_DIR") or ROOT / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.role in {"rank", "mpmd"}:
        return run_rank(env, log_dir, args.role == "mpmd")
    if args.role == "head":
        coord(env, log_dir)
    filename = "vllm_head_log.txt" if args.role == "head" else "vllm_serve_log.txt"
    return run_logged(serve_command(env, args.role), env, log_dir / filename)


if __name__ == "__main__":
    try:
        status = main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        status = 1
    raise SystemExit(128 - status if status < 0 else status)
