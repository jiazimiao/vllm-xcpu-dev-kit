#!/usr/bin/env python3
"""Start vLLM and run a test or benchmark."""

import argparse
import json
import math
import os
import re
import shlex
import signal
import socket
import sys
import time
import uuid
from pathlib import Path

from cli_arguments import serve_options, set_serve_options
from config import load_config, preset_name
from paths import PYTHON_DIR, ROOT
from pd import plan_pd, transfer_occurred
from preset_config import NAMED_PRESETS
from run_lifecycle import Run, RunInterrupted, ServiceExited, interrupted
from serving_http import api_json
from serving_tests import run_test
from serving import PYTHON, reserve_ports, serve_command, topology

TEST_MODES = {
    "no-test": "none",
    "multi-test": "multi",
    "suite-test": "suite",
    "multimodal-test": "multimodal",
    "sleep-test": "sleep",
    "sparse-indexer-accuracy-test": "sparse",
    "long-context-4k-test": "4k",
    "long-context-multi-test": "multi_length",
    "bench": "bench",
    "spec-decode": "spec_decode",
    "speed-bench": "speed_bench",
    "multi-turn-bench": "multi_turn_bench",
    "coverage": "coverage",
}

PORTS = {
    "api": ("USER_VLLM_PORT", 14800),
    "dp_rpc": ("USER_VLLM_DATA_PARALLEL_RPC_PORT", 13345),
    "mpi_coord": ("VLLM_MPI_COORD_PORT", 15555),
    "mp_rpc_ready": ("VLLM_MP_RPC_READY_PORT_BASE", 28888),
}


def setup_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-e", "--preset")
    parser.add_argument("--list-presets", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--port", type=int)
    for dimension in ("dp", "tp", "pp"):
        parser.add_argument(f"--{dimension}", type=int, metavar="SIZE")
    parser.add_argument("--serve-arg", action="append", default=[], metavar="ARG",
                        help="Append one vLLM argument. Use --serve-arg=--flag for flags.")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pd", "--disagg-prefill", action="store_true")
    parser.add_argument("--launcher", choices=("auto", "mp", "mpi"),
                        default=os.environ.get("RUN_VLLM_TEST_LAUNCHER") or "auto")
    parser.add_argument("--auto-port", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--test-timeout", type=int,
                        default=os.environ.get("RUN_VLLM_TEST_TIMEOUT") or None)
    parser.add_argument("--multi-test-max-tokens", type=int, default=16)
    parser.add_argument("--multi-test-temperature", type=float, default=0.7)
    for flag, mode in TEST_MODES.items():
        parser.add_argument(f"--{flag}", dest="mode", action="store_const", const=mode)
    parser.set_defaults(mode="test")
    return parser


def launcher_mode(requested, env):
    if requested != "auto":
        return requested
    mpi = (env.get("VLLM_CPU_USE_MPI") == "1" or env.get("VLLM_USE_MPI_COORD") == "1"
           or env.get("USER_VLLM_MP_RPC_WORKER_PER_NODE"))
    return "mpi" if mpi else "mp"


def launch_parameters(env, requested):
    launcher = launcher_mode(requested, env)
    roles = topology(env)
    size = int(env.get("USER_VLLM_MPI_SIZE") or sum(roles)) if launcher == "mpi" else 0
    return launcher, roles, size


def port_free(port):
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def assign_ports(env, mpi_size, auto, *, coverage_workload=False):
    counts = {"api": 1}
    if mpi_size or coverage_workload:
        counts["dp_rpc"] = 1
    if mpi_size:
        counts["mp_rpc_ready"] = mpi_size + 4
        if env.get("VLLM_USE_MPI_COORD") == "1":
            counts["mpi_coord"] = 1
    taken = set()
    for name, (key, default) in PORTS.items():
        if name not in counts:
            continue
        count = counts[name]
        requested = int(env.get(key) or default)
        stop = 65537 - count
        if not auto:
            stop = min(stop, requested + 1)
        assigned = reserve_ports(range(requested, stop), count, taken, port_free) if requested > 0 else None
        if assigned is None:
            raise ValueError(f"{key}={requested} unavailable (use --auto-port to select a free port)")
        env[key] = assigned


def mpi_options(env):
    overrides = env.get("VLLM_MPI_RUN_ARGS")
    args = shlex.split(overrides) if overrides else ["--bind-to", "none", "--map-by", "slot"]
    hosts = []
    if env.get("VLLM_MPI_HOSTFILE"):
        hostfile = Path(env["VLLM_MPI_HOSTFILE"]).resolve(strict=True)
        for line in hostfile.read_text().splitlines():
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            host = parts[0]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host):
                raise ValueError(f"Invalid MPI host: {host}")
            if host not in hosts:
                hosts.append(host)
        if not hosts:
            raise ValueError(f"Empty MPI hostfile: {hostfile}")
        args.extend(["--hostfile", str(hostfile)])
    prefixes = ("VLLM_", "USER_VLLM_", "RUN_VLLM_", "TORCH_", "TORCHINDUCTOR_", "OMP_", "MKL_",
                "OPENBLAS_", "HF_", "MODELSCOPE_", "QWEN3_", "AFD_", "UCX_", "AOTI_", "KMP_", "MOONCAKE_")
    inherit = {"PATH", "VIRTUAL_ENV", "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "ExecutorIP", "PD_MODE", "PYTHONHASHSEED"}
    for name in sorted(env):
        if name in inherit or name.startswith(prefixes):
            args.extend(["-x", name])
    return args, hosts


def commands(env, launcher, roles, size, cwd=ROOT):
    if launcher == "mp":
        return [serve_command(env, "mp")], []
    _, expert, engram = roles
    rank_role = "mpmd" if expert or engram else "rank"
    worker = [PYTHON, str(PYTHON_DIR / "serving.py"), rank_role]
    template = env.get("VLLM_MPI_WORKER_TEMPLATE")
    if template and Path(template).name not in {
        "serve_afd_mp_rpc_all_mpi_template.sh", "serve_engram_mp_rpc_all_mpi_template.sh",
        "serve_mp_rpc_all_mpi_template.sh", "serve_mpmd_mp_rpc_all_mpi_template.sh",
    }:
        if Path(template).suffix != ".py":
            raise ValueError("VLLM_MPI_WORKER_TEMPLATE must identify a Python entry point")
        worker = [PYTHON, str(Path(template).resolve())]
    args, hosts = mpi_options(env)
    return [
        [PYTHON, str(PYTHON_DIR / "serving.py"), "head"],
        ["mpirun", *args, "--wdir", str(cwd), "-np", str(size), *worker],
    ], hosts


def auto_modelscope(env):
    if env.get("VLLM_USE_MODELSCOPE", "").lower() != "auto":
        return
    model = env["USER_VLLM_MODEL"]
    env["VLLM_USE_MODELSCOPE"] = "False"
    local_path = Path(model)
    if local_path.is_dir() or (ROOT / local_path).is_dir():
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model, local_files_only=True)
        return
    except Exception:
        pass
    try:
        from modelscope import snapshot_download

        snapshot_download(model_id=model, local_files_only=True)
        env["VLLM_USE_MODELSCOPE"] = "True"
    except Exception:
        pass


def main(argv=None):
    parser = setup_parser()
    args = parser.parse_args(argv)
    if args.list_presets:
        print("\n".join(NAMED_PRESETS))
        return 0
    if args.launcher not in ("auto", "mp", "mpi"):
        parser.error("invalid launcher")
    if (args.test_timeout is not None and args.test_timeout < 1
            or args.multi_test_max_tokens < 1 or not math.isfinite(args.multi_test_temperature)
            or args.multi_test_temperature < 0):
        parser.error("invalid timeout, max tokens, or temperature")
    if args.profile and args.mode not in {"test", "multi", "suite", "multimodal", "sparse", "4k", "multi_length"}:
        parser.error("--profile requires a supported test mode")

    if args.mode == "sparse" and not (ROOT / "serve_test/test_sparse_indexer_accuracy.py").is_file():
        parser.error("--sparse-indexer-accuracy-test requires serve_test/test_sparse_indexer_accuracy.py")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    cli_settings = {
        "USER_VLLM_MODEL": args.model,
        "USER_VLLM_PORT": args.port,
        "USER_VLLM_DATA_PARALLEL_SIZE": args.dp,
        "USER_VLLM_TP_SIZE": args.tp,
        "USER_VLLM_PP_SIZE": args.pp,
    }
    if any(count is not None and count < 1 for count in (args.dp, args.tp, args.pp)):
        parser.error("DP, TP and PP must be positive")
    settings = [*args.set, *(f"{name}={value}" for name, value in cli_settings.items()
                            if value is not None)]

    def configuration(preset, cwd):
        env = load_config(preset, args.config, settings, cwd=cwd, resolve_aoti=not args.dry_run)
        if args.serve_arg:
            set_serve_options(env, [*serve_options(env), *args.serve_arg])
        return env

    try:
        env = configuration(args.preset, ROOT)
        launcher, roles, mpi_size = launch_parameters(env, args.launcher)
        tag = preset_name(args.preset) if args.preset else "default"

        def make_role_commands(role_env, requested):
            return commands(role_env, *launch_parameters(role_env, requested))

        def model_env(preset, directory):
            role_env = configuration(preset or args.preset, directory)
            if env.get("VLLM_AF_RUN_ID"):
                role_env["VLLM_AF_RUN_ID"] = env["VLLM_AF_RUN_ID"]
            return role_env

        if args.dry_run:
            if launcher == "mpi":
                env["VLLM_SCRIPTS_CONFIG_RESOLVED"] = "1"
            argv_list, hosts = commands(env, launcher, roles, mpi_size)
            pd_plan = None
            if args.pd:
                pd_plan = plan_pd(
                    env, args.launcher, ROOT / "logs/pd", make_role_commands=make_role_commands,
                    model_env=model_env, port_free=port_free, dry_run=True,
                ).describe()
            print(json.dumps({
                "preset": tag, "model": env["USER_VLLM_MODEL"], "launcher": launcher,
                "pd": args.pd, "parallelism": {key: int(env[name]) for key, name in (
                    ("dp", "USER_VLLM_DATA_PARALLEL_SIZE"), ("tp", "USER_VLLM_TP_SIZE"), ("pp", "USER_VLLM_PP_SIZE")
                )},
                "ranks": dict(zip(("attention", "expert", "engram"), roles)),
                "ports": {name: int(env.get(key) or default) for name, (key, default) in PORTS.items()},
                "hosts": hosts, "commands": argv_list, "pd_plan": pd_plan,
            }, indent=2, ensure_ascii=False))
            return 0
        auto_modelscope(env)
        root = Path(env.get("VLLM_TEST_LOG_DIR") or ROOT / "logs").resolve()
        run = Run(root, tag)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"Run logs: {run.path}", flush=True)
    env.update(VLLM_RUN_LOG_DIR=str(run.path), VLLM_SCRIPTS_CONFIG_RESOLVED="1",
               VLLM_LOGGING_LEVEL=env["USER_VLLM_LOGGING_LEVEL"])
    coverage_workload = args.mode == "coverage" and bool(env.get("RUN_VLLM_COVERAGE_WORKLOAD"))
    if args.mode == "coverage":
        env["TORCH_XCPU_DUMP_SHAPES"] = "1"
        env["TORCH_XCPU_DUMP_SHAPES_OUTPUT_DIR"] = (
            env.get("TORCH_XCPU_DUMP_SHAPES_OUTPUT_DIR") or f"./dump_shape/{Path(tag).name}"
        )
    if "--language-model-only" in serve_options(env) and env.get("VLLM_XCPU_DISABLE_TORCHVISION", "").lower() in {"1", "true", "yes", "on"}:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "python_patches"), env.get("PYTHONPATH")]))
    hosts = []
    status = 0
    handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        auto_port = args.auto_port or env.get("RUN_VLLM_TEST_AUTO_PORT", "").lower() in {"1", "true", "yes", "on"}
        if args.pd:
            pd_root = run.path / "pd"
            if roles[1] or roles[2] or env.get("USER_VLLM_PD_PREFILL_PRESET") or env.get("USER_VLLM_PD_DECODE_PRESET"):
                env["VLLM_AF_RUN_ID"] = f"pd_{run.stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            plan = plan_pd(
                env, args.launcher, pd_root, make_role_commands=make_role_commands,
                model_env=model_env, port_free=port_free,
            )
            for replica in plan.replicas:
                auto_modelscope(replica.env)
                directory = pd_root / replica.name
                (directory / "logs").mkdir(parents=True)
                for index, command in enumerate(replica.commands):
                    log = "launch.log" if index == 0 else "logs/mpi_workers.log"
                    run.start(command, replica.env, f"pd/{replica.name}/{log}", service=True)
                if topology(replica.env)[1:] != (0, 0):
                    hosts.extend(replica.hosts)
                run.ready(replica.env)
            router_dir = pd_root / "router"
            router_dir.mkdir()
            run.start(plan.router_command, env, "pd/router/router.log", router_dir, service=True)
            env["USER_VLLM_PORT"] = str(plan.router_port)
            env.pop("RUN_VLLM_EFFECTIVE_PORT", None)
            if args.mode == "multi":
                env["VLLM_PD_MULTI_INCLUDE_LONG"] = "1"
        else:
            assign_ports(env, mpi_size, auto_port, coverage_workload=coverage_workload)
            if coverage_workload and not mpi_size:
                set_serve_options(env, [
                    *serve_options(env), "--data-parallel-rpc-port",
                    str(env["USER_VLLM_DATA_PARALLEL_RPC_PORT"]),
                ])
            if mpi_size and (roles[1] or roles[2]):
                role = "afd" if roles[1] else "engram"
                env["VLLM_AF_RUN_ID"] = f"{role}_{run.stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            elif mpi_size and coverage_workload:
                env["VLLM_AF_RUN_ID"] = f"coverage_{run.stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            argv_list, hosts = commands(env, launcher, roles, mpi_size)
            for index, command in enumerate(argv_list):
                log = ("vllm_serve_log.txt" if launcher == "mp" else
                       "run_vllm_test.log" if index == 0 else "mpi_workers.log")
                run.start(command, env, log, service=True)
        run.ready(env)
        print(f"Service ready on port {env['USER_VLLM_PORT']}", flush=True)
        if args.mode == "none":
            while True:
                run.check_services()
                time.sleep(1)
        if args.profile:
            api_json(env["USER_VLLM_PORT"], "start_profile", b"")
        try:
            status = run_test(
                run, env, args.mode, timeout=args.test_timeout, max_tokens=args.multi_test_max_tokens,
                temperature=args.multi_test_temperature, watch_logs=args.pd,
            )
            if not status and args.pd and not transfer_occurred(pd_root):
                raise RuntimeError(f"No Mooncake KV transfer found in {pd_root}")
        finally:
            if args.profile:
                api_json(env["USER_VLLM_PORT"], "stop_profile", b"")
    except RunInterrupted as exc:
        status = exc.status
    except ServiceExited as exc:
        print(exc, file=sys.stderr)
        status = exc.status
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        status = 1
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            cleanup_code = run.cleanup(env, hosts)
            status = run.archive(status, cleanup_code, args.mode)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
