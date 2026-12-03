#!/usr/bin/env python3
"""Run the six cross-node AFD scenarios in eager or compile mode."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import PYTHON_DIR, ROOT
from preset_config.base import default_host


def matrix(mode):
    qwen35 = f"Qwen3.6-35B-A3B_dp2_tp2_af_ep_{mode}_v7"
    return (
        (2, qwen35),
        (4, f"Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_{mode}_v7"),
        (1, qwen35),
        *((2, f"Qwen3-30B-A3B{precision}_dp1_tp2_af_ep_{mode}_v7")
          for precision in ("", "-FP8", "-MXFP4A16")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("eager", "compile"), default="eager")
    args, extra = parser.parse_known_args()
    env = dict(os.environ)
    env["VLLM_MPI_HOSTFILE"] = str(Path(
        env.get("VLLM_MPI_HOSTFILE") or ROOT / "mpi_tools/afd_tp2_ep2.hostfile"
    ).resolve(strict=True))
    defaults = {
        "USER_VLLM_DATA_PARALLEL_RPC_IP": lambda: default_host(env),
        "UCX_TLS": lambda: "tcp,self",
        "VLLM_MPI_RUN_ARGS": lambda: (
            "--allow-run-as-root --bind-to none --map-by slot --mca osc ucx "
            "--mca osc_ucx_tls any --mca osc_ucx_devices any --mca btl self,tcp"
        ),
        "VLLM_ENGINE_READY_TIMEOUT_S": lambda: "1800",
        "VLLM_TEST_MAX_WAIT": lambda: "2000",
    }
    for name, default in defaults.items():
        env[name] = env.get(name) or default()
    for ranks, preset in matrix(args.mode):
        code = subprocess.call(
            [sys.executable, str(PYTHON_DIR / "run_vllm_test.py"), "--preset", f"mpi/moe/{preset}",
             "--multi-test", "--multi-test-temperature", "0", "--test-timeout", "300", *extra],
            cwd=ROOT, env=env | {"USER_VLLM_EP_SIZE": str(ranks)},
        )
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
