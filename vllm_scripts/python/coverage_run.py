#!/usr/bin/env python3
"""Run the serving coverage matrix."""

import os
import subprocess
import sys

from paths import PYTHON_DIR, ROOT


def main():
    for model, variants in [
        ("Qwen3.5-0.8B", (("serial", 1), ("mpi/dense", 2))),
        ("Qwen3.5-4B", (("serial", 1), ("mpi/dense", 2))),
        ("Qwen3.6-35B-A3B", (("serial", 1), ("mpi/moe", 2), ("mpi/moe", 4))),
    ]:
        env = dict(os.environ, USER_VLLM_MAX_NUM_BATCHED_TOKENS="32")
        if model == "Qwen3.6-35B-A3B":
            env["VLLM_TEST_MAX_WAIT"] = "1000"
        for backend, tp in variants:
            command = [sys.executable, str(PYTHON_DIR / "run_vllm_test.py"), "--coverage",
                       "--preset", f"{backend}/{model}_dp1_tp{tp}_eager", *sys.argv[1:]]
            code = subprocess.call(command, cwd=ROOT, env=env)
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
