"""Run dev-kit checks that need a provisioned XCPU environment."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "vllm_scripts"
EAGER = "serial/Qwen3-0.6B_dp1_tp1_eager"


def run_inference(env):
    if model_path := env.get("XCPU_CI_QWEN3_MODEL"):
        model = Path(model_path)
    else:
        cache = Path(env["HF_HUB_CACHE"]) / "models--Qwen--Qwen3-0.6B"
        revision = (cache / "refs/main").read_text().strip()
        model = cache / "snapshots" / revision
    model = model.resolve(strict=True)
    if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise SystemExit(f"Qwen3 configuration or weights are missing from {model}")

    log_dir = SCRIPTS / "logs" / "ci"
    log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen3-", dir=log_dir, delete=False) as tmp:
        subprocess.run(
            [
                sys.executable, "vllm_scripts/python/run_vllm_test.py", "--preset", EAGER,
                "--model", str(model), "--auto-port", "--test-timeout", "180",
                "--set", "USER_VLLM_MAX_MODEL_LEN=2048",
                "--set", "USER_VLLM_MAX_NUM_BATCHED_TOKENS=64",
                "--set", "OMP_NUM_THREADS=8",
                "--serve-arg=--host", "--serve-arg=127.0.0.1",
            ],
            cwd=REPO,
            env=env | {"VLLM_TEST_LOG_DIR": tmp, "VLLM_TEST_MAX_WAIT": "300", "HF_HUB_OFFLINE": "1"},
            check=True,
        )
        test_log, = (Path(tmp) / "runs").glob("*/test.log")
        reply = json.loads(test_log.read_text())
        if not reply["choices"][0]["message"]["content"].strip() or reply["usage"]["completion_tokens"] < 1:
            raise RuntimeError(f"Empty completion in {test_log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("e2e", "mpi", "offline"))
    args = parser.parse_args()
    env = dict(os.environ)
    if args.check == "e2e":
        env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
        run_inference(env)
    elif args.check == "mpi":
        if os.geteuid() == 0:
            env |= {"OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"}
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "test_mpi"
            subprocess.run(["mpicxx", "tests/test_mpi.cpp", "-o", binary], cwd=REPO, env=env, check=True)
            for command in ([sys.executable, "tests/test_mpi4py.py"], [binary]):
                subprocess.run(["mpiexec", "-n", "2", *command], cwd=REPO, env=env, check=True, timeout=60)
    else:
        subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q", "tests/test_reshard_hf_safetensors.py",
                "vllm_scripts/tools/test_convert_deepseek_v41_int8_ue8m0.py",
                "vllm_scripts/tools/test_convert_glm_int8_ue8m0.py",
            ],
            cwd=REPO, env=env, check=True,
        )


if __name__ == "__main__":
    main()
