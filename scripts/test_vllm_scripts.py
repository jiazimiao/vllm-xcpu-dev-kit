"""Run the vLLM scripts regression tests and launcher smoke tests."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VLLM_SCRIPTS = REPO / "vllm_scripts"
sys.path.insert(0, str(VLLM_SCRIPTS / "python"))

from config import load_config


def main():
    subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-rs",
            *sorted((REPO / "tests").glob("test_afd_*.py")),
            "tests/test_release_scripts.py",
            "tests/test_reshard_hf_safetensors.py",
            "vllm_scripts/tools/test_convert_deepseek_v41_int8_ue8m0.py",
            "vllm_scripts/tools/test_convert_glm_int8_ue8m0.py",
            "tools/vllm_triton_kernel_analyzer/tests",
            "vllm_scripts/tools/test_eval_qda_kl_vllm.py",
            "vllm_scripts/serve_test/test_long_context_accuracy_scoring.py",
            "vllm_scripts/serve_test/test_multimodal_client.py",
        ],
        cwd=REPO,
        check=True,
    )

    for encoding in sorted((REPO / "models/deepseek-ai").glob("*/encoding")):
        subprocess.run([sys.executable, "-m", "pytest", "-q", "test_encoding.py"], cwd=encoding, check=True)

    presets = sorted((VLLM_SCRIPTS / "presets").rglob("*.sh"))
    environ = {"PATH": os.environ["PATH"], "USER_VLLM_DATA_PARALLEL_RPC_IP": "127.0.0.1"}
    for preset in presets:
        load_config(preset, environ=environ, cwd=VLLM_SCRIPTS, resolve_aoti=False)
    print(f"Resolved {len(presets)} Shell preset paths in Python", flush=True)

    for launcher_options, preset in (
        (["--launcher", "mp"], "serial/Qwen3-0.6B_dp1_tp1_eager"),
        (["--launcher", "mpi"], "mpi/dense/Qwen3-0.6B_dp2_tp2_eager"),
        (["--pd"], "serial/Qwen3-0.6B_dp1_tp1_eager"),
    ):
        subprocess.run(
            [sys.executable, "python/run_vllm_test.py", "--dry-run", "--preset", preset, *launcher_options],
            cwd=VLLM_SCRIPTS,
            check=True,
        )

    for interpreter, launcher in (
        (sys.executable, "python/run_isolate_dp_test.py"),
        ("bash", "run_vllm_test.sh"),
        ("bash", "run_isolate_dp_test.sh"),
    ):
        subprocess.run([interpreter, launcher, "--help"], cwd=VLLM_SCRIPTS, check=True)


if __name__ == "__main__":
    main()
