"""Execute the test or benchmark selected for a serving run."""

import json
import shlex
import sys
import time

from paths import PYTHON_DIR, ROOT
from serving_http import chat_completion

PYTHON = sys.executable


def run_test(run, env, mode, *, timeout=None, max_tokens=16, temperature=0.7,
             watch_logs=False):
    if mode == "test":
        try:
            response = chat_completion(env, timeout)
        except TimeoutError:
            if timeout:
                return 124
            raise
        (run.path / "test.log").write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
        return 0

    test_dir = ROOT / "serve_test"
    scripts = {
        "multi": "test_multl_stream.py", "suite": "test_glm52_suite.py",
        "multimodal": "test_multimodal.py", "sleep": "test_sleep_wake.py",
        "sparse": "test_sparse_indexer_accuracy.py", "4k": "long_context_accuracy.py",
        "multi_length": "long_context_accuracy.py",
    }
    benchmark = {"bench", "spec_decode", "speed_bench", "multi_turn_bench", "coverage"}
    cwd = ROOT
    if mode in benchmark:
        command = [PYTHON, str(PYTHON_DIR / "benchmarks.py"), mode]
        if mode == "coverage" and (workload := env.get("RUN_VLLM_COVERAGE_WORKLOAD")):
            command = [
                PYTHON, str(PYTHON_DIR / "coverage_matrix.py"), "request",
                "--port", str(env["USER_VLLM_PORT"]), "--workload", workload,
            ]
        log = "bench.log"
    else:
        command = [PYTHON, str(test_dir / scripts[mode])]
        log = "test.log"
        if mode == "multi":
            cwd = run.path
            command.extend(["--max-tokens", str(max_tokens),
                            "--temperature", str(temperature)])
        if mode == "suite":
            command.extend(["--output", str(run.path / "suite_report.json"), *shlex.split(env.get("SUITE_TEST_ARGS", ""))])
        if mode in {"4k", "multi_length"}:
            command.extend(["--cases-file", str(test_dir / "long_context_data/long_context_squad_cases.jsonl"),
                            "--lengths", "4k" if mode == "4k" else "0.5k,4k,8k",
                            "--disable-thinking", "--temperature", "0", "--max-tokens", "256",
                            "--timeout", "7200", "--stream" if mode == "4k" else "--multi-stream",
                            "--results-dir", str(run.path / "long_context_results")])
    process = run.start(command, env, log, cwd)
    deadline = time.monotonic() + timeout if timeout else float("inf")
    while (code := process.poll()) is None:
        run.check_services()
        if watch_logs and (details := run.errors()):
            raise RuntimeError(details)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(f"Test exceeded {timeout} seconds", file=sys.stderr)
            return 124
        time.sleep(min(remaining, 0.25))
    return 128 - code if code < 0 else code
