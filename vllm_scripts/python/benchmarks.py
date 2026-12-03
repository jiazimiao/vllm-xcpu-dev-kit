"""Run the bundled serving benchmarks."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from cli_arguments import serve_options, split_options

from config import load_config
from paths import ROOT
from serving import PYTHON

DATA = ROOT / "serve_test/data"


def benchmark_commands(mode, env):
    def get(name, default=""):
        return env.get(name) or str(default)

    shared = ["--port", env["USER_VLLM_PORT"], "--model", env["USER_VLLM_MODEL"]]
    bench = ["vllm", "bench", "serve", *shared, "--backend", "vllm", "--endpoint", "/v1/completions"]
    salt = "" if env.get("BENCH_DISABLE_CACHE_SALT") == "1" else get("BENCH_CACHE_SALT", f"bench-{time.time_ns()}")

    def salt_args(value):
        return ["--extra-body", json.dumps({"cache_salt": value})] if value else []

    if mode == "bench":
        yield [*bench, "--dataset-name", "random", "--random-input-len", "16", "--random-output-len", "8",
               "--random-range-ratio", "0.0", "--profile", *salt_args(salt), "--num-prompts", "1"]
    elif mode == "coverage":
        for count in ("1", "2"):
            yield [*bench, "--dataset-name", "random", "--random-input-len", "7", "--random-output-len", "2",
                   "--random-range-ratio", "0", "--temperature", "0.5", "--profile", "--num-prompts", count]
    elif mode == "spec_decode":
        options = serve_options(env)
        tokenizer = []
        if "--tokenizer-mode" in options:
            tokenizer = ["--tokenizer-mode", options[options.index("--tokenizer-mode") + 1]]
        yield [*bench, *tokenizer, "--dataset-name", "spec_bench", "--dataset-path", str(DATA / "spec_bench.jsonl"),
               "--num-prompts", get("SPEC_BENCH_NUM_PROMPTS", 1), "--spec-bench-category",
               get("SPEC_BENCH_CATEGORY", "coding"), "--max-concurrency", "16", "--request-rate", "inf",
               "--spec-bench-output-len", get("SPEC_BENCH_OUTPUT_LEN", 16),
               *split_options(get("SPEC_BENCH_EXTRA_ARGS")), "--profile", "--disable-shuffle", "--save-result"]
    elif mode == "multi_turn_bench":
        flags = {
            "HOST": ("host", "127.0.0.1"), "DATASET_MODE": ("dataset-mode", "corpus"),
            "NUM_CONVERSATIONS": ("num-conversations", 4), "NUM_TURNS": ("num-turns", 4),
            "COMMON_PREFIX_TOKENS": ("common-prefix-tokens", 0), "INITIAL_CONTEXT_TOKENS": ("initial-context-tokens", 640),
            "INPUT_TOKENS": ("turn-input-tokens", 256), "OUTPUT_TOKENS": ("turn-output-tokens", 64),
            "MAX_CONCURRENCY": ("max-concurrency", 4), "REQUEST_RATE": ("request-rate", "inf"),
            "TEMPERATURE": ("temperature", "0.0"), "MEASURE_TURNS": ("measure-turns", "3:4"),
            "RESULT_DIR": ("result-dir", ROOT / "serve_test/multi_turn_results"),
            "SEED": ("seed", 0), "TIMEOUT_SEC": ("timeout-sec", 600),
            "TIMELINE_ITL_THRESHOLDS": ("timeline-itl-thresholds", "50,150"), "TIMELINE_SCOPE": ("timeline-scope", "all"),
        }
        cmd = [PYTHON, str(ROOT / "serve_test/bench_multi_turn.py"), *shared]
        for name, (flag, default) in flags.items():
            cmd.extend([f"--{flag}", get(f"MULTI_TURN_{name}", default)])
        if path := get("MULTI_TURN_DATASET_PATH"):
            cmd.extend(["--dataset-path", path])
        if paths := split_options(get("MULTI_TURN_CORPUS_PATHS")):
            cmd.extend(["--corpus-paths", *paths])
        cmd.append("--phase-barrier" if get("MULTI_TURN_PHASE_BARRIER", 1) == "1" else "--no-phase-barrier")
        for flag in ("ignore-eos", "enable-thinking", "profile-window", "plot-timeline"):
            if get(f'MULTI_TURN_{flag.replace("-", "_").upper()}') == "1":
                cmd.append(f"--{flag}")
        if not salt:
            cmd.append("--disable-cache-salt")
        elif env.get("BENCH_CACHE_SALT"):
            cmd.extend(["--cache-salt", salt])
        Path(get("MULTI_TURN_RESULT_DIR", ROOT / "serve_test/multi_turn_results")).mkdir(parents=True, exist_ok=True)
        yield [*cmd, *split_options(get("MULTI_TURN_EXTRA_ARGS"))]
    elif mode == "speed_bench":
        data = Path(get("SPEED_BENCH_DATA_DIR", DATA / "speed_bench"))
        archive = Path(get("SPEED_BENCH_ARCHIVE", DATA / "speed_bench_jsonl.tar.gz"))
        if not data.is_dir() and archive.is_file():
            data.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(data.parent)], check=True)
        if not data.is_dir():
            raise ValueError(f"SPEED-Bench data directory missing: {data}")
        result = Path(get("SPEED_BENCH_RESULT_DIR", ROOT / "serve_test/bench_results"))
        result.mkdir(parents=True, exist_ok=True)
        subsets = get("SPEED_BENCH_SUBSETS", get("SPEED_BENCH_SUBSET", "qualitative")).replace(",", " ").split()
        if not subsets:
            raise ValueError("Specify at least one SPEED-Bench subset")
        for subset in subsets:
            if not (data / f"{subset}.jsonl").is_file():
                raise ValueError(f"Missing SPEED-Bench subset: {subset}")
        for subset in subsets:
            cmd = [*bench, "--host", get("SPEED_BENCH_HOST", "127.0.0.1"), "--dataset-name", "speed_bench",
                   "--dataset-path", str(data), "--speed-bench-dataset-subset", subset,
                   "--num-prompts", get("SPEED_BENCH_NUM_PROMPTS", 4),
                   "--max-concurrency", get("SPEED_BENCH_MAX_CONCURRENCY", 16),
                   "--request-rate", get("SPEED_BENCH_REQUEST_RATE", "inf"),
                   "--speed-bench-output-len", get("SPEED_BENCH_OUTPUT_LEN", 64),
                   "--label", f"speed_bench-{subset}", "--result-dir", str(result), "--save-result"]
            if category := get("SPEED_BENCH_CATEGORY"):
                cmd.extend(["--speed-bench-category", category])
            if temp := env.get("SPEED_BENCH_TEMPERATURE", "0"):
                cmd.extend(["--temperature", temp])
            for flag, default in [("disable-shuffle", "1"), ("ignore-eos", "0"), ("profile", "0"), ("plot-timeline", "0")]:
                if get(f'SPEED_BENCH_{flag.replace("-", "_").upper()}', default) == "1":
                    cmd.append(f"--{flag}")
                    if flag == "plot-timeline":
                        cmd.extend(["--timeline-itl-thresholds", get("SPEED_BENCH_TIMELINE_ITL_THRESHOLDS", "50,150")])
            yield [*cmd, *salt_args(f"{salt}-{subset}" if salt else ""), *split_options(get("SPEED_BENCH_EXTRA_ARGS"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bench", "coverage", "spec_decode", "speed_bench", "multi_turn_bench"))
    parser.add_argument("-e", "--preset")
    parser.add_argument("--config")
    args = parser.parse_args()
    env = load_config(args.preset, args.config, resolve_aoti=False)
    for command in benchmark_commands(args.mode, env):
        code = subprocess.call(command, env=env)
        if code:
            return 128 - code if code < 0 else code
    if args.mode == "bench":
        from serving_http import chat_completion

        chat_completion(env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
