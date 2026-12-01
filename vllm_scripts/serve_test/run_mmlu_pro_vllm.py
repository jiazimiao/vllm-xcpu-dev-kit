#!/usr/bin/env python3
"""Evaluate a running vLLM instance with MMLU-Pro and lm-eval."""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

PROFILES = {
    "qwen35_text_nonthinking": ("1.0", "1.0", "2.0"),
    "qwen35_text_thinking": ("1.0", "0.95", "1.5"),
    "qwen36_thinking": ("1.0", "0.95", "0.0"),
    "qwen36_coding": ("0.6", "0.95", "0.0"),
    "qwen36_instruct": ("0.7", "0.8", "1.5"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full"], default="smoke", nargs="?")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    env = os.environ
    model = env.get("USER_VLLM_MODEL") or "Qwen/Qwen3.5-0.8B"
    root = env.get("VLLM_ROOT") or f'http://localhost:{env.get("USER_VLLM_PORT") or "8000"}'
    batch = env.get("BATCH_SIZE") or "1"
    concurrent = env.get("NUM_CONCURRENT") or "64"
    timeout = env.get("API_TIMEOUT") or "300"
    retries = env.get("MAX_RETRIES") or "3"
    if not all(value.isdecimal() and int(value) > 0 for value in (batch, concurrent, timeout)):
        parser.error("BATCH_SIZE, NUM_CONCURRENT, and API_TIMEOUT must be positive integers")
    kwargs = env.get("GEN_KWARGS")
    if kwargs is None:
        profile = env.get("SAMPLING_PROFILE") or "auto"
        if profile == "auto":
            if "qwen3.5" in model.lower():
                profile = "qwen35_text_thinking" if args.thinking else "qwen35_text_nonthinking"
            elif "qwen3.6" in model.lower():
                profile = "qwen36_thinking" if args.thinking else "qwen36_instruct"
            else:
                profile = "generic"
                print(f"Using generic sampling for {model}", file=sys.stderr)
        if profile == "generic":
            kwargs = "do_sample=True,temperature=1.0,top_p=0.95,top_k=40"
        elif profile in PROFILES:
            temperature, top_p, penalty = PROFILES[profile]
            kwargs = (f"do_sample=True,temperature={temperature},top_p={top_p},top_k=20,"
                      f"min_p=0.0,presence_penalty={penalty},repetition_penalty=1.0")
        else:
            parser.error(f"Unknown SAMPLING_PROFILE: {profile}")

    smoke = args.mode == "smoke"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = env.get("RUN_NAME") or f"mmlu_pro_vllm_{args.mode}_{stamp}"
    output = env.get("OUTPUT_PATH") or f"./results/{name}"
    tasks = env.get("TASKS") or ("mmlu_pro_biology" if smoke else "mmlu_pro")
    limit = (env.get("LIMIT") or env.get("LIMIT_PER_TASK") or "2") if smoke else env.get("LIMIT_PER_TASK")
    model_args = (f"model={model},base_url={root}/v1/completions,num_concurrent={concurrent},"
                  f"timeout={timeout},max_retries={retries},tokenized_requests=False")
    try:
        with urlopen(f"{root}/v1/models", timeout=5):
            pass
    except OSError as exc:
        parser.exit(1, f"Cannot reach {root}/v1/models: {exc}\n")
    cmd = [sys.executable, "-u", "-m", "lm_eval", "run", "--model", "local-completions",
           "--model_args", model_args, "--tasks", tasks, "--batch_size", batch,
           "--output_path", output, "--log_samples"]
    if kwargs:
        cmd.extend(["--gen_kwargs", kwargs])
    if limit:
        cmd.extend(["--limit", limit])
    if env.get("WRITE_OUT") == "1":
        cmd.append("--write_out")
    print(json.dumps(cmd), flush=True)
    if status_log := env.get("STATUS_LOG"):
        path = Path(status_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            return process.wait()
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
