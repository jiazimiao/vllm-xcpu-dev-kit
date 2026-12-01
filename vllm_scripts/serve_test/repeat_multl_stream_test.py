#!/usr/bin/env python3
"""Repeat the multi-stream client and retain each iteration's evidence."""

import argparse
import csv
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from environment import load_config
from serving_http import api_json
from serving import ROOT

WARNINGS = re.compile(r"\[警告\]|\[请求失败\]|\[空输出诊断\]|空正文|空输出")


def timestamp():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-e", "--preset", required=True)
    parser.add_argument("-n", "--iterations", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("-o", "--output-root", type=Path, default=ROOT / "logs/repeat_multl_stream")
    parser.add_argument("--case")
    parser.add_argument("--python", default=os.environ.get("PYTHON") or sys.executable)
    parser.add_argument("--include-long", action="store_true")
    parser.add_argument("--no-health-check", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()
    if min(args.iterations, args.max_tokens) < 1 or not args.temperature >= 0:
        parser.error("Expected positive iterations and max tokens, and nonnegative temperature")
    env = load_config(args.preset, resolve_aoti=False)
    env["VLLM_SCRIPTS_CONFIG_RESOLVED"] = "1"
    if args.include_long:
        env["VLLM_PD_MULTI_INCLUDE_LONG"] = "1"
    if not args.no_health_check:
        api_json(env["USER_VLLM_PORT"], "v1/models")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", args.case or Path(args.preset).stem)
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{stamp}_{label}.", dir=output))
    command = [args.python, str(Path(__file__).with_name("test_multl_stream.py")),
               "--max-tokens", str(args.max_tokens), "--temperature", str(args.temperature)]
    failed = False
    with (run / "summary.tsv").open("w", newline="") as summary:
        writer = csv.writer(summary, delimiter="\t")
        writer.writerow(["iteration", "status", "exit_code", "start_time", "end_time", "output_log", "workdir"])
        for index in range(1, args.iterations + 1):
            directory = run / f"iter_{index:04d}"
            directory.mkdir()
            output_log = directory / "test_multl_stream.output.log"
            start = timestamp()
            with output_log.open("wb") as handle:
                code = subprocess.call(command, cwd=directory, env=env, stdout=handle, stderr=subprocess.STDOUT)
            end = timestamp()
            logs = sorted(directory.glob("vllm_task_*.log"))
            warning = any(WARNINGS.search(path.read_text(errors="replace")) for path in [output_log, *logs])
            status = "failed" if code else "warning" if warning else "success"
            failed |= bool(code)
            meta = dict(iteration=index, start_time=start, workdir=directory, python=args.python,
                        test_script=command[1], preset=args.preset, max_tokens=args.max_tokens,
                        temperature=args.temperature, include_long=int(args.include_long), command=json.dumps(command),
                        end_time=end, exit_code=code, status=status, output_log=output_log,
                        task_logs=" ".join(path.name for path in logs))
            (directory / "metadata.txt").write_text("".join(f"{key}={value}\n" for key, value in meta.items()))
            writer.writerow([index, status, code, start, end, output_log, directory])
            summary.flush()
            print(f"{index}/{args.iterations} {status} {directory}", flush=True)
            if code and args.stop_on_fail:
                break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
