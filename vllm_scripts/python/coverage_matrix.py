#!/usr/bin/env python3
"""Collect XCPU operator shapes from complete, locally cached model weights."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cli_arguments import serve_options
from config import load_config, preset_name
from paths import PYTHON_DIR, ROOT
from preset_config import all_presets

DEFAULT_PRESET = "serial/Qwen3-0.6B_dp1_tp1_eager"
# Preserve the original baseline configuration for the Llama checkpoint.
BASELINE_PRESETS = {"llama-3.2-1b-instruct": DEFAULT_PRESET}
ARCHITECTURE_PRESETS = {
    "DeepseekV2ForCausalLM": "mpi/moe/DeepSeek-V2-Lite_dp1_tp1_disable_mla_eager",
}
EXCLUDED = re.compile(r"dummy|tiny.random|draft|dflash|eagle|whisper|asr|speech|rerank|embedding", re.I)
VARIANTS = {
    "compile": [
        "serial/Qwen3-0.6B_dp1_tp1_compile",
        "serial/Qwen3.5-0.8B_dp1_tp1_compile",
        "serial/GLM-5.2-MXFP4_dp1_tp1_compile_sparse_attn_fp8_kvcache",
        "serial/DeepSeek-V4.1-Flash_dp1_tp1_compile",
    ],
    "tp": ["mp/Qwen3-0.6B_dp1_tp2_mp_eager", "mpi/dense/Qwen3.5-0.8B_dp1_tp2_eager"],
    "ep": [
        "mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v6",
        "mpi/moe/DeepSeek-V4.1-Flash_dp2_tp2_ep_eager_alltoallv_v6",
    ],
    "spec": ["serial/dflash/Qwen3.5-4B_dp1_tp1_eager_dflash_4",
             "serial/dflash/GLM-5.2-MXFP4_dp1_tp1_eager_sparse_attn_fp8_kvcache_dflash_5",
             "serial/dspark/DeepSeek-V4.1-Flash_dp1_tp1_eager_dspark_5"],
}


@dataclass(frozen=True)
class Checkpoint:
    name: str
    path: str
    architecture: str
    quantization: str
    bytes: int


def read_json(path: Path):
    return json.loads(path.read_text())


def checkpoint(name: str, path: Path) -> Checkpoint | None:
    config = read_json(path / "config.json")
    architecture = next(iter(config.get("architectures") or []), "")
    if EXCLUDED.search(f"{name} {architecture}"):
        return None
    if not re.search(r"For(?:CausalLM|ConditionalGeneration)|LMHeadModel", architecture):
        return None
    if not any((path / name).is_file() for name in (
        "tokenizer.json", "tokenizer.model", "vocab.json", "spiece.model", "tekken.json"
    )):
        return None

    for index_name, single_name in (
        ("model.safetensors.index.json", "model.safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model.bin"),
    ):
        index = path / index_name
        if index.is_file():
            files = {path / f for f in read_json(index)["weight_map"].values()}
        else:
            files = {path / single_name}
        if files and all(f.is_file() and f.stat().st_size > 0 for f in files):
            quant = config.get("quantization_config") or {}
            quantization = quant.get("quant_method") or "unquantized"
            return Checkpoint(name, str(path.resolve()), architecture, quantization,
                              sum(f.stat().st_size for f in files))
    return None


def inventory(weights: Path) -> list[Checkpoint]:
    hf = weights / "huggingface/hub"
    ms = weights / "modelscope"
    candidates = []
    for repo in sorted(hf.glob("models--*")):
        main = repo / "refs/main"
        snapshots = sorted((repo / "snapshots").iterdir()) if (repo / "snapshots").is_dir() else []
        if main.is_file():
            preferred = repo / "snapshots" / main.read_text().strip()
            snapshots = [preferred, *(path for path in snapshots if path != preferred)]
        candidates.extend((repo.name.removeprefix("models--").replace("--", "/"), p) for p in snapshots)
    for path in sorted(ms.glob("hub/models/[!.]*/*")):
        candidates.append((f"{path.parent.name}/{path.name.replace('___', '.')}", path))
    for path in sorted(ms.glob("models/[!.]*/snapshots/master")):
        name = path.parents[1].name
        if not name.startswith("--"):
            candidates.append((name.replace("--", "/", 1), path))

    found = {}
    for name, path in candidates:
        if not (path / "config.json").is_file():
            continue
        model = checkpoint(name, path)
        if model:
            found.setdefault(name.lower(), model)
    return sorted(found.values(), key=lambda model: (model.bytes, model.name))


def model_key(name: str) -> str:
    name = name.replace("/snapshots/master", "").rsplit("/", 1)[-1]
    return name.lower().removeprefix("deepseek-ai--").removesuffix("-1017")


def make_plan(models: list[Checkpoint]) -> list[tuple[Checkpoint, str, str]]:
    by_name = {model_key(model.name): model for model in models}
    if "deepseek-v2-lite-chat" in by_name:
        by_name["deepseek-v2-lite"] = by_name["deepseek-v2-lite-chat"]
    presets = {}
    for name in all_presets():
        if "dummy" in name.lower():
            continue
        env = load_config(name, cwd=ROOT, resolve_aoti=False)
        options = serve_options(env)
        if "--load-format=dummy" in options or ("--load-format", "dummy") in zip(options, options[1:]):
            continue
        presets[name] = model_key(env["USER_VLLM_MODEL"])

    selected = []
    for model in models:
        options = [
            preset for preset, name in presets.items()
            if by_name.get(name) == model and "eager" in preset
            and not re.search(r"dflash|dspark|engram|eagle|multimodal|sleep|mtp|afd|_pd|af_ep", preset, re.I)
        ]
        options.sort(key=lambda preset: (
            not preset.startswith("serial/"),
            "_dp1_tp1_" not in preset,
            "_dp1_tp2_" not in preset, preset,
        ))
        fallback = ARCHITECTURE_PRESETS.get(model.architecture, DEFAULT_PRESET)
        preset = BASELINE_PRESETS.get(model_key(model.name), options[0] if options else fallback)
        selected.append((model, preset, "baseline"))

    for mode, paths in VARIANTS.items():
        for preset in paths:
            model = by_name.get(presets.get(preset))
            if model:
                selected.append((model, preset, mode))
    return selected


def api(url: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data, {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            return response.read().decode()
    except HTTPError as error:
        raise RuntimeError(f"{url}: HTTP {error.code}: {error.read().decode()}") from error


def request_workload(port: int, workload: str) -> None:
    base_url = f"http://127.0.0.1:{port}"
    model = json.loads(api(f"{base_url}/v1/models"))["data"][0]["id"]
    short = "Name three colors and use each in a short sentence."
    long = " ".join(
        f"Record {index}: the sample contains copper, glass, and wood."
        for index in range(64)
    ) + " Summarize the records in three sentences."
    cases = [("short", [(short, 8)])]
    if workload == "mixed":
        cases += [("long", [(long, 16)]), ("concurrent", [(short, 24), (long, 24)])]
    elif workload == "spec":
        cases += [("speculative", [(short, 32), (long, 32)])]

    def completion(item):
        prompt, tokens = item
        response = json.loads(api(f"{base_url}/v1/completions", {
            "model": model, "prompt": prompt, "max_tokens": tokens, "temperature": 0,
            "ignore_eos": True,
        }))
        usage = response["usage"]
        if usage["completion_tokens"] < 1:
            raise RuntimeError("Completion returned no generated tokens")
        return usage

    for name, prompts in cases:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            print(json.dumps({"case": name, "requests": list(pool.map(completion, prompts))}), flush=True)

    if workload == "spec":
        metrics = api(f"{base_url}/metrics")
        counters = {}
        for name in ("num_draft_tokens", "num_accepted_tokens"):
            pattern = rf"^vllm:spec_decode_{name}_total(?:{{[^\n]*}})? ([^\n ]+)"
            counters[name] = sum(float(value) for value in re.findall(pattern, metrics, re.M))
        print(json.dumps({"spec_decode": counters}), flush=True)
        if not counters["num_draft_tokens"]:
            raise RuntimeError("No speculative draft tokens were observed")


def write_json(path: Path, data) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def describe(model: Checkpoint, preset: str, mode: str) -> dict:
    return {"checkpoint": asdict(model), "preset": preset, "scenario": mode}


def completed_cases(root: Path) -> dict:
    results = {}
    for path in sorted(root.glob("*/*/result.json"), key=lambda path: path.stat().st_mtime):
        row = read_json(path)
        key = (row["checkpoint"]["path"], row["scenario"], preset_name(row["preset"]))
        if key not in results or row["status"] == "passed" or results[key]["status"] != "passed":
            results[key] = row
    return results


def report(plan, root: Path) -> list[dict]:
    results = completed_cases(root)
    rows = []
    for model, preset, mode in plan:
        row = results.get((model.path, mode, preset))
        if row is None:
            row = {**describe(model, preset, mode), "status": "pending"}
        elif row["status"] == "failed" and "errors" not in row:
            row["errors"] = failure_details(Path(row["directory"]))
        rows.append(row)
    return rows


def failure_details(case: Path) -> list[str]:
    errors = []
    log_names = ("mpi_workers.log", "vllm_head_log.txt", "vllm_serve_log.txt",
                 "bench.log", "run_vllm_test.log")
    for name in log_names:
        for path in sorted((case / "logs/runs").glob(f"*/{name}")):
            for line in path.read_text(errors="replace").splitlines():
                match = re.search(r"\b(?:\w+Error|Exception): .+", line)
                if match and match[0] not in errors:
                    errors.append(match[0])
    if not errors and (case / "launcher.log").is_file():
        lines = (case / "launcher.log").read_text(errors="replace").splitlines()
        errors = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in lines
                  if "[ERROR]" in line and " -> " not in line]
        if not errors:
            errors = [line for line in lines if line.strip()
                      and not line.startswith(("Run logs: ", "Service ready on port "))][-1:]
    return errors[:8]


def execution_details(case: Path) -> list[dict]:
    result = []
    for path in sorted((case / "logs/runs").glob("*/*log*")):
        for line in path.read_text(errors="replace").splitlines():
            if "Initializing a V1 LLM engine" not in line:
                continue
            fields = dict(re.findall(
                r"\b(enforce_eager|tensor_parallel_size|pipeline_parallel_size|"
                r"data_parallel_size|dtype)=(\w+(?:\.\w+)?)", line))
            match = re.search(r"compilation_config=(.*)$", line)
            if match:
                fields["compilation_config"] = match[1]
            if fields and fields not in result:
                result.append(fields)
    return result


def run(args, plan) -> int:
    if not plan:
        raise SystemExit("No coverage scenarios matched")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    for number, (model, preset, mode) in enumerate(plan, 1):
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", model.name)
        workload = "spec" if mode == "spec" else args.workload
        previous = (
            completed_cases(root.parent).get((model.path, mode, preset))
            if args.reuse_passed else None
        )
        if previous and previous["status"] == "passed" and previous.get("workload") == workload:
            summary.append(previous)
            continue
        case = root / f"{number:02d}_{name}_{mode}_{Path(preset).name}"
        manifest = case / "result.json"
        if args.resume and manifest.exists():
            previous = read_json(manifest)
            if (previous["status"] == "passed" and previous.get("workload") == workload
                    and previous["checkpoint"]["path"] == model.path):
                summary.append(previous)
                continue
        if case.exists() and args.resume:
            case = Path(f"{case}.retry.{datetime.now():%H%M%S_%f}")
        case.mkdir()
        result = describe(model, preset, mode)
        result.update(workload=workload, directory=str(case))
        overrides = {
            "USER_VLLM_MAX_MODEL_LEN": "2048",
            "USER_VLLM_MAX_NUM_BATCHED_TOKENS": "256",
            "VLLM_CPU_KVCACHE_SPACE": "6" if model.bytes >= 100 * 2**30 else "1",
            "USER_VLLM_LOGGING_LEVEL": "INFO",
            "USER_VLLM_DATA_PARALLEL_RPC_PORT": str(args.port + 1000),
        }
        if opt_level := os.environ.get("AOT_INDUCTOR_COMPILE_WRAPPER_OPT_LEVEL"):
            overrides["AOT_INDUCTOR_COMPILE_WRAPPER_OPT_LEVEL"] = opt_level
        env = dict(
            os.environ, RUN_VLLM_COVERAGE_WORKLOAD=workload,
            TORCH_XCPU_DUMP_SHAPES_STDOUT="0",
            TORCH_XCPU_DUMP_SHAPES_OUTPUT_DIR=str(case / "shapes"),
            VLLM_TEST_LOG_DIR=str(case / "logs"), VLLM_TEST_MAX_WAIT=str(args.startup_timeout),
            VLLM_USE_MODELSCOPE="False",
        )
        if not (env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")):
            env["HF_HUB_CACHE"] = str(args.weights.resolve() / "huggingface/hub")
        command = [sys.executable, str(PYTHON_DIR / "run_vllm_test.py"), "--preset", preset,
                   "--model", model.path, "--port", str(args.port),
                   "--coverage", "--auto-port", "--test-timeout", str(args.request_timeout)]
        for key, value in overrides.items():
            command.extend(["--set", f"{key}={value}"])
        if model.architecture == "OPTForCausalLM":
            command.extend(["--serve-arg=--dtype", "--serve-arg=float32"])
        if mode == "spec" and model_key(model.name) == "glm-5.2-mxfp4":
            draft = args.weights / "modelscope/models/UCloud-AILab--GLM-5.2-FP8-DFlash/snapshots/master"
            if (draft / "config.json").is_file():
                env.setdefault("USER_VLLM_DFLASH_MODEL", str(draft.resolve()))
        print(f"[{number}/{len(plan)}] {model.name} {mode} {preset}", flush=True)
        with (case / "launcher.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT)

        operators = Counter()
        invalid_records = []
        for path in (case / "shapes").rglob("*.json"):
            try:
                operators[read_json(path)["op_name"]] += 1
            except (OSError, ValueError, KeyError, TypeError):
                invalid_records.append(str(path))
        logs = list((case / "logs/runs").glob("*/bench.log"))
        outcomes = []
        for log in logs:
            outcomes.extend(json.loads(line) for line in log.read_text().splitlines()
                            if line.startswith(('{"case":', '{"spec_decode":')))
        result.update(
            exit_code=process.returncode, records=sum(operators.values()),
            operators=dict(operators), outcomes=outcomes,
            execution=execution_details(case),
        )
        result["status"] = (
            "passed" if process.returncode == 0 and operators and outcomes and not invalid_records
            else "failed"
        )
        if result["status"] == "failed":
            result["errors"] = failure_details(case)
        if invalid_records:
            result["invalid_records"] = invalid_records
        write_json(case / "result.json", result)
        summary.append(result)
        write_json(root / "summary.json", summary)
        print(f"  {result['status']}, {result['records']} records, {len(operators)} operators", flush=True)
    write_json(root / "summary.json", summary)
    return int(any(case["status"] != "passed" for case in summary))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "run", "report"):
        command = sub.add_parser(name)
        command.add_argument("--weights", type=Path, default=Path("/home/weights"))
        command.add_argument("--model", default=".*", help="case-insensitive regular expression")
        command.add_argument("--scenario", choices=("all", "baseline", *VARIANTS), default="all")
    runner = sub.choices["run"]
    runner.add_argument("--output", type=Path, default=ROOT / "logs" / "coverage" /
                        datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    runner.add_argument("--workload", choices=("smoke", "mixed"), default="mixed")
    runner.add_argument("--resume", action="store_true", help="reuse passed results in the output directory")
    runner.add_argument("--reuse-passed", action="store_true", help="reuse passed results from sibling run directories")
    runner.add_argument("--startup-timeout", type=int, default=1800)
    runner.add_argument("--request-timeout", type=int, default=240)
    runner.add_argument("--port", type=int, default=16080, help="first port to try")
    sub.choices["report"].add_argument("--runs", type=Path, default=ROOT / "logs/coverage")
    request = sub.add_parser("request")
    request.add_argument("--port", type=int, required=True)
    request.add_argument("--workload", choices=("smoke", "mixed", "spec"), required=True)
    args = parser.parse_args()

    if args.command == "request":
        request_workload(args.port, args.workload)
        return 0

    models = inventory(args.weights)
    plan = [(model, preset, mode) for model, preset, mode in make_plan(models)
            if re.search(args.model, model.name, re.I) and args.scenario in ("all", mode)]
    if args.command == "list":
        print(json.dumps([describe(*case) for case in plan], indent=2, ensure_ascii=False))
        return 0
    if args.command == "report":
        print(json.dumps(report(plan, args.runs), indent=2, ensure_ascii=False))
        return 0
    return run(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
