"""Build DeepSeek configurations from registered preset names."""

import json
import re

from cli_arguments import split_options

from .base import apply_defaults, mpi_backend, parallelism_from_name

MPI_OPTIONS = "--allow-run-as-root --bind-to none --map-by slot"
V4_ARGUMENTS = (
    "--block-size", "128",
    "--attention-config", '{"indexer_kv_dtype":"mxfp4"}',
    "--limit-mm-per-prompt", '{"image":0}',
    "--kernel-config", '{"enable_jit_warmup":false}',
)
V4_PARSERS = ("--tokenizer-mode", "deepseek_v41", "--reasoning-parser", "deepseek_v41")
COMPILE_ARGUMENTS = ("--compilation-config", '{"mode":3}')


def configure_v2_v3(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    v2 = model == "DeepSeek-V2-Lite"
    env["PD_MODE"] = "MIXED" if "ep" in tokens or "compile" in tokens else "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=(
            "deepseek-ai/DeepSeek-V2-Lite-Chat" if v2
            else "../models/deepseek-ai/DeepSeek-V3-0324-dummy-dense-1-moe-1"
        ),
        VLLM_USE_MPI_COORD="1",
        VLLM_CPU_USE_MPI="1",
    )
    if "eager" in tokens:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if v2:
        if "compile" in tokens:
            env["TORCH_XCPU_ENABLE_CHECK"] = "0"
        if env["PD_MODE"] == "NOT_MOE":
            env["USER_VLLM_MAX_MODEL_LEN"] = "2048"
        if "disable_mla" in suffix:
            env["VLLM_MLA_DISABLE"] = "1"
        return arguments
    if "alltoallv" in tokens:
        arguments += ("--all2all-backend", mpi_backend(preset_name))
    arguments += ("--load-format", "dummy")
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def flash_model_path(model, env):
    if model.endswith("-dummy-8-layer-lite"):
        return f"../models/deepseek-ai/{model.replace('-INT8-', '-INT8-UE8M0-')}"
    if model.endswith("-INT8"):
        return f"/cache/models/deepseek-ai/{model}-UE8M0-16x16"
    return f"{env.get('HOME', '')}/.cache/modelscope/models/deepseek-ai--{model}-1017/snapshots/master"


def configure_flash(env, cwd, *, preset_name):
    directory, basename = preset_name.rsplit("/", 1)
    model, _, suffix = basename.partition("_")
    tokens = suffix.split("_")
    dummy = model.endswith("-dummy-8-layer-lite")
    int8 = "-INT8" in model
    compile_model = "compile" in tokens
    engram = re.search(r"(?:^|_)engram(\d+)(?:_|$)", suffix)
    engram_ranks = (env.get("USER_VLLM_ENGRAM_SIZE") or engram[1]) if engram else None
    engram_test = directory.endswith("/engram_disagg_test")
    serial = directory.startswith("serial") and not engram
    dense = directory == "mpi/dense"

    env.update(
        PD_MODE="NOT_MOE" if serial else "MIXED",
        VLLM_USE_BREAKABLE_CUDAGRAPH="0",
        USER_VLLM_MAX_NUM_BATCHED_TOKENS=env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or "2048",
        VLLM_TEST_MAX_WAIT=env.get("VLLM_TEST_MAX_WAIT") or ("1800" if dummy else "3600"),
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "3600",
    )
    arguments = apply_defaults(env, cwd)
    env.pop("VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16", None)
    env.update(
        parallelism_from_name(preset_name, extra_ranks=0 if dense else engram_ranks),
        USER_VLLM_MODEL=flash_model_path(model, env),
        USER_VLLM_EAGER_OR_NOT="" if compile_model else "--enforce-eager",
    )
    if compile_model:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    if serial:
        env.pop("USER_VLLM_MP_RPC_WORKER_PER_NODE", None)
    else:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
    if dense or engram:
        env["VLLM_MPI_RUN_ARGS"] = env.get("VLLM_MPI_RUN_ARGS") or MPI_OPTIONS
    if engram:
        env.update(
            VLLM_XCPU_ENABLE_ENGRAM_DISAGG="1",
            USER_VLLM_ENGRAM_SIZE=engram_ranks,
            USER_VLLM_ENGRAM_OMP_NUM_THREADS=env.get("USER_VLLM_ENGRAM_OMP_NUM_THREADS") or "8",
        )
        if dummy:
            env["USER_VLLM_LOAD_FORMAT"] = "dummy"
    if suffix.endswith("_engram_parallel"):
        env["VLLM_XCPU_ENABLE_ENGRAM_PARALLEL"] = "1"

    if "alltoallv" in tokens:
        arguments += ("--all2all-backend", mpi_backend(preset_name))
    elif serial:
        arguments += ("--all2all-backend", "all_to_all_single")
    if dummy:
        arguments += ("--load-format", "dummy")
    arguments += V4_ARGUMENTS

    # Plain serial compile recipes places compilation options before its parser options.
    compile_before_parsers = serial and "dspark" not in tokens
    if compile_model and compile_before_parsers:
        arguments += COMPILE_ARGUMENTS
    arguments += V4_PARSERS
    if compile_model and engram_test:
        arguments += COMPILE_ARGUMENTS
    if "dspark" in tokens:
        draft_tokens = int(tokens[tokens.index("dspark") + 1])
        speculative = {"method": "dspark", "num_speculative_tokens": draft_tokens}
        arguments += ("--speculative-config", json.dumps(speculative, separators=(",", ":")))
    if compile_model and not (compile_before_parsers or engram_test):
        arguments += COMPILE_ARGUMENTS
    if int8 and "eager" in tokens and suffix.endswith("_engram_parallel"):
        arguments += tuple(split_options(env.get("USER_VLLM_EXTRA_ARGS", "")))
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


# Register the supported names so each experiment stays discoverable.
PRESETS = dict.fromkeys((
    "mpi/moe/DeepSeek-V2-Lite_dp1_tp1_disable_mla_eager",
    "mpi/moe/DeepSeek-V2-Lite_dp1_tp1_eager",
    "mpi/moe/DeepSeek-V2-Lite_dp1_tp2_disable_mla_eager",
    "mpi/moe/DeepSeek-V2-Lite_dp1_tp2_eager",
    "mpi/moe/DeepSeek-V2-Lite_dp2_tp2_compile",
    "mpi/moe/DeepSeek-V2-Lite_dp2_tp2_ep_eager_alltoallv_v2",
    "mpi/moe/DeepSeek-V3-0324-dummy-d1s1_dp1_tp1_dummy_eager",
    "mpi/moe/DeepSeek-V3-0324-dummy-d1s1_dp2_tp2_ep_dummy_eager_alltoallv_v2",

), configure_v2_v3) | dict.fromkeys((
    "mpi/dense/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp2_eager",
    "mpi/moe/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp2_tp2_ep_compile_alltoallv_v5_engram_parallel",
    "mpi/moe/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp2_tp2_ep_compile_alltoallv_v6",
    "mpi/moe/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp2_tp2_ep_compile_alltoallv_v6_engram2",
    "mpi/moe/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp2_tp2_ep_eager_alltoallv_v5_engram_parallel",
    "mpi/moe/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp2_tp2_ep_eager_alltoallv_v6",
    "mpi/moe/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp2_tp2_ep_eager_alltoallv_v6_engram2",
    "mpi/moe/DeepSeek-V4.1-Flash_dp2_tp2_ep_compile_alltoallv_v5",
    "mpi/moe/DeepSeek-V4.1-Flash_dp2_tp2_ep_compile_alltoallv_v5_engram8",
    "mpi/moe/DeepSeek-V4.1-Flash_dp2_tp2_ep_eager_alltoallv_v5_engram_parallel",
    "mpi/moe/DeepSeek-V4.1-Flash_dp2_tp2_ep_eager_alltoallv_v6",
    "mpi/moe/DeepSeek-V4.1-Flash_dp2_tp2_ep_eager_alltoallv_v6_engram8",
    "mpi/moe/dspark/DeepSeek-V4.1-Flash_dp2_tp2_ep_compile_alltoallv_v5_dspark_5",
    "mpi/moe/dspark/DeepSeek-V4.1-Flash_dp2_tp2_ep_compile_alltoallv_v5_dspark_5_engram8",
    "mpi/moe/dspark/DeepSeek-V4.1-Flash_dp2_tp2_ep_eager_alltoallv_v6_dspark_5",
    "mpi/moe/dspark/DeepSeek-V4.1-Flash_dp2_tp2_ep_eager_alltoallv_v6_dspark_5_engram8",
    "mpi/moe/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp2_eager_engram2",
    "serial/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_compile",
    "serial/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_eager",
    "serial/DeepSeek-V4.1-Flash_dp1_tp1_compile",
    "serial/DeepSeek-V4.1-Flash_dp1_tp1_eager",
    "serial/dspark/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_compile_dspark_5",
    "serial/dspark/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_eager_dspark_5",
    "serial/dspark/DeepSeek-V4.1-Flash_dp1_tp1_compile_dspark_5",
    "serial/dspark/DeepSeek-V4.1-Flash_dp1_tp1_eager_dspark_5",
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_compile_dspark_5_engram2",
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_compile_engram2",
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_eager_dspark_5_engram2",
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp1_eager_engram2",
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp2_eager_engram2",
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash_dp1_tp1_compile_dspark_5_engram8",
), configure_flash)
