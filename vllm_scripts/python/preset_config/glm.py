"""Serving configurations for the glm model family."""

import json
import os
import re
from .base import mpi_backend, ROOT, apply_defaults, dflash_options, number, parallelism_from_name
from . import apply_preset

GLM_OPTIONS = (
    "--kernel-config", '{"enable_jit_warmup":false}',
    "--tool-call-parser", "glm47", "--enable-auto-tool-choice",
    "--reasoning-parser", "glm45",
)


def glm_dflash_options(env, tokens):
    method = "dflash2" if "dflash2" in tokens else "dflash"
    count = int(tokens[tokens.index(method) + 1])
    if method == "dflash2":
        draft = "incoai--GLM-5.3-DFlash2"
        options = ("--disable-hybrid-kv-cache-manager",)
    else:
        draft = "UCloud-AILab--GLM-5.2-FP8-DFlash"
        options = ()
    draft_model = env.get("USER_VLLM_DFLASH_MODEL") or (
        f"{env.get('HOME', '')}/.cache/modelscope/models/{draft}/snapshots/master"
    )
    return options + dflash_options(
        draft_model, env.get("USER_VLLM_DFLASH_SAMPLE_METHOD") or "greedy", count,
    )


def configure_afd(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    dummy = model.endswith("-dummy-7-layer-lite")
    mxfp4 = model.endswith("-MXFP4")
    compile_model = "compile" in tokens
    single_attention_rank = "dp1" in tokens and "tp1" in tokens
    ranks = re.search(r"_af_ep(\d*)(?:_|$)", suffix)[1]
    ep_size = env.get("USER_VLLM_EP_SIZE") or ranks or "2"

    env["PD_MODE"] = "MIXED"
    if not dummy:
        env.update(
            USER_VLLM_MAX_NUM_BATCHED_TOKENS=env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or "2048",
            VLLM_TEST_MAX_WAIT=env.get("VLLM_TEST_MAX_WAIT") or ("2400" if single_attention_rank else "1800"),
            VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "3600",
        )
        if compile_model or single_attention_rank:
            env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    arguments = apply_defaults(env, cwd)
    model_source = "../models/ZhipuAI" if dummy else "amd" if mxfp4 else "ZhipuAI"
    env.update(
        parallelism_from_name(preset_name, extra_ranks=ep_size),
        USER_VLLM_MODEL=f"{model_source}/{model}",
        USER_VLLM_EAGER_OR_NOT="" if compile_model else "--enforce-eager",
        USER_VLLM_AFD_F_COMPILE="1" if compile_model else "0",
        VLLM_USE_MPI_COORD="1",
        VLLM_CPU_USE_MPI="1",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_XCPU_ENABLE_AF_EP="1",
        USER_VLLM_EP_SIZE=ep_size,
    )

    if dummy:
        env.update(USER_VLLM_MAX_NUM_BATCHED_TOKENS="16", USER_VLLM_LOAD_FORMAT="dummy")
    else:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
        if mxfp4:
            env["VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16"] = "1"
        else:
            env.pop("VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16", None)
        if single_attention_rank:
            env["VLLM_MPI_RUN_ARGS"] = env.get("VLLM_MPI_RUN_ARGS") or "--allow-run-as-root --bind-to none --map-by slot"
            if compile_model:
                arguments += ("--compilation-config", '{"mode":3}')

    arguments += ("--all2all-backend", mpi_backend(preset_name))
    if dummy:
        arguments += ("--load-format", "dummy")
    kv_dtype = env.get("USER_VLLM_KV_CACHE_DTYPE") or (None if dummy else "fp8")
    if kv_dtype:
        arguments += ("--kv-cache-dtype", kv_dtype)
    arguments += (
        "--kernel-config", '{"enable_jit_warmup":false}',
        "--tool-call-parser", "glm47", "--enable-auto-tool-choice",
        "--reasoning-parser", "glm45",
    )
    if "dflash2" in tokens:
        arguments += glm_dflash_options(env, tokens)
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def mpi_moe_glm_5_2_fp8_dummy_7_layer_lite_dp1_tp4_eager_fp8_kvcache(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '900',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '1200',
    })
    arguments = apply_defaults(env, cwd)
    env.pop('VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16', None)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': '../models/ZhipuAI/GLM-5.2-FP8-dummy-7-layer-lite',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single', '--load-format', 'dummy')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_fp8_dummy_7_layer_lite_dp2_tp4_ep8_eager_fp8_kvcache_alltoallv_v5(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '1200',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '1200',
    })
    arguments = apply_defaults(env, cwd)
    env.pop('VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16', None)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': env.get('USER_VLLM_EAGER_OR_NOT', '--enforce-eager'),
        'USER_VLLM_MODEL': '../models/ZhipuAI/GLM-5.2-FP8-dummy-7-layer-lite',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    cpu_count = str(os.cpu_count() or 1)
    env.update({
        'OMP_NUM_THREADS': env.get('USER_OMP_NUM_THREADS') or str(int(cpu_count or 0) // (number(env, 'USER_VLLM_DATA_PARALLEL_SIZE') * number(env, 'USER_VLLM_MPC_SIZE'))),
    })
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    arguments += ('--all2all-backend', 'mpi_alltoallv_v5', '--load-format', 'dummy')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def configure_mpi_fp8_cache(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    mxfp4 = model.endswith("-MXFP4")
    compile_model = "compile" in tokens
    env.update(
        PD_MODE="NOT_MOE" if not mxfp4 and tokens[:2] == ["dp1", "tp2"] else "MIXED",
        USER_VLLM_MAX_NUM_BATCHED_TOKENS=env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or "2048",
        VLLM_TEST_MAX_WAIT=env.get("VLLM_TEST_MAX_WAIT") or "1800",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "3600",
    )
    if compile_model:
        env.update(VLLM_USE_BREAKABLE_CUDAGRAPH="0", TORCH_XCPU_ENABLE_CHECK="0")
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=f"{'amd' if mxfp4 else 'ZhipuAI'}/{model}",
        USER_VLLM_EAGER_OR_NOT="" if compile_model else "--enforce-eager",
        VLLM_USE_MPI_COORD="1",
        VLLM_CPU_USE_MPI="1",
    )
    if mxfp4:
        env["VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16"] = "1"
    else:
        env.pop("VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16", None)
    if "mk" in tokens:
        env["VLLM_XCPU_FUSED_MLA_QNORM_QB_UK"] = tokens[-1].removeprefix("v")
    backend = mpi_backend(preset_name) if "alltoallv" in tokens else "all_to_all_single"
    arguments += ("--all2all-backend", backend, "--kv-cache-dtype",
                  env.get("USER_VLLM_KV_CACHE_DTYPE") or "fp8")
    arguments += GLM_OPTIONS
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def mpi_moe_glm_5_2_int8_dummy_7_layer_lite_dp1_tp4_ep4_compile_fp8_kvcache_mk(env, cwd, *, preset_name):
    env.update({
        'USER_VLLM_MODEL': env.get('USER_VLLM_MODEL') or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-dummy-7-layer-lite',
    })
    arguments = apply_preset('mpi/moe/GLM-5.2-INT8_dp1_tp4_ep4_compile_fp8_kvcache_mk', env, cwd)
    arguments += ('--load-format', 'dummy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_int8_dummy_7_layer_lite_dp2_tp2_ep4_eager_fp8_kvcache_alltoallv_v5(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '900',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-dummy-7-layer-lite',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'mpi_alltoallv_v5', '--load-format', 'dummy')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_int8_dummy_7_layer_lite_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk(env, cwd, *, preset_name):
    env.update({
        'USER_VLLM_MODEL': env.get('USER_VLLM_MODEL') or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-dummy-7-layer-lite',
    })
    arguments = apply_preset('mpi/moe/GLM-5.2-INT8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk', env, cwd)
    arguments += ('--load-format', 'dummy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_int8_dp1_tp4_ep4_compile_fp8_kvcache(env, cwd, *, preset_name):
    env.update({
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'PD_MODE': 'MIXED',
        'VLLM_SHARED_EXPERT_DISABLE_TP': '0',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '2400',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_EAGER_OR_NOT': '',
        'USER_VLLM_MODEL': requested_model or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-16x16',
    })
    env.update({
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_int8_dp1_tp4_ep4_compile_fp8_kvcache_mk(env, cwd, *, preset_name):
    arguments = apply_preset('mpi/moe/GLM-5.2-INT8_dp1_tp4_ep4_compile_fp8_kvcache', env, cwd)
    env.update({
        'VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM': env.get('VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM') or '1',
        'TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL': env.get('TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL') or 'A2',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
    })
    if env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1' or env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1':
        env.update({'VLLM_XCPU_FUSED_MLA': '0'})
    env.update({
        'OMP_NUM_THREADS': '96',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    return arguments


def mpi_moe_glm_5_2_int8_dp1_tp4_ep4_eager_fp8_kvcache(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
        'VLLM_SHARED_EXPERT_DISABLE_TP': '0',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '1800',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-16x16',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_int8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'VLLM_SHARED_EXPERT_DISABLE_TP': '0',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '2400',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    arguments = apply_defaults(env, cwd)
    env.pop('VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16', None)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_EAGER_OR_NOT': env.get('USER_VLLM_EAGER_OR_NOT', ''),
        'USER_VLLM_MODEL': requested_model or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-16x16',
    })
    env.update({
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    cpu_count = str(os.cpu_count() or 1)
    env.update({
        'OMP_NUM_THREADS': env.get('USER_OMP_NUM_THREADS') or str(int(cpu_count or 0) // (number(env, 'USER_VLLM_DATA_PARALLEL_SIZE') * number(env, 'USER_VLLM_MPC_SIZE'))),
    })
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    arguments += ('--all2all-backend', 'mpi_alltoallv_v5')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_glm_5_2_int8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk(env, cwd, *, preset_name):
    arguments = apply_preset('mpi/moe/GLM-5.2-INT8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5', env, cwd)
    env.update({
        'VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM': env.get('VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM') or '1',
        'TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL': env.get('TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL') or 'A2',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
    })
    if env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1' or env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1':
        env.update({'VLLM_XCPU_FUSED_MLA': '0'})
    env.update({
        'OMP_NUM_THREADS': '96',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    return arguments


def mpi_moe_glm_5_2_mxfp4_dummy_7_layer_lite_dp2_tp2_ep_eager_alltoallv_v6(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16': '1',
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': '../models/ZhipuAI/GLM-5.2-MXFP4-W4A16-dummy-7-layer-lite',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'mpi_alltoallv_v6', '--load-format', 'dummy')
    if (env.get('USER_VLLM_KV_CACHE_DTYPE') or ''):
        arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE', ''))
    arguments += GLM_OPTIONS
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_dflash_glm_5_2_fp8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5(env, cwd, *, preset_name):
    env.update({
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'PD_MODE': 'MIXED',
        'VLLM_SHARED_EXPERT_DISABLE_TP': '0',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '3600',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    arguments = apply_defaults(env, cwd)
    env.pop('VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16', None)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_EAGER_OR_NOT': '',
        'USER_VLLM_MODEL': 'ZhipuAI/GLM-5.2-FP8',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += (
        '--kernel-config', '{"enable_jit_warmup":false}',
        '--disable-hybrid-kv-cache-manager',
        '--tool-call-parser', 'glm47',
        '--enable-auto-tool-choice',
        '--reasoning-parser', 'glm45',
    )
    draft_model = (env.get('USER_VLLM_DFLASH_MODEL') or env.get('HOME', '') + '/.cache/modelscope/models/incoai--GLM-5.3-DFlash2/snapshots/master')
    arguments += dflash_options(draft_model, env.get('USER_VLLM_DFLASH_SAMPLE_METHOD') or 'greedy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_dflash_glm_5_2_fp8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk(env, cwd, *, preset_name):
    arguments = apply_preset('mpi/moe/dflash/GLM-5.2-FP8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5', env, cwd)
    env.update({
        'VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM': env.get('VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM') or '1',
        'TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL': env.get('TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL') or 'A2',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE') or '1',
        'TORCH_XCPU_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_IMPL': env.get('TORCH_XCPU_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_IMPL') or 'A2',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE') or '1',
        'TORCH_XCPU_FUSED_MLA_ADD_NORM_QKVA_WK_WQ_QNORM_QB_UK_ROPE_CACHE_IMPL': env.get('TORCH_XCPU_FUSED_MLA_ADD_NORM_QKVA_WK_WQ_QNORM_QB_UK_ROPE_CACHE_IMPL') or 'A1',
    })
    if env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE', '') == '1' or env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE', '') == '1':
        env.update({'VLLM_XCPU_FUSED_MLA': '0'})
    env.update({
        'OMP_NUM_THREADS': '96',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    return arguments


def configure_sparse(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    mpi = preset_name.startswith("mpi/")
    mxfp4 = model.endswith("-MXFP4")
    dflash = "dflash2" in tokens or "dflash" in tokens
    compile_model = "compile" in tokens

    env.update(
        PD_MODE="MIXED" if mpi else "NOT_MOE",
        USER_VLLM_MAX_NUM_BATCHED_TOKENS=env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or "2048",
        VLLM_TEST_MAX_WAIT=env.get("VLLM_TEST_MAX_WAIT") or "1800",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "3600",
    )
    if compile_model or not dflash:
        env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=f"{'amd' if mxfp4 else 'ZhipuAI'}/{model}",
    )
    if mxfp4:
        env["VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16"] = "1"
    else:
        env.pop("VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16", None)
    if mpi:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
    if not dflash:
        env.pop("USER_VLLM_MP_RPC_WORKER_PER_NODE", None)
    if compile_model:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
        if dflash:
            env.pop("USER_VLLM_EAGER_OR_NOT", None)
        else:
            env["USER_VLLM_EAGER_OR_NOT"] = ""
            arguments += ("--compilation-config", '{"mode":3}')
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"

    arguments += (
        "--all2all-backend", mpi_backend(preset_name) if mpi else "all_to_all_single",
        "--kv-cache-dtype", env.get("USER_VLLM_KV_CACHE_DTYPE") or "fp8",
        "--kernel-config", '{"enable_jit_warmup":false}',
        "--tool-call-parser", "glm47", "--enable-auto-tool-choice",
        "--reasoning-parser", "glm45",
    )
    if dflash:
        arguments += glm_dflash_options(env, tokens)
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def mpi_moe_dflash_glm_5_2_int8_dummy_7_layer_lite_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk(env, cwd, *, preset_name):
    env.update({
        'USER_VLLM_MODEL': env.get('USER_VLLM_MODEL') or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-dummy-7-layer-lite',
        'USER_VLLM_DFLASH_MODEL': env.get('USER_VLLM_DFLASH_MODEL') or str(ROOT) + '/../models/ZhipuAI/GLM-5.3-DFlash2-dummy-7-layer-lite',
    })
    arguments = apply_preset('mpi/moe/dflash/GLM-5.2-INT8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk', env, cwd)
    arguments += ('--load-format', 'dummy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_dflash_glm_5_2_int8_dummy_7_layer_lite_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk(env, cwd, *, preset_name):
    env.update({
        'USER_VLLM_MODEL': env.get('USER_VLLM_MODEL') or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-dummy-7-layer-lite',
        'USER_VLLM_DFLASH_MODEL': env.get('USER_VLLM_DFLASH_MODEL') or str(ROOT) + '/../models/ZhipuAI/GLM-5.3-DFlash2-dummy-7-layer-lite',
    })
    arguments = apply_preset('mpi/moe/dflash/GLM-5.2-INT8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk', env, cwd)
    arguments += ('--load-format', 'dummy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_dflash_glm_5_2_int8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5(env, cwd, *, preset_name):
    env.update({
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'PD_MODE': 'MIXED',
        'VLLM_SHARED_EXPERT_DISABLE_TP': '0',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '3600',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    arguments = apply_defaults(env, cwd)
    env.pop('VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16', None)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_EAGER_OR_NOT': env.get('USER_VLLM_EAGER_OR_NOT', ''),
        'USER_VLLM_MODEL': requested_model or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-16x16',
    })
    env.update({
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += (
        '--kernel-config', '{"enable_jit_warmup":false}',
        '--disable-hybrid-kv-cache-manager',
        '--tool-call-parser', 'glm47',
        '--enable-auto-tool-choice',
        '--reasoning-parser', 'glm45',
    )
    draft_model = (env.get('USER_VLLM_DFLASH_MODEL') or env.get('HOME', '') + '/.cache/modelscope/models/incoai--GLM-5.3-DFlash2/snapshots/master')
    arguments += dflash_options(draft_model, env.get('USER_VLLM_DFLASH_SAMPLE_METHOD') or 'greedy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_dflash_glm_5_2_int8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk(env, cwd, *, preset_name):
    arguments = apply_preset('mpi/moe/dflash/GLM-5.2-INT8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5', env, cwd)
    env.update({
        'VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM': env.get('VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM') or '1',
        'TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL': env.get('TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL') or 'A2',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
    })
    if env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1' or env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1':
        env.update({'VLLM_XCPU_FUSED_MLA': '0'})
    env.update({
        'OMP_NUM_THREADS': '96',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    return arguments


def mpi_moe_dflash_glm_5_2_int8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5(env, cwd, *, preset_name):
    env.update({
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'PD_MODE': 'MIXED',
        'VLLM_SHARED_EXPERT_DISABLE_TP': '0',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '2048',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '3600',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    arguments = apply_defaults(env, cwd)
    env.pop('VLLM_XCPU_QUARK_MXFP4_FORCE_W4A16', None)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_EAGER_OR_NOT': env.get('USER_VLLM_EAGER_OR_NOT', ''),
        'USER_VLLM_MODEL': requested_model or str(ROOT) + '/../models/ZhipuAI/GLM-5.2-INT8-UE8M0-16x16',
    })
    env.update({
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    cpu_count = str(os.cpu_count() or 1)
    env.update({
        'OMP_NUM_THREADS': env.get('USER_OMP_NUM_THREADS') or str(int(cpu_count or 0) // (number(env, 'USER_VLLM_DATA_PARALLEL_SIZE') * number(env, 'USER_VLLM_MPC_SIZE'))),
    })
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    arguments += ('--all2all-backend', 'mpi_alltoallv_v5')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += (
        '--kernel-config', '{"enable_jit_warmup":false}',
        '--disable-hybrid-kv-cache-manager',
        '--tool-call-parser', 'glm47',
        '--enable-auto-tool-choice',
        '--reasoning-parser', 'glm45',
    )
    draft_model = (env.get('USER_VLLM_DFLASH_MODEL') or env.get('HOME', '') + '/.cache/modelscope/models/incoai--GLM-5.3-DFlash2/snapshots/master')
    arguments += dflash_options(draft_model, env.get('USER_VLLM_DFLASH_SAMPLE_METHOD') or 'greedy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_dflash_glm_5_2_int8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk(env, cwd, *, preset_name):
    arguments = apply_preset('mpi/moe/dflash/GLM-5.2-INT8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5', env, cwd)
    env.update({
        'VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM': env.get('VLLM_XCPU_COMPILE_PASS_FUSED_ADD_NORM_ROUTER_GEMM') or '1',
        'TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL': env.get('TORCH_XCPU_FUSED_ADD_NORM_ROUTER_GEMM_IMPL') or 'A2',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
        'VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8': env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8') or '1',
    })
    if env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1' or env.get('VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_INT8', '') == '1':
        env.update({'VLLM_XCPU_FUSED_MLA': '0'})
    env.update({
        'OMP_NUM_THREADS': '96',
    })
    env.pop('OMP_THREAD_LIMIT', None)
    env.update({
        'VLLM_XCPU_CPU_PARTITION': env.get('VLLM_XCPU_CPU_PARTITION') or '1',
        'KMP_BLOCKTIME': env.get('KMP_BLOCKTIME') or '1',
    })
    return arguments


def configure_serial_dummy(env, cwd, *, preset_name):
    model = preset_name.rsplit("/", 1)[-1].split("_", 1)[0]
    model_dir = "../models/ZhipuAI"
    if "-INT8-" in model:
        model = model.replace("-INT8-", "-INT8-UE8M0-")
        model_dir = f"{ROOT}/{model_dir}"
    env["PD_MODE"] = "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_EAGER_OR_NOT="--enforce-eager",
        USER_VLLM_MODEL=f"{model_dir}/{model}",
    )
    arguments += ("--all2all-backend", "all_to_all_single", "--load-format", "dummy")
    if dtype := env.get("USER_VLLM_KV_CACHE_DTYPE"):
        arguments += ("--kv-cache-dtype", dtype)
    arguments += GLM_OPTIONS
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def serial_glm_5_2_fp8_dummy_7_layer_lite_phase0_unfused_compile_tp1(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '256',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '600',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '600',
    })
    arguments = apply_defaults(env, cwd)
    env.pop('USER_VLLM_EAGER_OR_NOT', None)
    env.update({
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': str(ROOT) + '/../models/ZhipuAI/GLM-5.2-FP8-dummy-7-layer-lite',
        'USER_VLLM_DATA_PARALLEL_SIZE': '1',
        'USER_VLLM_TP_SIZE': '1',
        'USER_VLLM_PP_SIZE': '1',
        'USER_VLLM_MPC_SIZE': '1',
        'TORCHINDUCTOR_CPP_WRAPPER': '1',
    })
    env.pop('VLLM_DISABLE_TQDM_AND_MONITOR', None)
    env.update({
        'VLLM_XCPU_FUSED_MLA': '0',
        'VLLM_XCPU_FUSED_MLA_VPROJ': '0',
    })
    arguments += ('--load-format', 'dummy')
    arguments += ('--kv-cache-dtype', env.get('USER_VLLM_KV_CACHE_DTYPE') or 'fp8')
    arguments += GLM_OPTIONS
    env.update({
        'VLLM_OPTIONAL_ARGS': arguments,
        'VLLM_CACHE_ROOT': str(ROOT) + '/cache_tp1/vllm_cache',
        'TORCHINDUCTOR_CACHE_DIR': str(ROOT) + '/cache_tp1/inductor',
    })
    return arguments


def configure_mtp(env, cwd, *, preset_name):
    arguments = configure_sparse(env, cwd, preset_name=preset_name)
    count = int(preset_name.rsplit("_", 1)[-1])
    options = json.dumps({"method": "mtp", "num_speculative_tokens": count},
                         separators=(",", ":"))
    env["VLLM_OPTIONAL_ARGS"] = arguments + ("--speculative-config", options)
    return arguments


PRESETS = {
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_compile_v7': configure_afd,
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_compile_v8': configure_afd,
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_eager_v7': configure_afd,
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_eager_v8': configure_afd,
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp4_eager_fp8_kvcache': mpi_moe_glm_5_2_fp8_dummy_7_layer_lite_dp1_tp4_eager_fp8_kvcache,
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp2_tp4_ep8_eager_fp8_kvcache_alltoallv_v5': mpi_moe_glm_5_2_fp8_dummy_7_layer_lite_dp2_tp4_ep8_eager_fp8_kvcache_alltoallv_v5,
    'mpi/moe/GLM-5.2-FP8_dp1_tp1_af_ep2_compile_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-FP8_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-FP8_dp1_tp2_eager_fp8_kvcache': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp1_tp4_ep4_compile_fp8_kvcache': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp1_tp4_ep4_compile_fp8_kvcache_mk_v1': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp1_tp4_ep4_eager_fp8_kvcache': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp1_tp4_ep4_eager_fp8_kvcache_mk_v1': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp1_tp4_ep4_eager_fp8_kvcache_mk_v2': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v7': configure_afd,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v7': configure_afd,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_compile_fp8_kvcache_alltoallv_v5': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_compile_fp8_kvcache_alltoallv_v6': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_eager_fp8_kvcache_alltoallv_v5': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_eager_fp8_kvcache_alltoallv_v6': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-INT8-dummy-7-layer-lite_dp1_tp4_ep4_compile_fp8_kvcache_mk': mpi_moe_glm_5_2_int8_dummy_7_layer_lite_dp1_tp4_ep4_compile_fp8_kvcache_mk,
    'mpi/moe/GLM-5.2-INT8-dummy-7-layer-lite_dp2_tp2_ep4_eager_fp8_kvcache_alltoallv_v5': mpi_moe_glm_5_2_int8_dummy_7_layer_lite_dp2_tp2_ep4_eager_fp8_kvcache_alltoallv_v5,
    'mpi/moe/GLM-5.2-INT8-dummy-7-layer-lite_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk': mpi_moe_glm_5_2_int8_dummy_7_layer_lite_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk,
    'mpi/moe/GLM-5.2-INT8_dp1_tp4_ep4_compile_fp8_kvcache': mpi_moe_glm_5_2_int8_dp1_tp4_ep4_compile_fp8_kvcache,
    'mpi/moe/GLM-5.2-INT8_dp1_tp4_ep4_compile_fp8_kvcache_mk': mpi_moe_glm_5_2_int8_dp1_tp4_ep4_compile_fp8_kvcache_mk,
    'mpi/moe/GLM-5.2-INT8_dp1_tp4_ep4_eager_fp8_kvcache': mpi_moe_glm_5_2_int8_dp1_tp4_ep4_eager_fp8_kvcache,
    'mpi/moe/GLM-5.2-INT8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5': mpi_moe_glm_5_2_int8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5,
    'mpi/moe/GLM-5.2-INT8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk': mpi_moe_glm_5_2_int8_dp2_tp4_ep8_compile_fp8_kvcache_alltoallv_v5_mk,
    'mpi/moe/GLM-5.2-MXFP4-dummy-7-layer-lite_dp2_tp2_ep_eager_alltoallv_v6': mpi_moe_glm_5_2_mxfp4_dummy_7_layer_lite_dp2_tp2_ep_eager_alltoallv_v6,
    'mpi/moe/GLM-5.2-MXFP4_dp1_tp1_af_ep2_compile_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-MXFP4_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-MXFP4_dp1_tp2_eager_fp8_kvcache': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v7': configure_afd,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v7': configure_afd,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v8': configure_afd,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_compile_fp8_kvcache_alltoallv_v5': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_compile_fp8_kvcache_alltoallv_v6': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_eager_fp8_kvcache_alltoallv_v5': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_eager_fp8_kvcache_alltoallv_v6': configure_mpi_fp8_cache,
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp4_eager_fp8_kvcache_alltoallv_v6': configure_mpi_fp8_cache,
    'mpi/moe/dflash/GLM-5.2-FP8_dp1_tp1_af_ep2_compile_fp8_kvcache_alltoallv_v8_dflash2_5': configure_afd,
    'mpi/moe/dflash/GLM-5.2-FP8_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8_dflash2_5': configure_afd,
    'mpi/moe/dflash/GLM-5.2-FP8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5': mpi_moe_dflash_glm_5_2_fp8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5,
    'mpi/moe/dflash/GLM-5.2-FP8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk': mpi_moe_dflash_glm_5_2_fp8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-FP8_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-INT8-dummy-7-layer-lite_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk': mpi_moe_dflash_glm_5_2_int8_dummy_7_layer_lite_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk,
    'mpi/moe/dflash/GLM-5.2-INT8-dummy-7-layer-lite_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk': mpi_moe_dflash_glm_5_2_int8_dummy_7_layer_lite_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk,
    'mpi/moe/dflash/GLM-5.2-INT8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5': mpi_moe_dflash_glm_5_2_int8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5,
    'mpi/moe/dflash/GLM-5.2-INT8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk': mpi_moe_dflash_glm_5_2_int8_dp1_tp4_ep4_compile_sparse_attn_fp8_kvcache_dflash2_5_mk,
    'mpi/moe/dflash/GLM-5.2-INT8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5': mpi_moe_dflash_glm_5_2_int8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5,
    'mpi/moe/dflash/GLM-5.2-INT8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk': mpi_moe_dflash_glm_5_2_int8_dp2_tp4_ep8_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5_mk,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp1_tp1_af_ep2_compile_fp8_kvcache_alltoallv_v8_dflash2_5': configure_afd,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8_dflash2_5': configure_afd,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_compile_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash2_5_alltoallv_v6': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v5': configure_sparse,
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp2_tp2_ep_eager_sparse_attn_fp8_kvcache_dflash_5_alltoallv_v6': configure_sparse,
    'serial/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp1_eager': configure_serial_dummy,
    'serial/GLM-5.2-FP8-dummy-7-layer-lite_phase0_unfused_compile_tp1': serial_glm_5_2_fp8_dummy_7_layer_lite_phase0_unfused_compile_tp1,
    'serial/GLM-5.2-FP8_dp1_tp1_compile_sparse_attn_fp8_kvcache': configure_sparse,
    'serial/GLM-5.2-FP8_dp1_tp1_eager_sparse_attn_fp8_kvcache': configure_sparse,
    'serial/GLM-5.2-INT8-dummy-7-layer-lite_dp1_tp1_eager': configure_serial_dummy,
    'serial/GLM-5.2-MXFP4-W4A16-dummy-7-layer-lite_dp1_tp1_eager': configure_serial_dummy,
    'serial/GLM-5.2-MXFP4_dp1_tp1_compile_sparse_attn_fp8_kvcache': configure_sparse,
    'serial/GLM-5.2-MXFP4_dp1_tp1_eager_sparse_attn_fp8_kvcache': configure_sparse,
    'serial/dflash/GLM-5.2-FP8_dp1_tp1_compile_sparse_attn_fp8_kvcache_dflash2_5': configure_sparse,
    'serial/dflash/GLM-5.2-FP8_dp1_tp1_compile_sparse_attn_fp8_kvcache_dflash_5': configure_sparse,
    'serial/dflash/GLM-5.2-FP8_dp1_tp1_eager_sparse_attn_fp8_kvcache_dflash2_5': configure_sparse,
    'serial/dflash/GLM-5.2-FP8_dp1_tp1_eager_sparse_attn_fp8_kvcache_dflash_5': configure_sparse,
    'serial/dflash/GLM-5.2-MXFP4_dp1_tp1_compile_sparse_attn_fp8_kvcache_dflash2_5': configure_sparse,
    'serial/dflash/GLM-5.2-MXFP4_dp1_tp1_compile_sparse_attn_fp8_kvcache_dflash_5': configure_sparse,
    'serial/dflash/GLM-5.2-MXFP4_dp1_tp1_eager_sparse_attn_fp8_kvcache_dflash2_5': configure_sparse,
    'serial/dflash/GLM-5.2-MXFP4_dp1_tp1_eager_sparse_attn_fp8_kvcache_dflash_5': configure_sparse,
    'serial/mtp/GLM-5.2-FP8_dp1_tp1_eager_sparse_attn_fp8_kvcache_mtp_5': configure_mtp,
    'serial/mtp/GLM-5.2-MXFP4_dp1_tp1_eager_sparse_attn_fp8_kvcache_mtp_5': configure_mtp,
}
