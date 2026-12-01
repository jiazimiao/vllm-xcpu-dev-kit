"""Serving configurations for the qwen model family."""

import json
import re
from functools import partial

from .base import mpi_backend, Preset, apply_defaults, eagle3, parallelism, parallelism_from_name, remove_profiler


def isolate_dp_qwen3_0_6b_dp2_tp1_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-0.6B',
        **parallelism_from_name(preset_name),
        'USER_VLLM_MAX_MODEL_LEN': env.get('USER_VLLM_MAX_MODEL_LEN') or '8192',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '256',
        'VLLM_CPU_USE_MPI': '0',
        'VLLM_USE_MPI_COORD': '0',
    })
    return arguments


mp_qwen3_0_6b_mp_eager = Preset(
    mode='NOT_MOE',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-0.6B',
    },
    topology=True,
)


def mp_qwen3_30b_a3b_thinking_2507_eagle3_dp1_tp1_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Thinking-2507',
        'USER_VLLM_MAX_MODEL_LEN': '2048',
        **parallelism_from_name(preset_name),
        'USER_VLLM_EAGLE3_MODEL': 'nvidia/Qwen3-30B-A3B-Thinking-2507-Eagle3',
        'USER_VLLM_EAGLE3_NUM_SPECULATIVE_TOKENS': '3',
        'USER_VLLM_EAGLE3_DRAFT_TP_SIZE': '1',
    })
    eagle3_config = eagle3(env)
    env.update({
        'VLLM_OPTIONAL_ARGS': env['VLLM_OPTIONAL_ARGS'] + ('--speculative-config', eagle3_config),
    })
    return arguments


_configure_mp_qwen3_a3b_eager = Preset(
    mode='NOT_MOE',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
        'USER_VLLM_MAX_MODEL_LEN': '2048',
    },
    topology=True,
)


def configure_dense(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    compile_model = "compile" in tokens
    mpi = preset_name.startswith("mpi/")
    env["PD_MODE"] = "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=f"Qwen/{model}",
        USER_VLLM_EAGER_OR_NOT="" if compile_model else "--enforce-eager",
    )
    if compile_model:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    if mpi:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
    if "pp2" in tokens:
        env["OMP_NUM_THREADS"] = "32"
    if model != "Qwen3-0.6B":
        env["VLLM_XCPU_GDN_DECODE_ONLY_COMPILE"] = "1"
        arguments += ("--reasoning-parser", "qwen3", "--language-model-only")
        env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


mpi_dense_qwen3_5_0_8b_dp1_tp2_eager_multimodal = Preset(
    mode='NOT_MOE',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3.5-0.8B',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    },
    topology=True,
    arguments=(
        '--mm-processor-kwargs', '{"max_pixels":589824}',
        '--reasoning-parser', 'qwen3',
    ),
)


mpi_dense_qwen3_5_4b_dp1_tp2_eager_multimodal = Preset(
    mode='NOT_MOE',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3.5-4B',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    },
    topology=True,
    arguments=(
        '--mm-processor-kwargs', '{"max_pixels":589824}',
        '--reasoning-parser', 'qwen3',
    ),
)


def mpi_dense_dflash_pd_tp4_agent_qwen3_8_27b_fp8_dp1_tp4_compile_dflash2_5_decode(env, cwd, *, preset_name):
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    requested_max_len = (env.get('USER_VLLM_MAX_MODEL_LEN') or '')
    kv_space_gb = (env.get('USER_VLLM_KVCACHE_SPACE_GB') or '18')
    block_size = (env.get('USER_VLLM_BLOCK_SIZE') or '128')
    if int(kv_space_gb) >= int('18'):
        default_max_len = '215040'
        default_decode_seqs = '16'
    elif int(kv_space_gb) == int('17'):
        default_max_len = '204800'
        default_decode_seqs = '14'
    else:
        default_max_len = '196608'
        default_decode_seqs = '12'
    if requested_max_len:
        default_max_len = requested_max_len
    env.update({
        'PD_MODE': 'NOT_MOE',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_DECODE_MAX_NUM_BATCHED_TOKENS') or '1024',
        'USER_VLLM_MAX_NUM_SEQS': env.get('USER_VLLM_DECODE_MAX_NUM_SEQS') or default_decode_seqs,
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '1800',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '1800',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_MODEL': requested_model or 'Qwen/Qwen3.8-27B-FP8',
        'USER_VLLM_MAX_MODEL_LEN': default_max_len,
        'VLLM_CPU_KVCACHE_SPACE': kv_space_gb,
    })
    env.update({
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'TORCH_XCPU_ENABLE_CHECK': '0',
    })
    if (env.get('USER_VLLM_ENABLE_PROFILER') or '0') != '1':
        arguments = remove_profiler(arguments)
    arguments += (
        '--skip-mm-profiling',
        '--reasoning-parser', 'qwen3',
        '--language-model-only',
        '--block-size', block_size,
    )
    if (env.get('USER_VLLM_PREFIX_MATCH_UNIT') or ''):
        arguments += ('--prefix-match-unit', env.get('USER_VLLM_PREFIX_MATCH_UNIT', ''))
    if (env.get('USER_VLLM_PREFIX_CACHE_RETENTION_INTERVAL') or ''):
        arguments += (
            '--prefix-cache-retention-interval',
            env.get('USER_VLLM_PREFIX_CACHE_RETENTION_INTERVAL', ''),
        )
    arguments += (
        '--speculative-config',
        '{"model":"z-lab/Qwen3.8-27B-DFlash2","num_speculative_tokens":5,"method":"dflash"}',
    )
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_dense_dflash_pd_tp4_agent_qwen3_8_27b_fp8_dp1_tp4_compile_dflash2_5_prefill(env, cwd, *, preset_name):
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    requested_max_len = (env.get('USER_VLLM_MAX_MODEL_LEN') or '')
    kv_space_gb = (env.get('USER_VLLM_KVCACHE_SPACE_GB') or '18')
    block_size = (env.get('USER_VLLM_BLOCK_SIZE') or '128')
    if requested_max_len:
        default_max_len = requested_max_len
    elif int(kv_space_gb) >= int('18'):
        default_max_len = '215040'
    elif int(kv_space_gb) == int('17'):
        default_max_len = '204800'
    else:
        default_max_len = '196608'
    env.update({
        'PD_MODE': 'NOT_MOE',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_PREFILL_MAX_NUM_BATCHED_TOKENS') or '6144',
        'USER_VLLM_MAX_NUM_SEQS': env.get('USER_VLLM_PREFILL_MAX_NUM_SEQS') or '8',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '1800',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '1800',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_MODEL': requested_model or 'Qwen/Qwen3.8-27B-FP8',
        'USER_VLLM_MAX_MODEL_LEN': default_max_len,
        'VLLM_CPU_KVCACHE_SPACE': kv_space_gb,
    })
    env.update({
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'TORCH_XCPU_ENABLE_CHECK': '0',
    })
    if (env.get('USER_VLLM_ENABLE_PROFILER') or '0') != '1':
        arguments = remove_profiler(arguments)
    arguments += (
        '--skip-mm-profiling',
        '--reasoning-parser', 'qwen3',
        '--language-model-only',
        '--block-size', block_size,
    )
    if (env.get('USER_VLLM_PREFIX_MATCH_UNIT') or ''):
        arguments += ('--prefix-match-unit', env.get('USER_VLLM_PREFIX_MATCH_UNIT', ''))
    if (env.get('USER_VLLM_PREFIX_CACHE_RETENTION_INTERVAL') or ''):
        arguments += (
            '--prefix-cache-retention-interval',
            env.get('USER_VLLM_PREFIX_CACHE_RETENTION_INTERVAL', ''),
        )
    arguments += (
        '--speculative-config',
        '{"model":"z-lab/Qwen3.8-27B-DFlash2","num_speculative_tokens":5,"method":"dflash","prefill_context_kv_only":true}',
    )
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def configure_mtp(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    mpi = preset_name.startswith("mpi/")
    moe = model == "Qwen3.6-35B-A3B"
    env["PD_MODE"] = "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    env.update(parallelism_from_name(preset_name), USER_VLLM_MODEL=f"Qwen/{model}")
    if "compile" in tokens:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if mpi:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
    elif not moe:
        env.pop("VLLM_DISABLE_TQDM_AND_MONITOR", None)
    if moe:
        arguments += ("--all2all-backend", "all_to_all_single")
    count = int(tokens[-1]) if tokens[-1] != "mtp" else 1
    options = {"method": "mtp", "num_speculative_tokens": count}
    arguments += (
        "--reasoning-parser", "qwen3", "--language-model-only",
        "--speculative-config", json.dumps(options, separators=(",", ":")),
    )
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


mpi_moe_qwen3_30b_a3b_fp8_dummy_dp2_tp2_ep_eager_alltoallv_v5_eplb = Preset(
    mode='MIXED',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': '../models/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8-dummy-2-layer',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    },
    topology=True,
    arguments=(
        '--all2all-backend', 'mpi_alltoallv_v5',
        '--load-format', 'dummy',
        '--enable-eplb',
        '--eplb-config.use_async', 'false',
        '--eplb-config.communicator', 'mpi',
        '--eplb-config.num_redundant_experts', '4',
        '--eplb-config.window_size', '8',
        '--eplb-config.step_interval', '10',
        '--eplb-config.log_balancedness', 'true',
        '--eplb-config.log_balancedness_interval', '5',
    ),
)


AFD_MODELS = {
    "Qwen3-30B-A3B": ("QWEN3_30B_A3B_BF16_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507"),
    "Qwen3-30B-A3B-FP8": ("QWEN3_30B_A3B_FP8_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"),
    "Qwen3-30B-A3B-MXFP4A16": ("QWEN3_30B_A3B_MXFP4_MODEL_PATH", "nm-testing/Qwen3-30B-A3B-MXFP4A16"),
    "Qwen3.6-35B-A3B": ("QWEN3_6_35B_A3B_BF16_MODEL_PATH", "Qwen/Qwen3.6-35B-A3B"),
}


def configure_afd(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    compile_model = "compile" in suffix.split("_")
    ranks = re.search(r"_af_ep(\d*)(?:_|$)", suffix)[1]
    ep_size = env.get("USER_VLLM_EP_SIZE") or ranks or "2"
    model_override, default_model = AFD_MODELS[model]
    env["PD_MODE"] = "MIXED"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name, extra_ranks=ep_size),
        USER_VLLM_MODEL=env.get(model_override) or default_model,
        USER_VLLM_EAGER_OR_NOT="" if compile_model else "--enforce-eager",
        USER_VLLM_AFD_F_COMPILE="1" if compile_model else "0",
        VLLM_USE_MPI_COORD="1",
        VLLM_CPU_USE_MPI="1",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_XCPU_ENABLE_AF_EP="1",
        USER_VLLM_EP_SIZE=ep_size,
    )
    if compile_model:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    arguments += ("--all2all-backend", mpi_backend(preset_name))
    if model == "Qwen3.6-35B-A3B":
        env["VLLM_XCPU_GDN_DECODE_ONLY_COMPILE"] = "1"
        arguments += ("--reasoning-parser", "qwen3", "--language-model-only")
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


QWEN3_EP_MODELS = {
    "Qwen3-30B-A3B": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Qwen3-30B-A3B-FP8": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
    "Qwen3-30B-A3B-MXFP4A16": "nm-testing/Qwen3-30B-A3B-MXFP4A16",
}


def configure_qwen3_ep(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    prefill = "prefill" in tokens
    backend = mpi_backend(preset_name)
    env["PD_MODE"] = "PREFILL" if prefill else "MIXED"
    if prefill:
        env.update(USER_VLLM_MAX_NUM_BATCHED_TOKENS="4096", VLLM_XCPU_MOE_MAX_RECV_TOKENS="16384")
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=QWEN3_EP_MODELS[model],
        VLLM_USE_MPI_COORD="1",
        VLLM_CPU_USE_MPI="1",
    )
    if "compile" in tokens:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
        if backend == "mpi_alltoallv_v5":
            env.pop("USER_VLLM_EAGER_OR_NOT", None)
        if model.endswith(("-FP8", "-MXFP4A16")):
            env["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if chunk := re.search(r"_epchunk(\d+)$", suffix):
        env.update(USER_VLLM_MAX_NUM_BATCHED_TOKENS="256", VLLM_XCPU_MOE_EP_MAX_RECV_TOKENS_PER_RANK=chunk[1])
    arguments += ("--all2all-backend", backend)
    # Existing P/D prefill profiles inherit the default serving arguments.
    if not prefill:
        env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


mpi_moe_qwen3_30b_a3b_mxfp4a16_dp2_tp2_ep_eager_alltoallv_v5_eplb = Preset(
    mode='MIXED',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'nm-testing/Qwen3-30B-A3B-MXFP4A16',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    },
    topology=True,
    arguments=(
        '--all2all-backend', 'mpi_alltoallv_v5',
        '--enable-eplb',
        '--eplb-config.use_async', 'false',
        '--eplb-config.communicator', 'mpi',
        '--eplb-config.num_redundant_experts', '4',
        '--eplb-config.window_size', '16',
        '--eplb-config.step_interval', '20',
        '--eplb-config.log_balancedness', 'true',
        '--eplb-config.log_balancedness_interval', '10',
    ),
)


def mpi_moe_qwen3_30b_a3b_thinking_2507_eagle3_ep_compile_alltoallv_v2(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Thinking-2507',
        **parallelism('2', '2', '1'),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'mpi_alltoallv_v2')
    env.update({
        'USER_VLLM_EAGLE3_MODEL': 'nvidia/Qwen3-30B-A3B-Thinking-2507-Eagle3',
        'USER_VLLM_EAGLE3_NUM_SPECULATIVE_TOKENS': '3',
        'USER_VLLM_EAGLE3_DRAFT_TP_SIZE': '1',
    })
    eagle3_config = eagle3(env)
    env.update({
        'VLLM_OPTIONAL_ARGS': env['VLLM_OPTIONAL_ARGS'] + ('--speculative-config', eagle3_config),
    })
    return arguments


def mpi_moe_qwen3_30b_a3b_thinking_2507_eagle3_ep_eager_alltoallv_v2(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Thinking-2507',
        **parallelism('2', '2', '1'),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'mpi_alltoallv_v2')
    env.update({
        'USER_VLLM_EAGLE3_MODEL': 'nvidia/Qwen3-30B-A3B-Thinking-2507-Eagle3',
        'USER_VLLM_EAGLE3_NUM_SPECULATIVE_TOKENS': '3',
        'USER_VLLM_EAGLE3_DRAFT_TP_SIZE': '1',
    })
    eagle3_config = eagle3(env)
    env.update({
        'VLLM_OPTIONAL_ARGS': env['VLLM_OPTIONAL_ARGS'] + ('--speculative-config', eagle3_config),
    })
    return arguments


def mpi_moe_qwen3_30b_a3b_dp1_tp2_compile(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
        'USER_VLLM_MAX_MODEL_LEN': '2048',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    return arguments


def mpi_moe_qwen3_30b_a3b_dp1_tp2_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
        'USER_VLLM_MAX_MODEL_LEN': '2048',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    return arguments


def mpi_moe_qwen3_30b_a3b_dp2_tp1_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    return arguments


def _configure_qwen3_coder_a35b_instruct_dummy_layer_ep_eager_alltoallv_v2(model):
    return Preset(
        mode='MIXED',
        environment={
            'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
            'USER_VLLM_MODEL': model,
            'VLLM_USE_MPI_COORD': '1',
            'VLLM_CPU_USE_MPI': '1',
        },
        topology=True,
        arguments=(
            '--all2all-backend', 'mpi_alltoallv_v2',
            '--load-format', 'dummy',
        ),
    )


def _configure_qwen3_a3b_fp8_eager(env, cwd, *, model, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': model,
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    env.update({
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    })
    arguments += ('--reasoning-parser', 'qwen3', '--language-model-only')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def _configure_qwen3_a3b_fp8_ep_eager_ag_rs(model):
    return Preset(
        mode='MIXED',
        environment={
            'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
            'USER_VLLM_MODEL': model,
            'VLLM_USE_MPI_COORD': '1',
            'VLLM_CPU_USE_MPI': '1',
        },
        topology=True,
        arguments=(
            '--all2all-backend', 'allgather_reducescatter',
            '--reasoning-parser', 'qwen3',
            '--language-model-only',
        ),
    )


def configure_qwen36_ep(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    backend = mpi_backend(preset_name)
    env["PD_MODE"] = "MIXED"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=f"Qwen/{model}",
        VLLM_USE_MPI_COORD="1",
        VLLM_CPU_USE_MPI="1",
        VLLM_XCPU_GDN_DECODE_ONLY_COMPILE="1",
    )
    if "compile" in suffix.split("_"):
        # The BF16 v5/v6 compile profiles allow an explicit check override.
        if not model.endswith("-FP8") and backend in {"mpi_alltoallv_v5", "mpi_alltoallv_v6"}:
            env["TORCH_XCPU_ENABLE_CHECK"] = env.get("TORCH_XCPU_ENABLE_CHECK") or "0"
        else:
            env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    arguments += ("--all2all-backend", backend, "--reasoning-parser", "qwen3", "--language-model-only")
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


mpi_moe_qwen3_6_35b_a3b_fp8_dp2_tp2_ep_eager_alltoallv_v5_eplb = Preset(
    mode='MIXED',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3.6-35B-A3B-FP8',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    },
    topology=True,
    arguments=(
        '--all2all-backend', 'mpi_alltoallv_v5',
        '--reasoning-parser', 'qwen3',
        '--language-model-only',
        '--enable-eplb',
        '--eplb-config.use_async', 'false',
        '--eplb-config.communicator', 'mpi',
        '--eplb-config.num_redundant_experts', '4',
        '--eplb-config.window_size', '16',
        '--eplb-config.step_interval', '20',
        '--eplb-config.log_balancedness', 'true',
        '--eplb-config.log_balancedness_interval', '10',
    ),
)


mpi_moe_qwen3_6_35b_a3b_fp8_dp2_tp2_ep_eager_alltoallv_v6_eplb_gloo = Preset(
    mode='MIXED',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3.6-35B-A3B-FP8',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    },
    topology=True,
    arguments=(
        '--all2all-backend', 'mpi_alltoallv_v6',
        '--reasoning-parser', 'qwen3',
        '--language-model-only',
        '--enable-eplb',
        '--eplb-config.use_async', 'false',
        '--eplb-config.communicator', 'torch_gloo',
        '--eplb-config.num_redundant_experts', '4',
        '--eplb-config.window_size', '16',
        '--eplb-config.step_interval', '20',
        '--eplb-config.log_balancedness', 'true',
        '--eplb-config.log_balancedness_interval', '10',
    ),
)


def mpi_moe_qwen3_6_35b_a3b_dummy_dp1_tp2_compile(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': '../models/Qwen/Qwen3.6-35B-A3B-dummy-8-layer',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    env.update({
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    })
    arguments += ('--load-format', 'dummy', '--reasoning-parser', 'qwen3', '--language-model-only')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_qwen3_6_35b_a3b_dummy_dp1_tp2_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': '../models/Qwen/Qwen3.6-35B-A3B-dummy-8-layer',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    env.update({
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    })
    arguments += ('--load-format', 'dummy', '--reasoning-parser', 'qwen3', '--language-model-only')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_qwen3_6_35b_a3b_compile(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': 'Qwen/Qwen3.6-35B-A3B',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'all_to_all_single')
    env.update({
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    })
    arguments += ('--reasoning-parser', 'qwen3', '--language-model-only')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def mpi_moe_qwen3_6_35b_a3b_dp2_tp2_ep_compile_alltoallv_v5_eplb(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'MIXED',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': env.get('TORCH_XCPU_ENABLE_CHECK') or '0',
        'USER_VLLM_MODEL': 'Qwen/Qwen3.6-35B-A3B',
        **parallelism_from_name(preset_name),
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
        'VLLM_XCPU_GDN_DECODE_ONLY_COMPILE': '1',
    })
    arguments += (
        '--all2all-backend', 'mpi_alltoallv_v5',
        '--reasoning-parser', 'qwen3',
        '--language-model-only',
        '--enable-eplb',
        '--eplb-config.use_async', 'false',
        '--eplb-config.communicator', 'mpi',
        '--eplb-config.num_redundant_experts', '4',
        '--eplb-config.window_size', '16',
        '--eplb-config.step_interval', '20',
        '--eplb-config.log_balancedness', 'true',
        '--eplb-config.log_balancedness_interval', '10',
    )
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def _configure_qwen3_fp8_eager(model):
    return Preset(
        mode='NOT_MOE',
        environment={
            'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
            'USER_VLLM_MODEL': model,
        },
        unset=('VLLM_DISABLE_TQDM_AND_MONITOR',),
        topology=True,
    )


serial_qwen3_0_6b_dummy_dp1_tp1_eager = Preset(
    mode='NOT_MOE',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-0.6B',
    },
    unset=('VLLM_DISABLE_TQDM_AND_MONITOR',),
    topology=True,
    arguments=(
        '--load-format', 'dummy',
    ),
)


def serial_qwen3_0_6b_dp1_tp1_compile(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
        'USER_VLLM_MAX_NUM_BATCHED_TOKENS': env.get('USER_VLLM_MAX_NUM_BATCHED_TOKENS') or '32',
        'VLLM_TEST_MAX_WAIT': env.get('VLLM_TEST_MAX_WAIT') or '1800',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': env.get('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS') or '3600',
    })
    arguments = apply_defaults(env, cwd)
    env.pop('USER_VLLM_EAGER_OR_NOT', None)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-0.6B',
        **parallelism_from_name(preset_name),
    })
    env.pop('USER_VLLM_MP_RPC_WORKER_PER_NODE', None)
    env.pop('VLLM_DISABLE_TQDM_AND_MONITOR', None)
    env.update({
        'TORCHINDUCTOR_CPP_WRAPPER': '1',
    })
    return arguments


serial_qwen3_0_6b_dp1_tp1_eager = Preset(
    mode='NOT_MOE',
    environment={
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-0.6B',
    },
    unset=('USER_VLLM_MP_RPC_WORKER_PER_NODE', 'VLLM_DISABLE_TQDM_AND_MONITOR'),
    topology=True,
)


def serial_qwen3_0_6b_dp1_tp1_eager_sleep(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': 'Qwen/Qwen3-0.6B',
        **parallelism_from_name(preset_name),
    })
    env.pop('USER_VLLM_MP_RPC_WORKER_PER_NODE', None)
    env.pop('VLLM_DISABLE_TQDM_AND_MONITOR', None)
    env.update({
        'VLLM_SERVER_DEV_MODE': '1',
    })
    arguments += ('--enable-sleep-mode',)
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def serial_qwen3_30b_a3b_fp8_dummy_dp1_tp1_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': '../models/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8-dummy-2-layer',
        **parallelism_from_name(preset_name),
    })
    arguments += ('--all2all-backend', 'all_to_all_single', '--load-format', 'dummy')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def _configure_qwen3_a3b_fp8_compile(model):
    return Preset(
        mode='NOT_MOE',
        environment={
            'TORCH_XCPU_ENABLE_CHECK': '0',
            'USER_VLLM_MODEL': model,
        },
        unset=('VLLM_DISABLE_TQDM_AND_MONITOR',),
        topology=True,
    )


def serial_qwen3_30b_a3b_mxfp4a16_dummy_dp1_tp1_compile(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'TORCH_XCPU_ENABLE_CHECK': '0',
        'USER_VLLM_MODEL': '../models/nm-testing/Qwen3-30B-A3B-MXFP4A16-dummy-2-layer',
        'USER_VLLM_DATA_PARALLEL_SIZE': '1',
        'USER_VLLM_TP_SIZE': '1',
        'USER_VLLM_PP_SIZE': '1',
        'USER_VLLM_MPC_SIZE': '1',
    })
    arguments += ('--load-format', 'dummy')
    return arguments


def serial_qwen3_30b_a3b_mxfp4a16_dummy_dp1_tp1_eager(env, cwd, *, preset_name):
    env.update({
        'PD_MODE': 'NOT_MOE',
    })
    arguments = apply_defaults(env, cwd)
    env.update({
        'USER_VLLM_EAGER_OR_NOT': '--enforce-eager',
        'USER_VLLM_MODEL': '../models/nm-testing/Qwen3-30B-A3B-MXFP4A16-dummy-2-layer',
        'USER_VLLM_DATA_PARALLEL_SIZE': '1',
        'USER_VLLM_TP_SIZE': '1',
        'USER_VLLM_PP_SIZE': '1',
        'USER_VLLM_MPC_SIZE': '1',
    })
    arguments += ('--load-format', 'dummy')
    return arguments


def configure_serial_dense(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    tokens = suffix.split("_")
    multimodal = "multimodal" in tokens
    env["PD_MODE"] = "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    env.update(parallelism_from_name(preset_name), USER_VLLM_MODEL=f"Qwen/{model}")
    env.pop("VLLM_DISABLE_TQDM_AND_MONITOR", None)
    if model == "Qwen3.5-0.8B" and not multimodal:
        env.pop("USER_VLLM_MP_RPC_WORKER_PER_NODE", None)
        if "compile" in tokens:
            env["USER_VLLM_EAGER_OR_NOT"] = ""
    else:
        env["VLLM_XCPU_GDN_DECODE_ONLY_COMPILE"] = "1"
    if "compile" in tokens:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if multimodal:
        arguments += ("--mm-processor-kwargs", '{"max_pixels":589824}', "--reasoning-parser", "qwen3")
    else:
        arguments += ("--reasoning-parser", "qwen3", "--language-model-only")
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def configure_serial_qwen36_moe(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    dummy = model.endswith("-dummy")
    env["PD_MODE"] = "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=f"../models/Qwen/{model}-8-layer" if dummy else f"Qwen/{model}",
        VLLM_XCPU_GDN_DECODE_ONLY_COMPILE="1",
    )
    if dummy or suffix.endswith("_compile"):
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    if suffix.endswith("_eager"):
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if model.endswith("-FP8"):
        env["VLLM_TEST_MAX_WAIT"] = env.get("VLLM_TEST_MAX_WAIT") or "600"
    arguments += ("--all2all-backend", "all_to_all_single")
    if dummy:
        arguments += ("--load-format", "dummy")
    else:
        arguments += ("--reasoning-parser", "qwen3", "--language-model-only")
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


DFLASH_MODELS = {
    "Qwen3.5-0.8B": "Moonlight556/Qwen3.5-0.8B-DFlash",
    "Qwen3.5-4B": "z-lab/Qwen3.5-4B-DFlash",
    "Qwen3.6-27B": "z-lab/Qwen3.6-27B-DFlash",
    "Qwen3.6-35B-A3B": "z-lab/Qwen3.6-35B-A3B-DFlash",
    "Qwen3.8-27B": "z-lab/Qwen3.8-27B-DFlash2",
}


def configure_dflash(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    mpi = preset_name.startswith("mpi/")
    compile_model = "compile" in suffix.split("_")
    if mpi and compile_model and "dflash2" in suffix.split("_"):
        env["VLLM_TEST_MAX_WAIT"] = env.get("VLLM_TEST_MAX_WAIT") or "1800"
        env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "1800"
    env["PD_MODE"] = "NOT_MOE"
    arguments = apply_defaults(env, cwd)
    # The original BF16 DFlash2 compile profile uses TP1 despite its TP2 label.
    sizes = (parallelism(1, 1, 1) if mpi and compile_model and model == "Qwen3.8-27B"
             else parallelism_from_name(preset_name))
    env.update(sizes, USER_VLLM_MODEL=f"Qwen/{model}")
    if mpi:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
    if compile_model:
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if model == "Qwen3.6-35B-A3B":
        arguments += ("--all2all-backend", "all_to_all_single")
    elif not mpi:
        env.pop("VLLM_DISABLE_TQDM_AND_MONITOR", None)

    speculative = {
        "model": DFLASH_MODELS[model.removesuffix("-FP8")],
        "num_speculative_tokens": int(suffix.rsplit("_", 1)[-1]),
        "method": "dflash",
    }
    arguments += (
        "--reasoning-parser", "qwen3", "--language-model-only",
        "--speculative-config", json.dumps(speculative, separators=(",", ":")),
    )
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


PRESETS = {
    'isolate_dp/Qwen3-0.6B_dp2_tp1_eager': isolate_dp_qwen3_0_6b_dp2_tp1_eager,
    'mp/Qwen3-0.6B_dp1_tp2_mp_eager': mp_qwen3_0_6b_mp_eager,
    'mp/Qwen3-0.6B_dp2_tp2_mp_eager': mp_qwen3_0_6b_mp_eager,
    'mp/Qwen3-30B-A3B-Thinking-2507-Eagle3_dp1_tp1_eager': mp_qwen3_30b_a3b_thinking_2507_eagle3_dp1_tp1_eager,
    'mp/Qwen3-30B-A3B_dp1_tp1_eager': _configure_mp_qwen3_a3b_eager,
    'mp/Qwen3-30B-A3B_dp1_tp2_eager': _configure_mp_qwen3_a3b_eager,
    'mp/Qwen3-30B-A3B_dp2_tp2_eager': _configure_mp_qwen3_a3b_eager,
    'mp/Qwen3.5-0.8B_dp1_tp2_mp_eager': configure_dense,
    'mp/Qwen3.5-4B_dp1_tp2_mp_eager': configure_dense,
    'mpi/dense/Qwen3-0.6B_dp2_tp2_compile': configure_dense,
    'mpi/dense/Qwen3-0.6B_dp2_tp2_eager': configure_dense,
    'mpi/dense/Qwen3.5-0.8B_dp1_tp1_eager': configure_dense,
    'mpi/dense/Qwen3.5-0.8B_dp1_tp2_compile': configure_dense,
    'mpi/dense/Qwen3.5-0.8B_dp1_tp2_eager': configure_dense,
    'mpi/dense/Qwen3.5-0.8B_dp1_tp2_eager_multimodal': mpi_dense_qwen3_5_0_8b_dp1_tp2_eager_multimodal,
    'mpi/dense/Qwen3.5-0.8B_dp1_tp4_eager': configure_dense,
    'mpi/dense/Qwen3.5-4B_dp1_tp2_eager': configure_dense,
    'mpi/dense/Qwen3.5-4B_dp1_tp2_eager_multimodal': mpi_dense_qwen3_5_4b_dp1_tp2_eager_multimodal,
    'mpi/dense/Qwen3.6-27B_dp1_tp2_compile': configure_dense,
    'mpi/dense/Qwen3.6-27B_dp1_tp2_eager': configure_dense,
    'mpi/dense/Qwen3.6-27B_dp1_tp4_compile': configure_dense,
    'mpi/dense/Qwen3.6-27B_dp1_tp4_eager': configure_dense,
    'mpi/dense/Qwen3.8-27B-FP8_dp1_tp2_compile': configure_dense,
    'mpi/dense/Qwen3.8-27B-FP8_dp1_tp2_eager': configure_dense,
    'mpi/dense/Qwen3.8-27B_dp1_tp2_compile': configure_dense,
    'mpi/dense/Qwen3.8-27B_dp1_tp2_eager': configure_dense,
    'mpi/dense/dflash/Qwen3.5-0.8B_dp1_tp2_compile_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.5-0.8B_dp1_tp2_eager_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.5-4B_dp1_tp2_compile_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.5-4B_dp1_tp2_eager_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.6-27B_dp1_tp2_compile_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.6-27B_dp1_tp2_eager_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.6-27B_dp1_tp4_compile_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.6-27B_dp1_tp4_eager_dflash_4': configure_dflash,
    'mpi/dense/dflash/Qwen3.8-27B-FP8_dp1_tp2_compile_dflash2_5': configure_dflash,
    'mpi/dense/dflash/Qwen3.8-27B-FP8_dp1_tp2_eager_dflash2_5': configure_dflash,
    'mpi/dense/dflash/Qwen3.8-27B_dp1_tp2_compile_dflash2_5': configure_dflash,
    'mpi/dense/dflash/Qwen3.8-27B_dp1_tp2_eager_dflash2_5': configure_dflash,
    'mpi/dense/dflash/pd_tp4_agent/Qwen3.8-27B-FP8_dp1_tp4_compile_dflash2_5_decode': mpi_dense_dflash_pd_tp4_agent_qwen3_8_27b_fp8_dp1_tp4_compile_dflash2_5_decode,
    'mpi/dense/dflash/pd_tp4_agent/Qwen3.8-27B-FP8_dp1_tp4_compile_dflash2_5_prefill': mpi_dense_dflash_pd_tp4_agent_qwen3_8_27b_fp8_dp1_tp4_compile_dflash2_5_prefill,
    'mpi/dense/mtp/Qwen3.5-0.8B_dp1_tp2_eager_mtp_2': configure_mtp,
    'mpi/dense/mtp/Qwen3.6-27B_dp1_tp4_compile_mtp': configure_mtp,
    'mpi/dense/mtp/Qwen3.6-27B_dp1_tp4_compile_mtp_2': configure_mtp,
    'mpi/dense/mtp/Qwen3.6-27B_dp1_tp4_eager_mtp': configure_mtp,
    'mpi/dense/mtp/Qwen3.6-27B_dp1_tp4_eager_mtp_2': configure_mtp,
    'mpi/moe/Qwen3-30B-A3B-FP8-dummy_dp2_tp2_ep_eager_alltoallv_v5_eplb': mpi_moe_qwen3_30b_a3b_fp8_dummy_dp2_tp2_ep_eager_alltoallv_v5_eplb,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_compile_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_compile_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_eager_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_eager_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_compile_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_compile_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_eager_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_eager_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp2_tp2_ep_compile_alltoallv_v2': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v2': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v5': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_compile_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_compile_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_eager_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_eager_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp2_tp2_ep_compile_alltoallv_v2': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp2_tp2_ep_eager_alltoallv_v2': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp2_tp2_ep_eager_alltoallv_v5': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp2_tp2_ep_eager_alltoallv_v5_eplb': mpi_moe_qwen3_30b_a3b_mxfp4a16_dp2_tp2_ep_eager_alltoallv_v5_eplb,
    'mpi/moe/Qwen3-30B-A3B-Thinking-2507-Eagle3_ep_compile_alltoallv_v2': mpi_moe_qwen3_30b_a3b_thinking_2507_eagle3_ep_compile_alltoallv_v2,
    'mpi/moe/Qwen3-30B-A3B-Thinking-2507-Eagle3_ep_eager_alltoallv_v2': mpi_moe_qwen3_30b_a3b_thinking_2507_eagle3_ep_eager_alltoallv_v2,
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_compile_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_compile_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_eager_v7': configure_afd,
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_eager_v8': configure_afd,
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_compile': mpi_moe_qwen3_30b_a3b_dp1_tp2_compile,
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_eager': mpi_moe_qwen3_30b_a3b_dp1_tp2_eager,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp1_eager': mpi_moe_qwen3_30b_a3b_dp2_tp1_eager,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_compile_alltoallv_v2': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_compile_alltoallv_v3': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_compile_alltoallv_v5': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_compile_alltoallv_v6': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_compile_prefill_alltoallv_v4': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v3': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v5': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v5_epchunk64': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v6': configure_qwen3_ep,
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_prefill_alltoallv_v4': configure_qwen3_ep,
    'mpi/moe/Qwen3-Coder-480B-A35B-Instruct-dummy-1-layer_dp2_tp2_ep_eager_alltoallv_v2': _configure_qwen3_coder_a35b_instruct_dummy_layer_ep_eager_alltoallv_v2(model='Qwen/Qwen3-30B-A3B-Instruct-2507'),
    'mpi/moe/Qwen3-Coder-480B-A35B-Instruct-dummy-1-layer_dp40_tp2_ep_eager_alltoallv_v2': _configure_qwen3_coder_a35b_instruct_dummy_layer_ep_eager_alltoallv_v2(model='../models/Qwen/Qwen3-Coder-480B-A35B-Instruct-dummy-1-layer'),
    'mpi/moe/Qwen3-Coder-480B-A35B-Instruct-dummy-1-layer_dp64_tp2_ep_eager_alltoallv_v2': _configure_qwen3_coder_a35b_instruct_dummy_layer_ep_eager_alltoallv_v2(model='../models/Qwen/Qwen3-Coder-480B-A35B-Instruct-dummy-1-layer'),
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp1_tp2_eager': partial(_configure_qwen3_a3b_fp8_eager, model='Qwen/Qwen3.6-35B-A3B-FP8'),
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp1_ep_eager_ag_rs': _configure_qwen3_a3b_fp8_ep_eager_ag_rs(model='Qwen/Qwen3.6-35B-A3B-FP8'),
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_compile_alltoallv_v2': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_compile_alltoallv_v6': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_ag_rs': _configure_qwen3_a3b_fp8_ep_eager_ag_rs(model='Qwen/Qwen3.6-35B-A3B-FP8'),
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v2': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v3': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v4': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v5': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v5_eplb': mpi_moe_qwen3_6_35b_a3b_fp8_dp2_tp2_ep_eager_alltoallv_v5_eplb,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v6': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v6_eplb_gloo': mpi_moe_qwen3_6_35b_a3b_fp8_dp2_tp2_ep_eager_alltoallv_v6_eplb_gloo,
    'mpi/moe/Qwen3.6-35B-A3B-dummy_dp1_tp2_compile': mpi_moe_qwen3_6_35b_a3b_dummy_dp1_tp2_compile,
    'mpi/moe/Qwen3.6-35B-A3B-dummy_dp1_tp2_eager': mpi_moe_qwen3_6_35b_a3b_dummy_dp1_tp2_eager,
    'mpi/moe/Qwen3.6-35B-A3B_dp1_tp2_compile': mpi_moe_qwen3_6_35b_a3b_compile,
    'mpi/moe/Qwen3.6-35B-A3B_dp1_tp2_eager': partial(_configure_qwen3_a3b_fp8_eager, model='Qwen/Qwen3.6-35B-A3B'),
    'mpi/moe/Qwen3.6-35B-A3B_dp1_tp4_compile': mpi_moe_qwen3_6_35b_a3b_compile,
    'mpi/moe/Qwen3.6-35B-A3B_dp1_tp4_eager': partial(_configure_qwen3_a3b_fp8_eager, model='Qwen/Qwen3.6-35B-A3B'),
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_compile_v7': configure_afd,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_compile_v8': configure_afd,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_eager_v7': configure_afd,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_eager_v8': configure_afd,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_compile_alltoallv_v2': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_compile_alltoallv_v3': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_compile_alltoallv_v4_prefill_opt': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_compile_alltoallv_v5': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_compile_alltoallv_v5_eplb': mpi_moe_qwen3_6_35b_a3b_dp2_tp2_ep_compile_alltoallv_v5_eplb,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_compile_alltoallv_v6': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_ag_rs': _configure_qwen3_a3b_fp8_ep_eager_ag_rs(model='Qwen/Qwen3.6-35B-A3B'),
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v2': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v3': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v4': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v4_prefill_opt': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v5': configure_qwen36_ep,
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v6': configure_qwen36_ep,
    'mpi/moe/dflash/Qwen3.6-35B-A3B_dp1_tp2_compile_dflash_4': configure_dflash,
    'mpi/moe/dflash/Qwen3.6-35B-A3B_dp1_tp2_eager_dflash_4': configure_dflash,
    'mpi/moe/dflash/Qwen3.6-35B-A3B_dp1_tp4_compile_dflash_4': configure_dflash,
    'mpi/moe/dflash/Qwen3.6-35B-A3B_dp1_tp4_eager_dflash_4': configure_dflash,
    'mpi/moe/mtp/Qwen3.6-35B-A3B_dp1_tp2_eager_mtp': configure_mtp,
    'mpi/moe/mtp/Qwen3.6-35B-A3B_dp1_tp2_eager_mtp_2': configure_mtp,
    'mpi/moe/mtp/Qwen3.6-35B-A3B_dp1_tp4_compile_mtp': configure_mtp,
    'mpi/moe/mtp/Qwen3.6-35B-A3B_dp1_tp4_eager_mtp': configure_mtp,
    'serial/Qwen3-0.6B-FP8_dp1_tp1_eager': _configure_qwen3_fp8_eager(model='Qwen/Qwen3-0.6B-FP8'),
    'serial/Qwen3-0.6B-dummy_dp1_tp1_eager': serial_qwen3_0_6b_dummy_dp1_tp1_eager,
    'serial/Qwen3-0.6B_dp1_tp1_compile': serial_qwen3_0_6b_dp1_tp1_compile,
    'serial/Qwen3-0.6B_dp1_tp1_eager': serial_qwen3_0_6b_dp1_tp1_eager,
    'serial/Qwen3-0.6B_dp1_tp1_eager_sleep': serial_qwen3_0_6b_dp1_tp1_eager_sleep,
    'serial/Qwen3-30B-A3B-FP8-dummy_dp1_tp1_eager': serial_qwen3_30b_a3b_fp8_dummy_dp1_tp1_eager,
    'serial/Qwen3-30B-A3B-FP8_dp1_tp1_compile': _configure_qwen3_a3b_fp8_compile(model='Qwen/Qwen3-30B-A3B-Instruct-2507-FP8'),
    'serial/Qwen3-30B-A3B-FP8_dp1_tp1_eager': _configure_qwen3_fp8_eager(model='Qwen/Qwen3-30B-A3B-Instruct-2507-FP8'),
    'serial/Qwen3-30B-A3B-MXFP4A16-dummy_dp1_tp1_compile': serial_qwen3_30b_a3b_mxfp4a16_dummy_dp1_tp1_compile,
    'serial/Qwen3-30B-A3B-MXFP4A16-dummy_dp1_tp1_eager': serial_qwen3_30b_a3b_mxfp4a16_dummy_dp1_tp1_eager,
    'serial/Qwen3-30B-A3B-MXFP4A16_dp1_tp1_compile': _configure_qwen3_a3b_fp8_compile(model='nm-testing/Qwen3-30B-A3B-MXFP4A16'),
    'serial/Qwen3-30B-A3B-MXFP4A16_dp1_tp1_eager': _configure_qwen3_fp8_eager(model='nm-testing/Qwen3-30B-A3B-MXFP4A16'),
    'serial/Qwen3-30B-A3B_dp1_tp1_compile': _configure_qwen3_a3b_fp8_compile(model='Qwen/Qwen3-30B-A3B-Instruct-2507'),
    'serial/Qwen3-30B-A3B_dp1_tp1_eager': _configure_qwen3_fp8_eager(model='Qwen/Qwen3-30B-A3B-Instruct-2507'),
    'serial/Qwen3.5-0.8B_dp1_tp1_compile': configure_serial_dense,
    'serial/Qwen3.5-0.8B_dp1_tp1_eager': configure_serial_dense,
    'serial/Qwen3.5-0.8B_dp1_tp1_eager_multimodal': configure_serial_dense,
    'serial/Qwen3.5-4B_dp1_tp1_compile': configure_serial_dense,
    'serial/Qwen3.5-4B_dp1_tp1_eager': configure_serial_dense,
    'serial/Qwen3.5-4B_dp1_tp1_eager_multimodal': configure_serial_dense,
    'serial/Qwen3.6-27B_dp1_tp1_compile': configure_serial_dense,
    'serial/Qwen3.6-27B_dp1_tp1_eager': configure_serial_dense,
    'serial/Qwen3.6-35B-A3B-FP8_dp1_tp1_eager': configure_serial_qwen36_moe,
    'serial/Qwen3.6-35B-A3B-dummy_dp1_tp1_compile': configure_serial_qwen36_moe,
    'serial/Qwen3.6-35B-A3B-dummy_dp1_tp1_eager': configure_serial_qwen36_moe,
    'serial/Qwen3.6-35B-A3B_dp1_tp1_compile': configure_serial_qwen36_moe,
    'serial/Qwen3.6-35B-A3B_dp1_tp1_eager': configure_serial_qwen36_moe,
    'serial/Qwen3.8-27B-FP8_dp1_tp1_compile': configure_serial_dense,
    'serial/Qwen3.8-27B-FP8_dp1_tp1_eager': configure_serial_dense,
    'serial/Qwen3.8-27B_dp1_tp1_compile': configure_serial_dense,
    'serial/Qwen3.8-27B_dp1_tp1_eager': configure_serial_dense,
    'serial/dflash/Qwen3.5-0.8B_dp1_tp1_compile_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.5-0.8B_dp1_tp1_eager_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.5-4B_dp1_tp1_compile_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.5-4B_dp1_tp1_eager_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.6-27B_dp1_tp1_compile_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.6-27B_dp1_tp1_eager_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.6-35B-A3B_dp1_tp1_compile_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.6-35B-A3B_dp1_tp1_eager_dflash_4': configure_dflash,
    'serial/dflash/Qwen3.8-27B-FP8_dp1_tp1_compile_dflash2_5': configure_dflash,
    'serial/dflash/Qwen3.8-27B-FP8_dp1_tp1_eager_dflash2_5': configure_dflash,
    'serial/dflash/Qwen3.8-27B_dp1_tp1_compile_dflash2_5': configure_dflash,
    'serial/dflash/Qwen3.8-27B_dp1_tp1_eager_dflash2_5': configure_dflash,
    'serial/mtp/Qwen3.5-0.8B_dp1_tp1_compile_mtp': configure_mtp,
    'serial/mtp/Qwen3.5-0.8B_dp1_tp1_eager_mtp': configure_mtp,
    'serial/mtp/Qwen3.5-0.8B_dp1_tp1_eager_mtp_2': configure_mtp,
    'serial/mtp/Qwen3.5-4B_dp1_tp1_eager_mtp': configure_mtp,
    'serial/mtp/Qwen3.5-4B_dp1_tp1_eager_mtp_2': configure_mtp,
    'serial/mtp/Qwen3.6-27B_dp1_tp1_eager_mtp': configure_mtp,
    'serial/mtp/Qwen3.6-27B_dp1_tp1_eager_mtp_2': configure_mtp,
    'serial/mtp/Qwen3.6-35B-A3B_dp1_tp1_eager_mtp': configure_mtp,
}
