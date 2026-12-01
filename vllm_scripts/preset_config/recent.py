"""Presets added to dev/0.31 after the original Python migration."""

from pathlib import Path

from .base import ROOT, apply_defaults, parallelism_from_name
from .deepseek import configure_flash
from .qwen import configure_dense


def configure_llama(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    mpi = preset_name.startswith("mpi/")
    compile_model = "compile" in suffix.split("_")
    model_id = f"LLM-Research/{model}"
    model_path = env.get("LLAMA3_2_1B_MODEL_PATH") or env.get("USER_VLLM_MODEL")
    if not model_path:
        cache = env.get("MODELSCOPE_CACHE") or env.get("HOME", "") + "/.cache/modelscope"
        candidates = (
            f"{cache}/models/{model_id.replace('/', '--')}/snapshots/master",
            f"{cache}/hub/models/{model_id}",
        )
        model_path = next((path for path in candidates if Path(path).is_dir()), model_id)

    env["PD_MODE"] = "NOT_MOE"
    if compile_model:
        env.update(
            USER_VLLM_MAX_NUM_BATCHED_TOKENS=env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or "32",
            VLLM_TEST_MAX_WAIT=env.get("VLLM_TEST_MAX_WAIT") or "1800",
            VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "3600",
        )
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=model_path,
        USER_VLLM_MAX_MODEL_LEN=env.get("USER_VLLM_MAX_MODEL_LEN") or "8192",
    )
    if compile_model:
        env.pop("USER_VLLM_EAGER_OR_NOT", None)
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    if mpi:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
    else:
        env.pop("USER_VLLM_MP_RPC_WORKER_PER_NODE", None)
        env.pop("VLLM_DISABLE_TQDM_AND_MONITOR", None)
    return arguments


def configure_kimi(env, cwd, *, preset_name):
    model, _, suffix = preset_name.rsplit("/", 1)[-1].partition("_")
    mpi = preset_name.startswith("mpi/")
    compile_model = "compile" in suffix.split("_")
    env["PD_MODE"] = "MIXED"
    if compile_model:
        env.update(
            USER_VLLM_MAX_NUM_BATCHED_TOKENS=env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or "32",
            VLLM_TEST_MAX_WAIT=env.get("VLLM_TEST_MAX_WAIT") or "1800",
            VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=env.get("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS") or "3600",
        )
    arguments = apply_defaults(env, cwd)
    env.update(
        parallelism_from_name(preset_name),
        USER_VLLM_MODEL=str(ROOT.parent / "models/moonshotai" / model),
        USER_VLLM_MAX_MODEL_LEN=env.get("USER_VLLM_MAX_MODEL_LEN") or "4096",
        VLLM_CPU_KVCACHE_SPACE="8",
        TORCH_XCPU_FP8_LINEAR_BACKEND="acc",
        TORCH_XCPU_BF16_LINEAR_BACKEND="acc",
        TORCH_XCPU_MOE_GROUPED_GEMM_BACKEND="acc",
        TORCH_XCPU_ACC_FP8_DEQUANT_BF16_LINEAR="1",
    )
    if compile_model:
        env.pop("USER_VLLM_EAGER_OR_NOT", None)
        env["TORCH_XCPU_ENABLE_CHECK"] = "0"
    else:
        env["USER_VLLM_EAGER_OR_NOT"] = "--enforce-eager"
    arguments += ("--load-format", "dummy", "--trust-remote-code", "--kv-cache-dtype", "fp8")
    if mpi:
        env.update(VLLM_USE_MPI_COORD="1", VLLM_CPU_USE_MPI="1")
        arguments += ("--all2all-backend", "mpi_alltoallv_v5")
    else:
        env.pop("USER_VLLM_MP_RPC_WORKER_PER_NODE", None)
        env.pop("VLLM_DISABLE_TQDM_AND_MONITOR", None)
    env["VLLM_OPTIONAL_ARGS"] = arguments
    return arguments


def mpi_moe_qwen3_30b_a3b_fp8_dp2_pp2_tp2_ep_eager_alltoallv_v5(env, cwd, *, preset_name):
    env.update({'PD_MODE': 'MIXED'})
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    arguments = apply_defaults(env, cwd)
    env.update({'USER_VLLM_EAGER_OR_NOT': '--enforce-eager'})
    modelscope_cache = (env.get('MODELSCOPE_CACHE') or env.get('HOME', '') + '/.cache/modelscope')
    if (env.get('QWEN3_30B_A3B_FP8_MODEL_PATH') or ''):
        env.update({'USER_VLLM_MODEL': env.get('QWEN3_30B_A3B_FP8_MODEL_PATH', '')})
    elif requested_model:
        env.update({'USER_VLLM_MODEL': requested_model})
    elif Path(modelscope_cache + '/hub/models/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8').is_dir():
        env.update({
            'USER_VLLM_MODEL': modelscope_cache + '/hub/models/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8',
        })
    elif Path(modelscope_cache + '/models/Qwen--Qwen3-30B-A3B-Instruct-2507-FP8/snapshots/master').is_dir():
        env.update({
            'USER_VLLM_MODEL': modelscope_cache + '/models/Qwen--Qwen3-30B-A3B-Instruct-2507-FP8/snapshots/master',
        })
    else:
        env.update({'USER_VLLM_MODEL': 'Qwen/Qwen3-30B-A3B-Instruct-2507-FP8'})
    env.update({
        'USER_VLLM_MAX_MODEL_LEN': env.get('USER_VLLM_MAX_MODEL_LEN') or '4096',
        **parallelism_from_name(preset_name),
        'OMP_NUM_THREADS': '32',
        'VLLM_CPU_KVCACHE_SPACE': '8',
        'VLLM_USE_MPI_COORD': '1',
        'VLLM_CPU_USE_MPI': '1',
    })
    arguments += ('--all2all-backend', 'mpi_alltoallv_v5')
    env.update({'VLLM_OPTIONAL_ARGS': arguments})
    return arguments


def serial_qwen3_asr_0_6b_dp1_tp1_eager_multimodal(env, cwd, *, preset_name):
    env.update({'PD_MODE': 'NOT_MOE'})
    requested_model = (env.get('USER_VLLM_MODEL') or '')
    arguments = apply_defaults(env, cwd)
    env.update({'USER_VLLM_EAGER_OR_NOT': '--enforce-eager'})
    modelscope_cache = (env.get('MODELSCOPE_CACHE') or env.get('HOME', '') + '/.cache/modelscope')
    if (env.get('QWEN3_ASR_0_6B_MODEL_PATH') or ''):
        env.update({'USER_VLLM_MODEL': env.get('QWEN3_ASR_0_6B_MODEL_PATH', '')})
    elif requested_model:
        env.update({'USER_VLLM_MODEL': requested_model})
    elif Path(modelscope_cache + '/models/Qwen--Qwen3-ASR-0.6B/snapshots/master').is_dir():
        env.update({
            'USER_VLLM_MODEL': modelscope_cache + '/models/Qwen--Qwen3-ASR-0.6B/snapshots/master',
        })
    elif Path(modelscope_cache + '/hub/models/Qwen/Qwen3-ASR-0.6B').is_dir():
        env.update({
            'USER_VLLM_MODEL': modelscope_cache + '/hub/models/Qwen/Qwen3-ASR-0.6B',
        })
    else:
        env.update({'USER_VLLM_MODEL': 'Qwen/Qwen3-ASR-0.6B'})
    env.update({
        'USER_VLLM_MAX_MODEL_LEN': env.get('USER_VLLM_MAX_MODEL_LEN') or '8192',
        **parallelism_from_name(preset_name),
    })
    env.pop('USER_VLLM_MP_RPC_WORKER_PER_NODE', None)
    env.pop('VLLM_DISABLE_TQDM_AND_MONITOR', None)
    return arguments


PRESETS = {
    'mpi/dense/Llama-3.2-1B-Instruct_dp1_tp2_eager': configure_llama,
    'mpi/dense/Qwen3-0.6B_dp2_pp2_tp2_compile': configure_dense,
    'mpi/dense/Qwen3-0.6B_dp2_pp2_tp2_eager': configure_dense,
    'mpi/moe/DeepSeek-V4.1-Flash-INT8-dummy-8-layer-lite_dp2_tp2_ep_compile_alltoallv_v5_engram_parallel': configure_flash,
    'mpi/moe/DeepSeek-V4.1-Flash-INT8_dp2_tp2_ep_compile_alltoallv_v5': configure_flash,
    'mpi/moe/DeepSeek-V4.1-Flash-INT8_dp2_tp2_ep_compile_alltoallv_v5_engram_parallel': configure_flash,
    'mpi/moe/DeepSeek-V4.1-Flash-INT8_dp2_tp2_ep_eager_alltoallv_v5_engram_parallel': configure_flash,
    'mpi/moe/Kimi-K2-Instruct-dummy-3-layer_dp2_tp2_ep_acc_dequant_bf16_eager': configure_kimi,
    'mpi/moe/Qwen3-30B-A3B-FP8_dp2_pp2_tp2_ep_eager_alltoallv_v5': mpi_moe_qwen3_30b_a3b_fp8_dp2_pp2_tp2_ep_eager_alltoallv_v5,
    'mpi/moe/dspark/DeepSeek-V4.1-Flash-INT8_dp2_tp2_ep_compile_alltoallv_v5_dspark_5': configure_flash,
    'serial/DeepSeek-V4.1-Flash-INT8-dummy-8-layer-lite_dp1_tp1_compile': configure_flash,
    'serial/DeepSeek-V4.1-Flash-INT8-dummy-8-layer-lite_dp1_tp1_eager': configure_flash,
    'serial/Kimi-K2-Instruct-dummy-3-layer_dp1_tp1_acc_dequant_bf16_compile': configure_kimi,
    'serial/Kimi-K2-Instruct-dummy-3-layer_dp1_tp1_acc_dequant_bf16_eager': configure_kimi,
    'serial/Llama-3.2-1B-Instruct_dp1_tp1_compile': configure_llama,
    'serial/Llama-3.2-1B-Instruct_dp1_tp1_eager': configure_llama,
    'serial/Qwen3-ASR-0.6B_dp1_tp1_eager_multimodal': serial_qwen3_asr_0_6b_dp1_tp1_eager_multimodal,
    'serial/dspark/DeepSeek-V4.1-Flash-INT8-dummy-8-layer-lite_dp1_tp1_compile_dspark_5': configure_flash,
}
