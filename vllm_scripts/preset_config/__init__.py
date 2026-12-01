"""Built-in vLLM serving configurations."""

from functools import cache
from importlib import import_module

_FAMILIES = ('qwen', 'deepseek', 'glm', 'recent')


@cache
def all_presets():
    return {
        name: configure
        for family in _FAMILIES
        for name, configure in import_module(f".{family}", __name__).PRESETS.items()
    }


def apply_preset(name, env, cwd):
    canonical = PRESET_ALIASES.get(name, name)
    configure = all_presets().get(canonical)
    if configure is None:
        raise ValueError(f"Unknown preset: {name}")
    return configure(env, cwd, preset_name=canonical)


NAMED_PRESETS = (
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_compile_v7',
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_compile_v8',
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_eager_v7',
    'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp1_tp2_af_ep_eager_v8',
    'mpi/moe/GLM-5.2-FP8_dp1_tp1_af_ep2_compile_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-FP8_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v7',
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v7',
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-FP8_dp2_tp2_compile_fp8_kvcache_alltoallv_v5',
    'mpi/moe/GLM-5.2-MXFP4_dp1_tp1_af_ep2_compile_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-MXFP4_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v7',
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_compile_fp8_kvcache_alltoallv_v8',
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v7',
    'mpi/moe/GLM-5.2-MXFP4_dp2_tp2_af_ep2_eager_fp8_kvcache_alltoallv_v8',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_compile_v7',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_compile_v8',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_eager_v7',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp1_af_ep4_eager_v8',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_compile_v7',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_compile_v8',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_eager_v7',
    'mpi/moe/Qwen3-30B-A3B-FP8_dp1_tp2_af_ep_eager_v8',
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_compile_v7',
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_compile_v8',
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_eager_v7',
    'mpi/moe/Qwen3-30B-A3B-MXFP4A16_dp1_tp2_af_ep_eager_v8',
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_compile_v7',
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_compile_v8',
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_eager_v7',
    'mpi/moe/Qwen3-30B-A3B_dp1_tp2_af_ep_eager_v8',
    'mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2',
    'mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v6',
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_compile_v7',
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_compile_v8',
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_eager_v7',
    'mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_af_ep_eager_v8',
    'mpi/moe/dflash/GLM-5.2-MXFP4_dp1_tp1_af_ep2_eager_fp8_kvcache_alltoallv_v8_dflash2_5',
    'serial/Qwen3-0.6B_dp1_tp1_compile',
    'serial/Qwen3-0.6B_dp1_tp1_eager',
    'serial/Qwen3.5-0.8B_dp1_tp1_eager',
    'serial/Qwen3.5-4B_dp1_tp1_eager',
    'serial/Qwen3.5-4B_dp1_tp1_eager_multimodal',
    'serial/dflash/Qwen3.5-4B_dp1_tp1_eager_dflash_4',
)

PRESET_ALIASES = {
    "serial/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp2_eager_engram2":
        "mpi/moe/engram_disagg_test/DeepSeek-V4.1-Flash-dummy-8-layer-lite_dp1_tp2_eager_engram2",
    "mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v4_prefill_opt":
        "mpi/moe/Qwen3.6-35B-A3B_dp2_tp2_ep_eager_alltoallv_v4",
}
