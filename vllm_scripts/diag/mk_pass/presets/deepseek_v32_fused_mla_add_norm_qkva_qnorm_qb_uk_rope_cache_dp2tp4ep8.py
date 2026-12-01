"""Diagnostic settings for the deepseek_v32_fused_mla_add_norm_qkva_qnorm_qb_uk_rope_cache_dp2tp4ep8 experiment."""

from pathlib import Path

BASE_PRESET = 'mpi/moe/GLM-5.2-FP8-dummy-7-layer-lite_dp2_tp4_ep8_eager_fp8_kvcache_alltoallv_v5'


def configure(env):
    cache = Path(__file__).resolve().parents[1] / 'cache'
    env.update(
        USER_VLLM_EAGER_OR_NOT='',
        VLLM_XCPU_FUSED_MLA='0',
        VLLM_XCPU_FUSED_MLA_VPROJ='0',
        VLLM_USE_XCPU_LINEAR='1',
        VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE='1',
        VLLM_XCPU_COMPILE_PASS_DEEPSEEK_V32_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE='1',
        TORCH_XCPU_FUSED_MLA_ADD_NORM_QKVA_QNORM_QB_UK_ROPE_CACHE_IMPL='A1',
        TORCH_XCPU_FUSED_MLA_ADD_NORM_QKVA_WK_WQ_QNORM_QB_UK_ROPE_CACHE_IMPL='A1',
        TORCH_XCPU_FUSED_MLA_QNORM_QB_UK_ROPE_CACHE_IMPL='A3',
        VLLM_CACHE_ROOT=str(cache / "vllm_cache"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )
    env["VLLM_TEST_MAX_WAIT"] = env.get("VLLM_TEST_MAX_WAIT") or "1500"
    env["VLLM_XCPU_DUMP_POST_GRAD_GRAPH"] = str(cache / "post_grad_dump/graph")
