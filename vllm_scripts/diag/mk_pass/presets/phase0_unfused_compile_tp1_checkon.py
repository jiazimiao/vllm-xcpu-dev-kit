"""Diagnostic settings for the phase0_unfused_compile_tp1_checkon experiment."""

from pathlib import Path

BASE_PRESET = 'serial/GLM-5.2-FP8-dummy-7-layer-lite_phase0_unfused_compile_tp1'


def configure(env):
    cache = Path(__file__).resolve().parents[1] / 'cache_tp1_checkon'
    env.update(
        TORCH_XCPU_ENABLE_CHECK='1',
        VLLM_CACHE_ROOT=str(cache / "vllm_cache"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )
