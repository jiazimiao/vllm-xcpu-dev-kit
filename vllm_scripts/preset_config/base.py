"""Shared defaults and operations for the serving presets."""

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def number(values, name):
    return int(values.get(name) or 0)


def parallelism(dp, tp, pp, *, extra_ranks=None):
    workers = int(tp) * int(pp)
    sizes = {
        "USER_VLLM_DATA_PARALLEL_SIZE": str(dp),
        "USER_VLLM_TP_SIZE": str(tp),
        "USER_VLLM_PP_SIZE": str(pp),
        "USER_VLLM_MPC_SIZE": str(workers),
    }
    if extra_ranks is not None:
        sizes["USER_VLLM_MPI_SIZE"] = str(int(dp) * workers + int(extra_ranks))
    return sizes


def parallelism_from_name(name, *, extra_ranks=None):
    """Read the attention topology from a registered preset name."""
    basename = name.rsplit("/", 1)[-1]
    sizes = dict(re.findall(r"(?<=_)(dp|tp|pp)([1-9]\d*)(?=_|$)", basename))
    return parallelism(sizes["dp"], sizes["tp"], sizes.get("pp", "1"),
                       extra_ranks=extra_ranks)


def mpi_backend(preset_name):
    """Read the all-to-all transport version from a registered preset name."""
    version = re.search(r"(?:^|_)v([2-8])(?:_|$)", preset_name)
    return f"mpi_alltoallv_v{version[1]}"


def eagle3(values):
    return (
        '{"model":"%s","draft_tensor_parallel_size":%s,'
        '"num_speculative_tokens":%s,"method":"eagle3"}'
        % tuple(values.get("USER_VLLM_EAGLE3_" + key, "") for key in (
            "MODEL", "DRAFT_TP_SIZE", "NUM_SPECULATIVE_TOKENS"
        ))
    )


def dflash_options(model, sample_method, num_tokens=5):
    return "--speculative-config", json.dumps({
        "method": "dflash",
        "model": model,
        "num_speculative_tokens": num_tokens,
        "kv_cache_dtype": "auto",
        "draft_sample_method": sample_method,
    }, separators=(",", ":"), ensure_ascii=False)


def remove_profiler(args):
    if "--profiler-config" not in args:
        return args
    index = args.index("--profiler-config")
    return args[:index] + args[index + 2:]


def default_host(env):
    result = subprocess.run(
        ["hostname", "-I"], env=env, capture_output=True, text=True, check=True
    )
    return next(iter(result.stdout.split()), "")


def apply_defaults(env, cwd):
    defaults = {
        "USER_VLLM_MODEL": "Qwen/Qwen3-0.6B",
        "USER_VLLM_MAX_MODEL_LEN": "32768",
        "USER_VLLM_DATA_PARALLEL_SIZE": "2",
        "USER_VLLM_TP_SIZE": "2",
        "USER_VLLM_PP_SIZE": "1",
        "USER_VLLM_DATA_PARALLEL_ADDRESS": "127.0.0.1",
        "VLLM_DP_MASTER_WORKER_IP": "127.0.0.1",
        "USER_VLLM_DATA_PARALLEL_RPC_PORT": "13345",
        "USER_VLLM_PORT": "14800",
        "VLLM_CPU_KVCACHE_SPACE": "6",
        "VLLM_USE_MPI_COORD": "0",
        "ExecutorIP": "127.0.0.1",
        "USER_VLLM_MPC_SIZE": "2",
        "USER_VLLM_MP_RPC_WORKER_PER_NODE": "1",
        "VLLM_USE_CPU_SHM_DIST": "0",
        "VLLM_LOOPBACK_IP": default_host(env),
        "VLLM_USE_XCPU_LINEAR": "1",
        "VLLM_CPU_USE_MPI": "0",
        "TORCHINDUCTOR_CPP_WRAPPER": "1",
        "TORCH_MCPU_INDUCTOR_FALLBACK_BY_DEFAULT": "0",
        "VLLM_DISABLE_TQDM_AND_MONITOR": "0",
        "VLLM_USE_XCPU_TOPK_SOFTMAX": "1",
        "VLLM_USE_XCPU_TOPK_TOPP_SAMPLER": "1",
        "VLLM_XCPU_USE_FUSED_DOT_SIGMOID_MUL_ADD": "0",
        "VLLM_XCPU_USE_FUSED_FFN": "0",
        "VLLM_USE_LAYERNAME": "0",
        "TORCHINDUCTOR_CACHE_DIR": str(cwd / "torch_compile_cache_opt"),
        "VLLM_CACHE_ROOT": str(cwd / "vllm_cache"),
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "HF_HUB_OFFLINE": "1",
        "TORCHINDUCTOR_DIRECT_DISPATCH_PREFIXES": "torch_xcpu,torch_mpi_ext",
        "TORCHINDUCTOR_CPP_WRAPPER_BUILD_SEPARATE": "1",
        "AOT_INDUCTOR_COMPILE_WRAPPER_OPT_LEVEL": "O1",
        "VLLM_DISABLE_ATTN_REDUCE_SCATTER_FOR_MOE": "1",
    }
    caller_defaults = {
        "USER_VLLM_MAX_NUM_SEQS": "16",
        "USER_VLLM_DATA_PARALLEL_RPC_IP": "127.0.0.1",
        "VLLM_XCPU_RESERVE_KV_CACHE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_XCPU_FUSE_GDN_IN_PROJ_QKVZBA": "1",
        "VLLM_XCPU_ENABLE_DUMMY_RUN_FAST_PATH": "1",
        "VLLM_XCPU_GDN_COMPILE": "1",
        "TORCHINDUCTOR_MEMORY_PLANNING": "1",
        "TORCHINDUCTOR_MEMORY_POOL": "intermediates",
        "PD_MODE": "MIXED",
    }
    defaults.update({key: env.get(key) or default for key, default in caller_defaults.items()})

    mode = defaults["PD_MODE"]
    if mode not in {"PREFILL", "DECODE", "MIXED", "NOT_MOE"}:
        raise ValueError(f"Invalid PD_MODE: {mode}")
    default_tokens = "4096" if mode == "PREFILL" else "256"
    moe = mode != "NOT_MOE"
    optional = (
        "--max-num-seqs", defaults["USER_VLLM_MAX_NUM_SEQS"],
        "--use-fp64-gumbel", "--enable-prefix-caching",
        "--profiler-config",
        '{"profiler":"torch","torch_profiler_dir":"./vllm_profile",'
        '"torch_profiler_record_shapes":true,"torch_profiler_with_memory":true,'
        '"torch_profiler_with_stack":true,"torch_profiler_with_flops":true,'
        '"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":true,'
        '"torch_profiler_no_trace_file":false}',
    )
    if moe:
        optional += ("--enable-expert-parallel",)
        defaults["VLLM_ENABLE_MOE_DP_CHUNK"] = "0"

    reuse = "0" if defaults["TORCHINDUCTOR_MEMORY_PLANNING"] == "1" else "1"
    defaults.update({
        "USER_VLLM_MAX_NUM_BATCHED_TOKENS": env.get("USER_VLLM_MAX_NUM_BATCHED_TOKENS") or default_tokens,
        "VLLM_SHARED_EXPERT_DISABLE_TP": "1" if moe else "0",
        "VLLM_OPTIONAL_ARGS": optional,
        "AOTI_TORCH_ALWAYS_REUSE": env.get("AOTI_TORCH_ALWAYS_REUSE") or reuse,
    })
    env.update(defaults)
    return optional


@dataclass(frozen=True)
class Preset:
    """Settings for an experiment that needs no custom setup."""

    mode: str = "MIXED"
    defaults: dict[str, str] = field(default_factory=dict)
    initial: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    unset: tuple[str, ...] = ()
    arguments: tuple[str, ...] = ()
    topology: bool = True
    mpi: bool = False

    def __call__(self, env, cwd, *, preset_name):
        env.update(self.initial, PD_MODE=self.mode)
        env.update({key: env.get(key) or value for key, value in self.defaults.items()})
        arguments = apply_defaults(env, cwd)
        env.update(self.environment)
        if self.topology:
            env.update(parallelism_from_name(preset_name, extra_ranks=0 if self.mpi else None))
        for key in self.unset:
            env.pop(key, None)
        if self.arguments:
            arguments += self.arguments
            env["VLLM_OPTIONAL_ARGS"] = arguments
        return arguments
