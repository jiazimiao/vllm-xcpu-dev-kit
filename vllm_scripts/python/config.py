"""Resolve the environment shared by launchers, workers, tests, and benchmarks."""

import os
import re
import runpy
import shutil
import sys
from pathlib import Path

from cli_arguments import set_serve_options, split_options
from preset_config import all_presets, apply_preset
from preset_config.base import apply_defaults
from torch_xcpu_aoti_env import get_aoti_env

ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "32",
    "VLLM_CPU_OMP_THREADS_BIND": "nobind",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1200",
    "USER_VLLM_LOGGING_LEVEL": "DEBUG",
}

RUNTIME_OVERRIDES = {
    "PORT": "USER_VLLM_PORT",
    "DATA_PARALLEL_RPC_PORT": "USER_VLLM_DATA_PARALLEL_RPC_PORT",
    "MPI_COORD_PORT": "VLLM_MPI_COORD_PORT",
    "MP_RPC_READY_PORT_BASE": "VLLM_MP_RPC_READY_PORT_BASE",
}


def preset_name(path):
    name = str(path)
    known = all_presets()
    if name in known:
        return name
    name = name.removesuffix(".sh").removesuffix(".py")
    if "/presets/" in name:
        name = name.rsplit("/presets/", 1)[-1]
    return name.removeprefix("presets/")


def read_config(path):
    if path.suffix != ".py":
        raise ValueError(f"Python configuration required: {path}")
    module = runpy.run_path(str(path))
    configure = module.get("configure")
    if configure is not None and not callable(configure):
        raise ValueError(f"configure must be callable in {path}")
    args = module.get("SERVE_ARGS", ())
    if not isinstance(args, (tuple, list)) or not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"SERVE_ARGS must be a tuple or list of strings in {path}")
    return configure, module.get("BASE_PRESET"), tuple(args)


def apply_runtime_overrides(env):
    for suffix, key in RUNTIME_OVERRIDES.items():
        override = env.get(f"RUN_VLLM_EFFECTIVE_{suffix}")
        if override:
            env[key] = override


def load_config(preset=None, config=None, overrides=(), *, environ=None, cwd=None,
                resolve_aoti=True):
    env = dict(os.environ if environ is None else environ)
    if env.get("VLLM_SCRIPTS_CONFIG_RESOLVED") == "1" and not (preset or config or overrides):
        apply_runtime_overrides(env)
        return env

    cwd = Path.cwd() if cwd is None else Path(cwd)
    env.update(ENV_DEFAULTS)
    env["VLLM_USE_MODELSCOPE"] = env.get("VLLM_USE_MODELSCOPE") or "Auto"

    selected = preset
    if not selected and not config:
        selected = env.get("VLLM_CURRENT_PRESET") or env.get("PRESET")
    if config is None and selected and preset_name(selected) not in all_presets():
        candidate = Path(selected)
        if candidate.suffix == ".py" and candidate.is_file():
            config, selected = candidate, None
    configure, base_preset, extra_args = (
        read_config(Path(config).resolve()) if config else (None, None, ())
    )
    if selected or base_preset:
        apply_preset(preset_name(selected or base_preset), env, cwd)
    else:
        apply_defaults(env, cwd)

    options = env["VLLM_OPTIONAL_ARGS"]
    option_text = " ".join(options)
    env["VLLM_OPTIONAL_ARGS"] = option_text

    if resolve_aoti:
        env.update(get_aoti_env({}))
    before = {key: env.get(key) for key in (
        "USER_VLLM_DATA_PARALLEL_SIZE", "USER_VLLM_MPC_SIZE", "USER_VLLM_TP_SIZE",
        "USER_VLLM_PP_SIZE", "USER_VLLM_ENGRAM_SIZE", "USER_VLLM_EP_SIZE", "USER_VLLM_MPI_SIZE",
    )}
    if configure:
        configure(env)
    changed = {key for key, value in before.items() if value != env.get(key)}
    for setting in overrides:
        key, separator, value = setting.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_]\w*", key, re.ASCII):
            raise ValueError(f"Expected NAME=VALUE, got {setting!r}")
        env[key] = value
        changed.add(key)
    if env.get("VLLM_OPTIONAL_ARGS") != option_text or "VLLM_OPTIONAL_ARGS" in changed:
        options = split_options(env.get("VLLM_OPTIONAL_ARGS", ""))
    set_serve_options(env, [*options, *extra_args])
    if changed & {"USER_VLLM_TP_SIZE", "USER_VLLM_PP_SIZE"} and "USER_VLLM_MPC_SIZE" not in changed:
        env["USER_VLLM_MPC_SIZE"] = str(int(env["USER_VLLM_TP_SIZE"]) * int(env["USER_VLLM_PP_SIZE"]))
    if changed & {
        "USER_VLLM_DATA_PARALLEL_SIZE", "USER_VLLM_MPC_SIZE", "USER_VLLM_TP_SIZE",
        "USER_VLLM_PP_SIZE", "USER_VLLM_ENGRAM_SIZE", "USER_VLLM_EP_SIZE",
    } and "USER_VLLM_MPI_SIZE" not in changed and "USER_VLLM_MPI_SIZE" in env:
        ranks = int(env["USER_VLLM_DATA_PARALLEL_SIZE"]) * int(env["USER_VLLM_MPC_SIZE"])
        if env.get("VLLM_XCPU_ENABLE_AF_EP") == "1":
            ranks += int(env["USER_VLLM_EP_SIZE"])
        if env.get("VLLM_XCPU_ENABLE_ENGRAM_DISAGG") == "1":
            ranks += int(env["USER_VLLM_ENGRAM_SIZE"])
        env["USER_VLLM_MPI_SIZE"] = str(ranks)
    bin_dir = Path(sys.executable).parent
    if (bin_dir / "vllm").is_file() and shutil.which("vllm", path=env.get("PATH")) is None:
        env["PATH"] = os.pathsep.join([str(bin_dir), env.get("PATH", os.defpath)])
    apply_runtime_overrides(env)
    if env.get("VLLM_TEST_MAX_WAIT") and not env.get("VLLM_ENGINE_READY_TIMEOUT_S"):
        env["VLLM_ENGINE_READY_TIMEOUT_S"] = env["VLLM_TEST_MAX_WAIT"]
    return env
