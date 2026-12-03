"""Load configuration for standalone HTTP clients."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from config import apply_runtime_overrides, load_config


def client_env(preset=None):
    if os.environ.get("VLLM_SCRIPTS_CONFIG_RESOLVED") == "1":
        env = os.environ.copy()
        apply_runtime_overrides(env)
        return env
    return load_config(preset, resolve_aoti=False)
