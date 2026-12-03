"""Exercise process failure and log archiving in the Python launcher."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "vllm_scripts"
sys.path.insert(0, str(ROOT / "python"))

from run_lifecycle import Run
from serving import model_load_args


@pytest.mark.parametrize("run_code,cleanup_code,mode,category,expected", [
    (0, 0, "test", "success", 0),
    (0, 7, "test", "failed", 7),
    (9, 7, "test", "failed", 9),
    (130, 0, "test", "failed", 130),
    (143, 0, "test", "failed", 143),
    (0, 0, "none", "stopped", 0),
])
def test_archive_once_even_on_cleanup_failure(tmp_path, run_code, cleanup_code, mode, category, expected):
    (tmp_path / "previous.log").write_text("ERROR previous run\n")
    for attempt in range(2):
        run = Run(tmp_path, "regression")
        (run.path / "run_vllm_test.log").write_text("current output\n")
        assert run.errors() is None
        assert run.archive(run_code, cleanup_code, mode) == expected
        archives = list((tmp_path / category).iterdir())
        assert len(archives) == attempt + 1
        assert run.path.is_dir()
        for archive in archives:
            assert json.loads((archive / "run_result.json").read_text()) == {
                "run_exit_code": run_code, "cleanup_exit_code": cleanup_code, "exit_code": expected}
            assert (archive / "run_vllm_test.log").read_text() == "current output\n"


def test_archive_failure_preserves_original_directory(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("injected archive failure")

    monkeypatch.setattr("run_lifecycle.shutil.copytree", fail)
    run = Run(tmp_path, "test")
    assert run.archive(0, 0, "test") == 1
    result = json.loads((run.path / "run_result.json").read_text())
    assert result["exit_code"] == result["archive_exit_code"] == 1
    assert not list((tmp_path / "success").iterdir())


@pytest.mark.parametrize("options,expected", [
    ("--revision release --trust-remote-code --all2all-backend mpi_alltoallv_v7",
     ["--revision", "release", "--trust-remote-code", "--all2all-backend", "mpi_alltoallv_v7"]),
    ("--revision=abc --no-trust-remote-code", ["--revision=abc", "--no-trust-remote-code"]),
    ("--revision abc\n--trust-remote-code", ["--revision", "abc", "--trust-remote-code"]),
    ("", []),
])
def test_f_model_load_passthrough(options, expected):
    assert model_load_args({"VLLM_OPTIONAL_ARGS": options}) == expected


@pytest.mark.parametrize("external_log_dir", [False, True])
def test_mp_template_preserves_failure_and_routes_log(tmp_path, external_log_dir):
    from config import load_config

    preset = "serial/Qwen3-0.6B_dp1_tp1_eager"
    env = load_config(preset, resolve_aoti=False)
    stub = tmp_path / "vllm"
    stub.write_text(f"#!{sys.executable}\nprint('injected serve failure')\nraise SystemExit(23)\n")
    stub.chmod(0o755)
    env.update(PATH=f"{tmp_path}{os.pathsep}{env['PATH']}", VLLM_SCRIPTS_CONFIG_RESOLVED="1")
    log_dir = tmp_path / ("isolated run" if external_log_dir else "logs")
    env["VLLM_RUN_LOG_DIR"] = str(log_dir)
    result = subprocess.run([sys.executable, str(ROOT / "python/serving.py"), "mp"], env=env, capture_output=True)
    assert result.returncode == 23, result.stderr
    assert (log_dir / "vllm_serve_log.txt").read_text() == "injected serve failure\n"


def test_signal_cleanup_stops_launched_process_group(tmp_path):
    env = dict(os.environ)
    run = Run(tmp_path, "signal")
    child = run.start([sys.executable, "-c", "import time; time.sleep(60)"], env, "run_vllm_test.log")
    assert run.cleanup(env, []) == 0
    assert child.returncode == -signal.SIGTERM
