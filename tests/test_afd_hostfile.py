"""Check MPI placement and the cross-node AFD test matrix."""

import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "vllm_scripts"
sys.path.insert(0, str(ROOT / "python"))

from config import load_config
from e2e.run_afd_crossnode_matrix import main as run_matrix
from preset_config import all_presets
from run_vllm_test import commands
from serving import role_for_rank, run_rank


class AfHostfileTest(unittest.TestCase):
    def test_afd_presets_fix_execution_mode_without_changing_rank_layout(self):
        presets = all_presets()
        afd = [name for name in presets if re.search(r"af_ep.*v[78]$", name)]
        self.assertTrue(afd)
        for name in afd:
            mode = re.search(r"_(eager|compile)_", name).group(1)
            opposite = "eager" if mode == "compile" else "compile"
            self.assertIn(name.replace(f"_{mode}_", f"_{opposite}_"), presets)
            with self.subTest(name=name):
                env = load_config(name, resolve_aoti=False, environ=os.environ | {
                    "USER_VLLM_EAGER_OR_NOT": "--enforce-eager" if mode == "compile" else "",
                    "VLLM_USE_V2_MODEL_RUNNER": "0",
                    "USER_VLLM_AFD_F_COMPILE": "0" if mode == "compile" else "1",
                })
                self.assertEqual(env.get("USER_VLLM_EAGER_OR_NOT", ""), "" if mode == "compile" else "--enforce-eager")
                self.assertEqual(env["USER_VLLM_AFD_F_COMPILE"], "1" if mode == "compile" else "0")
                size = int(env["USER_VLLM_DATA_PARALLEL_SIZE"]) * int(env["USER_VLLM_MPC_SIZE"]) + int(env["USER_VLLM_EP_SIZE"])
                self.assertEqual(int(env["USER_VLLM_MPI_SIZE"]), size)
                self.assertEqual(env["VLLM_USE_V2_MODEL_RUNNER"], "1")

    def test_afd_matrix_selects_presets_and_forwards_test_arguments(self):
        for mode_args, mode in (([], "eager"), (["--mode", "eager"], "eager"), (["--mode", "compile"], "compile")):
            with self.subTest(mode=mode_args), tempfile.TemporaryDirectory() as temp:
                hostfile = Path(temp) / "hosts"
                hostfile.write_text("node02 slots=6\n")
                with (patch.dict(os.environ, {"VLLM_MPI_HOSTFILE": str(hostfile)}),
                      patch.object(sys, "argv", ["matrix.py", *mode_args, "--multi-test-max-tokens", "8"]),
                      patch("e2e.run_afd_crossnode_matrix.subprocess.call", return_value=0) as launch):
                    self.assertEqual(run_matrix(), 0)
                self.assertEqual([call.kwargs["env"]["USER_VLLM_EP_SIZE"] for call in launch.call_args_list],
                                 ["2", "4", "1", "2", "2", "2"])
                for call in launch.call_args_list:
                    args = call.args[0]
                    preset = args[args.index("--preset") + 1]
                    self.assertTrue(preset.endswith(f"_{mode}_v7"))
                    self.assertIn(preset, all_presets())
                    self.assertEqual(args[-2:], ["--multi-test-max-tokens", "8"])

    def test_shared_hostfile_and_unique_cleanup_hosts(self):
        with tempfile.TemporaryDirectory() as temporary:
            hostfile = Path(temporary) / "hosts with spaces"
            hostfile.write_text("# placement\n\nnode03 slots=1 # A\nnode04 slots=1\nnode03 slots=1")
            result, hosts = commands({"VLLM_MPI_HOSTFILE": str(hostfile)}, "mpi", (1, 1, 0), 2)
            args = result[1]
            self.assertEqual(args.count("--hostfile"), 1)
            self.assertEqual(args[args.index("--hostfile") + 1], str(hostfile))
            self.assertNotIn("--host", args)
            self.assertEqual(args[args.index("-np") + 1], "2")
            self.assertEqual(args[-1], "mpmd")
            self.assertEqual(hosts, ["node03", "node04"])

    def test_bad_hostfile_fails_before_starting_head(self):
        for content in (None, "# empty\n", "-bad-host slots=1\n"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as temporary:
                hostfile = Path(temporary) / "hosts"
                if content is not None:
                    hostfile.write_text(content)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    commands({"VLLM_MPI_HOSTFILE": str(hostfile)}, "mpi", (1, 1, 0), 2)

    def test_afd_selects_moe_by_global_rank_for_unequal_topologies(self):
        for dp, mpc, ep, rank, compile_f in ((1, 1, 4, 1, "0"), (2, 2, 1, 4, "1"), (2, 2, 2, 5, "1")):
            size = dp * mpc + ep
            env = {
                "USER_VLLM_DATA_PARALLEL_SIZE": str(dp), "USER_VLLM_MPC_SIZE": str(mpc),
                "USER_VLLM_TP_SIZE": str(mpc), "USER_VLLM_PP_SIZE": "1",
                "USER_VLLM_EP_SIZE": str(ep), "USER_VLLM_MODEL": "test-model",
                "USER_VLLM_MAX_NUM_BATCHED_TOKENS": "8", "USER_VLLM_AFD_F_COMPILE": compile_f,
                "OMPI_COMM_WORLD_RANK": str(rank), "OMPI_COMM_WORLD_SIZE": str(size),
            }
            with self.subTest(dp=dp, mpc=mpc, ep=ep):
                self.assertEqual(role_for_rank(env, rank, size, True), ("F", rank - dp * mpc))
                with patch("serving.os.execvpe", side_effect=SystemExit) as execute:
                    with self.assertRaises(SystemExit):
                        run_rank(env, ROOT / "logs", True)
                cmd = execute.call_args.args[1]
                self.assertEqual(cmd[1:4], ["-m", "vllm_xcpu_plugin.af_ep.moe", "--model"])
                self.assertEqual("--compile" in cmd, compile_f == "1")


if __name__ == "__main__":
    unittest.main()
