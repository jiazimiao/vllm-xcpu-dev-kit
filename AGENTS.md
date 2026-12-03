# 概述

这是一个定制版的 vllm 开发套件。包含几个独立的 git 开发仓库

包括

- vllm (vllm 推理引擎本体)
- torch_mcpu (torch mcpu backend using privateuse1)。编译方式 cd torch_mcpu && ./build.sh
- torch_xcpu (算子库，包括 .claude/.codex skills)。编译方式 cd torch_xcpu && ./build-all.sh
- torch_mpi_ext (通用通信库)
- vllm-xcpu-plugin (遵循 vllm 扩展插件体系开发的插件，用于连接 vllm 和 torch_mcpu/torch_xcpu/torch_mpi_ext，提供平台特定功能)。
- vllm-xcpu-dev-kit (本仓库，包含启动设置、测试程序、开发套件等)

出于开发和调试便利性，这个 vllm 开发套件主要在 x86 CPU 平台开发，但事实上是为其他 NPU 架构服务。主路径上的性能敏感算子应该编写在 torch_xcpu 中，NPU 算子团队会基于其 x86 实现编写和替换。

# 上游契约

插件对 vLLM 的覆盖、重绑和 adapter 都登记在上游契约清单中（`vllm-xcpu-plugin/vllm_xcpu_plugin/models/<category>/upstream.py`）。出现 `[XCPU-UPSTREAM-DRIFT]` / `KernelVersionError`、升级 vLLM、或新增/修改 patch 时，按 `vllm-xcpu-plugin/docs/UPSTREAM_CONTRACTS.md`（skill：`vllm-xcpu-plugin/.claude/skills/upstream-drift`）处理。

# CI

每个 CI YAML 的 `run` 只写一条单行命令。需要多步操作时，在 `scripts/` 中编写 Python 脚本，由 YAML 单行调用。

GitHub Actions 使用 Linux self-hosted runner。仓库内 PR 和 `dev/**` 分支的提交运行补丁格式检查及 `python scripts/test_vllm_scripts.py`，覆盖预设、启动器、发布脚本、离线分析工具、权重转换与重分片及两套 DeepSeek 编码器。回归作业也运行 Python/C++ 两进程 MPI 通信测试。

真实模型作业使用 d146 runner 的 `XCPU_DEV_KIT_ROOT` 来定位已构建的套件，并从 `HF_HUB_CACHE` 读取本地 Qwen3-0.6B snapshot。可以通过仓库变量 `XCPU_CI_DEVKIT` 和 `XCPU_CI_QWEN3_MODEL` 覆盖这两个路径。回归测试、MPI 和离线工具测试使用 Nix 的 `.#ci` 环境。该作业通过 Python launcher 验证串行真权重请求。推理日志作为 workflow artifact 保存。多机、冷编译和大模型验证按 [升级测试文档](docs/upgrade/README.md) 的环境和验收步骤执行。

# 端到端测试方法

AI 在开发和调试 vLLM 启动、预设、测试与基准时，默认使用 `vllm_scripts/python/` 下的 Python 入口，并在 Python 实现中添加新功能。Python 以覆盖已有 Shell 启动用法为基线，可以独立扩展功能和预设。涉及现有 Shell 调用方的兼容性修复，或任务明确要求验证 Shell 流程时，再使用对应的 Shell 脚本。目录说明见 [vLLM Scripts Runbook](vllm_scripts/RUNBOOK.md)。

等待测试时，建议设置好合适的超时时间后，直接等待结束即可，不需要反复查看日志的状态。除非需要调试启动的早期状态或获取必要的信息。

举例如下

```
cd vllm_scripts
# 典型可选参数
# 1. 减少 BATCHED_TOKENS 以降低启动预热时间，默认 256，长序列测试应当适当调大
# export USER_VLLM_MAX_NUM_BATCHED_TOKENS=32
# 2. 提高测试启动时间阈值，以进行较为复杂的端到端测试（如 MoE + Compile, 大型模型），默认 300
# export VLLM_TEST_MAX_WAIT=1000
# 3. 测试多流并发
# 附加 --multi-test 启动参数

# 最简测试
python3 python/run_vllm_test.py --preset serial/Qwen3-0.6B_dp1_tp1_eager
# Compile 最简测试
python3 python/run_vllm_test.py --preset serial/Qwen3-0.6B_dp1_tp1_compile
# Qwen3.5 最简测试
python3 python/run_vllm_test.py --preset serial/Qwen3.5-0.8B_dp1_tp1_eager
# Qwen3.6 量化 + EP 测试
python3 python/run_vllm_test.py --preset mpi/moe/Qwen3.6-35B-A3B-FP8_dp2_tp2_ep_eager_alltoallv_v6
# 预测解码
python3 python/run_vllm_test.py --preset serial/dflash/Qwen3.5-4B_dp1_tp1_eager_dflash_4 --multi-test
```

日志一般在 ./vllm_scripts/logs/runs

Compile 产物一般在 ./vllm_scripts/vllm_cache。涉及 compile 相关的调试时，建议提前删除/重命名该目录，否则可能存在不便定位或缓存污染的问题。

Profiler 产物一般在 ./vllm_scripts/vllm_profile。需要确认算子序列时，可以直接解压 json.gz，观察最后的数十行到数千行左右，每行是一个 mcpu stream 上的算子。

# torch_mcpu 内存保护

常规测试、测试性能相关问题时，应当修改 torch_mcpu 的 build.sh，添加 export TORCH_MCPU_ENABLE_MEMORY_PROTECTION="OFF"，然后重新编译。以提高运行速度。然后重编其他库。

```
cd torch_xcpu && ./clean-all.sh && ./build-all.sh
cd torch_mpi_ext && rm build -rf && ./build.sh
```

进行不确定的内存错误等 Debug 时，可以设置该选项为 ON，以确定没有越界访存、Launch 区间外的非法访存等。

# 注意事项

- 不要为非预期的情况进行过度防护和保护，本项目在 vLLM 的合理假设下运行，且遇到非预期情况可以直接报错退出。

## Git 与 PR

- 使用 `scripts/gitops.py` 管理 worktree、PR 和独立仓库；每个涉及的仓库各用一个分支、worktree 和 PR，跨仓库 PR 说明依赖，未经人工审核不得合并。
- PR 描述覆盖全部变更；修改后执行对应模块要求的检查。
- **如非明确同意，请勿修改主仓库，请总是在 worktree 开发**
- **请勿自己使用 git worktree 等 DIY 操作，总是使用 gitops.py**
