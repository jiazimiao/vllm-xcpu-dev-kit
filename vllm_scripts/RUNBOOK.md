# vLLM Scripts Runbook

本文档说明 `vllm_scripts` 的统一入口、底层等价命令和调试拆解方式。

## 目录结构

- `python/` 包含 Python 启动器、预设解析、测试与基准调度，以及跨节点 AFD 验证入口。
- `run_vllm_test.sh`、`run_isolate_dp_test.sh`、`serve/` 和 `presets/` 提供原有 Shell 启动流程和预设，已有调用可继续使用原路径。
- `serve_test/` 和 `mpi_tools/` 提供两个流程共用的测试客户端、数据和 MPI 工具。默认日志和缓存仍以 `vllm_scripts/` 为基准。

AI 默认使用 `python/` 下的入口开展开发和验证。Python 是 Shell 启动流程的功能超集，沿用已有 Shell 入口和预设路径，新增启动功能和预设在 Python 中实现。Python 启动器可以直接接收 `presets/` 下已收录的 Shell 预设路径，并由 Python 解析对应配置。

## Python 入口

在开发环境中查看可用预设并启动。

```bash
cd vllm_scripts
python3 python/run_vllm_test.py --list-presets
python3 python/run_vllm_test.py --preset serial/Qwen3-0.6B_dp1_tp1_eager --dry-run
```

常用选项：

```bash
# 常规启动 + 单请求正确性测试
python3 python/run_vllm_test.py --preset serial/Qwen3-0.6B_dp1_tp1_eager

# 只启动，不测试；用于手动调试
python3 python/run_vllm_test.py --no-test --preset serial/Qwen3-0.6B_dp1_tp1_eager --launcher mp

# 目标端口被占用时，显式允许自动选择后续空闲端口
python3 python/run_vllm_test.py --preset serial/Qwen3-0.6B_dp1_tp1_eager --launcher mp --auto-port

# MPI 启动 + 测试
python3 python/run_vllm_test.py --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2

# P/D 分离 + 并发测试
python3 python/run_vllm_test.py --pd --multi-test --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2
```

## 端口与就绪判定

非 P/D 启动时，所需端口若已被占用，启动器会退出。指定 `--auto-port` 或设置
`RUN_VLLM_TEST_AUTO_PORT=1` 后，启动器会从配置值开始向后寻找空闲端口。

| 启动模式 | 检查的端口 |
| --- | --- |
| mp、mpi | `USER_VLLM_PORT` |
| mpi | `USER_VLLM_DATA_PARALLEL_RPC_PORT`、`VLLM_MP_RPC_READY_PORT_BASE`（连续 MPI rank 数 + 4 个端口） |
| mpi 且 `VLLM_USE_MPI_COORD=1` | `VLLM_MPI_COORD_PORT` |

实际端口随环境传给服务和测试。启动器检查进程状态，直到 `GET /v1/models` 返回所配置的模型 ID。
手动测试遇到 404 时，核对请求端口及该端口返回的模型 ID。

P/D 会分别为 prefill、decode 和 router 分配端口。用 `--pd --dry-run` 查看各角色的端口和启动命令。

## 非 P/D：mp 模式展开

统一入口：

```bash
python3 python/run_vllm_test.py --preset serial/Qwen3-0.6B_dp1_tp1_eager --launcher mp
```

本质上等价于两个终端：

```bash
# 终端 1：启动 vLLM
cd vllm_scripts
python3 python/serving.py mp --preset serial/Qwen3-0.6B_dp1_tp1_eager
```

```bash
# 终端 2：测试
cd vllm_scripts
python3 python/serving.py request --preset serial/Qwen3-0.6B_dp1_tp1_eager
```

如果 mp 模式出问题，优先直接用这两条命令复现，避免先排查 wrapper。

## 非 P/D：mpi 模式展开

统一入口：

```bash
python3 python/run_vllm_test.py --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2 --launcher mpi
```

本质上等价于三个终端：

```bash
# 终端 1：启动 API head
cd vllm_scripts
python3 python/serving.py head --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2
```

```bash
# 终端 2：启动 MPI worker
cd vllm_scripts
mpirun --bind-to none --map-by slot -np 4 \
  python3 python/serving.py rank \
  --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2
```

```bash
# 终端 3：测试
cd vllm_scripts
python3 python/serving.py request --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2
```

其中 `-np 4` 来自：

```bash
USER_VLLM_DATA_PARALLEL_SIZE * USER_VLLM_TP_SIZE * USER_VLLM_PP_SIZE
```

对于 `Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2.sh`，即 `2 * 2 * 1 = 4`。

## 只启动、不测试

仍然使用统一入口：

```bash
python3 python/run_vllm_test.py --no-test --preset <name> --launcher mp
python3 python/run_vllm_test.py --no-test --preset <name> --launcher mpi
python3 python/run_vllm_test.py --no-test --pd --preset <name>
```

`--no-test` 会在服务就绪后保持前台运行。另开终端手动测试：

```bash
cd vllm_scripts
python3 python/serving.py request --preset <name>
```

P/D 模式下，手动请求使用启动日志中打印的 router 端口。

```bash
RUN_VLLM_EFFECTIVE_PORT=<router-port> python3 python/serving.py request --preset <name>
```

### 单独运行长上下文 QA 测试

`serve_test/long_context_accuracy.py` 使用 SQuAD v1.1 的完整证据段和无答案干扰段构造长上下文，验证模型能否在指定长度内找到正确答案。生成器默认支持 0.5k、4k、8k、16k、28k，也可通过 `--lengths` 指定任意正整数 token 长度。

以 Qwen3.5-4B eager 为例，先可选地生成或补齐完整回归数据：

```bash
cd vllm_scripts
python serve_test/long_context_accuracy.py \
  --prepare-only \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager \
  --lengths 0.5k,4k,8k,16k,28k \
  --answer-depth 0.85 \
  --max-tokens 256 \
  --disable-thinking \
  --results-dir serve_test/long_context_results/qwen35_prepare_<run-id>
```

用例会写入 `serve_test/long_context_data/long_context_squad_cases.jsonl`。每个答案深度和名义长度只保留一份文本，`tokenizer_name` 记录生成来源，但不限制该用例可测试的模型。生成预算比名义档位高 `max(16 tokens, 1%)`，使 0.5k、4k、8k 等用例在来源 tokenizer 下略微越过对应边界；换模型后的实际长度以服务返回的 `usage.prompt_tokens` 为准。仅当需要重建当前深度下的所选长度时才加 `--force-prepare`。

然后使用两个终端执行实际测试。终端 1 启动并保持服务：

```bash
cd vllm_scripts
VLLM_TEST_MAX_WAIT=1200 python3 python/run_vllm_test.py \
  --no-test \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager
```

等待日志显示“vLLM API 服务就绪”。终端 2 运行 8k 及以内的快速回归：

```bash
cd vllm_scripts
RUN_TAG=$(date +%Y%m%d_%H%M%S)
python serve_test/long_context_accuracy.py \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager \
  --lengths 0.5k,4k,8k \
  --answer-depth 0.85 \
  --max-tokens 256 \
  --temperature 0 \
  --timeout 1800 \
  --disable-thinking \
  --results-dir "serve_test/long_context_results/qwen35_upto8k_${RUN_TAG}"
```

测试完成后，在终端 1 按 Ctrl+C 停止本次启动的服务。每个用例保存完整输出和 metadata，汇总写入：

```text
<results-dir>/
  long_context_accuracy.txt
  results.csv
  summary.json
  0.5k_output.txt
  0.5k_meta.json
  4k_output.txt
  4k_meta.json
  8k_output.txt
  8k_meta.json
```

自动通过条件为：

1. 请求无错误且未中断。
2. `finish_reasons` 包含 `stop`，被 `length` 截断的输出不算通过。
3. 输出中有且仅有一个 `最终答案:` 标签，且它位于最后一行。
4. 最终答案命中该用例的标准答案。

依据段是供人工复核的说明，自动评分不检查其句数或排版。人工仍应确认依据没有否定最终答案或给出相互矛盾的结论。实际输入长度以 `*_meta.json` 中 `usage_snapshots[-1].prompt_tokens` 为准。

长度参数也可用于自定义名义档位：

```bash
python serve_test/long_context_accuracy.py \
  --prepare-only \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager \
  --lengths 2047,2048,2049,8.5k \
  --answer-depth 0.5 \
  --max-tokens 256 \
  --data-dir serve_test/long_context_data/qwen35_boundaries \
  --results-dir serve_test/long_context_results/qwen35_boundaries_<run-id>
```

请求前脚本会检查：

```text
runtime_estimated_input_tokens + max_tokens <= USER_VLLM_MAX_MODEL_LEN
```

当前开发套件默认 `USER_VLLM_MAX_MODEL_LEN=32768`，因此 32k prompt 再要求输出会在请求前失败，64k 也不在该服务配置的支持范围。需要测试这些长度时，必须先提高服务上限并预留输出 token 空间。

GLM-5.2 sparse MLA、prefix cache 和 MTP-5 的历史证据、指标复算与额外覆盖条件见 [`docs/glm5.2/TESTING.md`](../docs/glm5.2/TESTING.md)；通用生成器和 Qwen3.5-4B 实测结果见 [`docs/long_context/README.md`](../docs/long_context/README.md)。

### 单独运行 multimodal test

`--multimodal-test` 不使用普通的 `serve_test_template.sh`，而是调用
`serve_test/test_multimodal.py`。需要拆开启动和测试时，可以使用两个终端：

```bash
# 终端 1：只启动 multimodal 服务
cd vllm_scripts
python3 python/run_vllm_test.py --no-test --launcher mp \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager_multimodal
```

服务就绪后，在另一个终端运行：

```bash
# 终端 2：单独运行 multimodal test
cd vllm_scripts
python ./serve_test/test_multimodal.py \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager_multimodal
```

测试脚本会从 preset 读取 `USER_VLLM_MODEL` 和 `USER_VLLM_PORT`，向
`/v1/models` 检查模型是否就绪，然后使用仓库内的两张固定 PNG 调用
`/v1/chat/completions` 并校验输出。

也可以完全绕过 wrapper，直接启动底层服务：

```bash
# 终端 1
python3 python/serving.py mp \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager_multimodal

# 终端 2
python ./serve_test/test_multimodal.py \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager_multimodal
```

如果启动时使用了 `--auto-port`，另一个终端不会自动继承 wrapper 进程中的
运行时端口覆盖。此时应从启动日志中找到实际 OpenAI API 端口，并显式传入：

```bash
python ./serve_test/test_multimodal.py \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager_multimodal \
  --api-url http://127.0.0.1:<实际端口>/v1
```

单独运行时，`--timeout` 表示每个 HTTP 请求的超时时间，而统一入口的
`--test-timeout` 表示整个测试进程的最长运行时间：

```bash
python ./serve_test/test_multimodal.py \
  --preset serial/Qwen3.5-4B_dp1_tp1_eager_multimodal \
  --timeout 300
```

## P/D 分离

```bash
python3 python/run_vllm_test.py --pd --multi-test --preset mpi/moe/Qwen3-30B-A3B_dp2_tp2_ep_eager_alltoallv_v2
```

默认配置为 1 个 prefill 实例、1 个 decode 实例和 1 个 router。用 `USER_VLLM_PD_PREFILL_COUNT` 与 `USER_VLLM_PD_DECODE_COUNT` 调整实例数。用 `USER_VLLM_PD_PREFILL_PRESET` 和 `USER_VLLM_PD_DECODE_PRESET` 按角色指定不同预设。

每个运行目录的 `pd/` 下分别保存 prefill、decode 和 router 的日志。手动请求请使用启动器打印的 router 端口。

## 日志位置

启动器打印本次运行目录，默认位于 `logs/runs/<run-id>/`。

| 模式 | 运行目录内的服务日志 |
| --- | --- |
| mp | `vllm_serve_log.txt` |
| mpi | `run_vllm_test.log`、`vllm_head_log.txt`、`mpi_workers.log` |
| P/D | `pd/prefill0/launch.log`、`pd/decode0/launch.log`、`pd/router/router.log` |

测试输出写入 `test.log`，基准测试写入 `bench.log`。运行归档位于 `logs/success/`、`logs/failed/` 或 `logs/stopped/`。
