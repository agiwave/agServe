# agServe

agServe 是一个以 C++20 编写的大模型推理引擎，**以 [agCompute](../agCompute) 作为唯一计算后端**，通过同一份内核源码在 CPU / CUDA / Vulkan / OpenCL / HIP 等多后端、多设备上运行。

除 CLI 外，项目提供主机侧大模型服务 `agserve-server`（OpenAI / Anthropic / Ollama 兼容接口 + 管理监控面）以及用 Vue 3 + Vite 构建的管理监控控制台。

## 特性

- **唯一后端**：所有算子内核通过 agCompute 的 `ACE_KERNEL` 编写并由其动态后端执行，引擎自身不直接调用 CUDA/Vulkan 等原生 API。
- **分层架构**：`core` 纯接口层 → `modules` 自注册计算模块层 → `runtime` 运行时层 → `apps` 应用层。
- **多模型**：支持 GGUF（v2/v3）格式，覆盖 Qwen2/Llama/Mistral 架构（RMSNorm + RoPE + GQA + SwiGLU）与 Qwen4exp 混合架构（四流超连接 + GDN/QSA + 稀疏 MoE + PLE）；量化类型覆盖 F32/F16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/BF16。
- **多请求并发**：continuous batching 调度，prefill 按 token 预算分块，decode 多请求合批。
- **分页 KV 缓存**：共享 block 池，按层/设备分片，块表按序列维护。
- **多设备运行**：`single`（单设备）、`layer`（按层流水线）、`tensor`（按头/行切分）。
- **多端**：CLI（`apps/cli`）、常驻 HTTP 服务（`apps/server`）、Vue 管理监控控制台（`apps/console`）；desktop 预留（`apps/desktop`）。
- **行业兼容接口**：`/v1/chat/completions`、`/v1/completions`、`/v1/models`（OpenAI）；`/v1/messages`、`/v1/messages/count_tokens`（Anthropic）；`/api/tags`、`/api/chat`、`/api/generate`、`/api/show` 等（Ollama）；均支持流式输出。
- **管理与监控**：`/api/admin/*` 模型热加载/卸载/默认切换、概览、请求记录、KV/设备/模块信息；`/health`；Prometheus `/metrics`；同端口托管控制台静态站点。

## 目录结构

```
core/        # 纯接口层：Status/类型/算子契约/模块抽象/自注册表；不暴露实现细节
  include/agserve/core/
  include/agserve/core/backend/ace_bridge.h  # 模块侧 agCompute 桥接（仅模块开发依赖）
  src/
modules/     # 核心扩展目录：一个目录一个行业对齐的计算模块，模块自注册
  attention/ embedding/ elementwise/ feed_forward/ gemm/ rmsnorm/ rope/
  hyper_connection/ gated_deltanet/ sparse_attention/ mixture_of_experts/ per_layer_embedding/
runtime/     # 运行时：GGUF 解析、分词器、模型加载、分页 KV、调度、引擎
  include/agserve/runtime/engine.h
  src/
apps/cli/    # CLI 实现（可执行文件 agserve）
apps/server/ # C++ HTTP 服务（agserve-server）：兼容接口 + 管理监控 + 静态站点托管
apps/console/# Vue 3 + Vite 管理监控控制台（构建产物 dist 由 server 托管）
apps/desktop/# desktop 端（暂缓）
tests/       # 单元测试、引擎端到端测试与服务端 HTTP 测试（test_server.py）
docs/        # 文档体系（front-matter 登记，见 docs/README.md）
scripts/     # 门禁脚本（node scripts/gate.mjs）
models/      # 本地模型文件（git 忽略）
```

## 模块体系

每个计算模块（`modules/<name>/<name>_module.cpp`）是一个独立翻译单元：

- 只依赖 `core` 接口与 `agserve/core/backend/ace_bridge.h`，不向其他模块暴露头文件；
- 在自己的实现文件内用 `ACE_KERNEL` 维护 agCompute 内核；
- 通过 `AGSERVE_REGISTER_MODULE(ModuleType)` 静态自注册；
- 通过 `ModuleInfo.name` 声明行业对齐的模块名。

当前已注册模块：`attention`（`paged_attention` + `paged_kv_append`）、`embedding`、`elementwise`、`feed_forward`、`gemm`、`rmsnorm`、`rope`、`hyper_connection`、`gated_deltanet`、`sparse_attention`、`mixture_of_experts`、`per_layer_embedding`。

> 说明：分页 KV 缓存的**存储与块管理**属于运行时（`runtime/src/kv_cache.*`），作为计算模块的 Attention 只负责 `paged_kv_append` 与 `paged_attention` 这两个算子内核。

## 构建

前置：已构建 `../agCompute`（需要 `../agCompute/build/lib/libace_core.so` 及 `libace_be_*.so`）。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

构建产物在 `build/bin/`（`agserve`、`agserve-server`、`q4_verify`、`test_modules`、`test_engine_e2e`）。

管理控制台（可选，需要 Node.js 与 npm）：

```bash
cd apps/console && npm install && npm run build
cd ../.. && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# 构建后 dist 被复制到 build/console，由 agserve-server 同端口托管
```

## 运行

先准备一个小模型（GGUF），例如：

```bash
# 已放在 models/qwen2.5-0.5b-instruct-q4_k_m.gguf（约 491 MB）
```

### CLI

```bash
# 查看已注册计算模块
./build/bin/agserve --modules

# 查看模型与设备信息
./build/bin/agserve --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --info

# CPU 对话生成（ChatML 模板）
./build/bin/agserve --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device cpu --chat --prompt "你好，请用一句话介绍你自己。" --max-tokens 32

# Vulkan 设备
./build/bin/agserve --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device vulkan:0 --chat --prompt "你好" --max-tokens 16

# 多设备：按层流水线 / 张量分片
./build/bin/agserve --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device cpu,vulkan:0 --placement layer --chat --prompt "你好" --max-tokens 16
./build/bin/agserve --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device cpu,vulkan:0 --placement tensor --chat --prompt "你好" --max-tokens 16
```

常用参数：`--device auto|cpu|cuda:0|vulkan:0|...`、`--placement single|layer|tensor`、`--temperature/--top-p/--top-k/--seed`、`--max-tokens`、`--context`、`--kv-block-size`、`--kv-blocks`、`--rope-mode`（默认按架构自动：Qwen2 使用 half-split）、`--no-stream`、`--verbose`。

### HTTP 服务（agserve-server）

```bash
./build/bin/agserve-server \
  --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device cpu --host 127.0.0.1 --port 8080
```

启动后：

- 控制台：<http://127.0.0.1:8080/>（Vue 管理监控页面）
- OpenAI：`POST /v1/chat/completions`、`POST /v1/completions`、`GET /v1/models`
- Anthropic：`POST /v1/messages`、`POST /v1/messages/count_tokens`
- Ollama：`POST /api/chat`、`POST /api/generate`、`GET /api/tags`、`POST /api/show`
- 管理监控：`/api/admin/overview`、`/api/admin/models`、`/api/admin/models/load` 等、`/health`、`/metrics`

常用参数：`--host`、`--port`、`--api-key`、`--models-dir`、`--context`、`--kv-blocks`、`--max-sequences`、`--max-batch-tokens`、`--web-root`、`--chat-template`、`--placement`、`--device`。完整接口与参数见 [RE-002 HTTP 服务接口参考](docs/004-ref/002-HTTP-API参考.md) 与 [GU-002 服务部署与管理控制台](docs/006-guide/002-服务部署与控制台.md)。

## 测试与门禁

```bash
# 单元测试 + 引擎/服务端端到端测试（需要 models/ 下模型文件；缺失时 e2e 自动 skip）
ctest --test-dir build --output-on-failure

# 全量门禁：文档登记/链接检查 + 模块一致性 + core/分层边界 + 控制台构建 + 构建 + 测试
node scripts/gate.mjs
```

`ctest` 包含：`Modules`（模块注册）、`EngineE2E`（确定性生成、3 路并发流式、与同步结果一致）、`ServerE2E`（真实 HTTP 服务进程的兼容接口、SSE 一致性、并发、管理面、Prometheus、静态站点）。

## 文档

文档体系与门禁约定见 [docs/README.md](docs/README.md)：

- 目标：[GOAL-001 项目目标与范围](docs/001-goal/001-项目目标.md)
- 设计：[DE-001 核心架构](docs/003-design/001-核心架构.md)、[DE-002 运行时](docs/003-design/002-运行时与调度.md)、[DE-003 多设备放置](docs/003-design/003-多设备放置.md)、[DE-004 服务化与控制台](docs/003-design/004-服务化与控制台.md)
- 参考：[RE-001 计算模块与算子](docs/004-ref/001-计算模块与算子.md)、[RE-002 HTTP 服务接口参考](docs/004-ref/002-HTTP-API参考.md)
- 规范：[SP-001 文档登记规范](docs/005-spec/001-文档登记规范.md)、[SP-002 模块开发规范](docs/005-spec/002-模块开发规范.md)、[SP-003 服务端与兼容接口规范](docs/005-spec/003-服务端与兼容接口规范.md)
- 指南：[GU-001 构建与运行](docs/006-guide/001-构建与运行.md)、[GU-002 服务部署与管理控制台](docs/006-guide/002-服务部署与控制台.md)
- 任务：[TA-001 路线图与待办](docs/007-task/001-路线图.md)
