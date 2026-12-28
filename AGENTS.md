# agServe 工作区指令

## 项目定位

- agServe 是用 C++20 编写的大模型推理引擎，**唯一计算后端是同级目录 `/home/bing/agCompute`**。
- 禁止绕过 agCompute 直接调用 CUDA/Vulkan/OpenCL/HIP 原生 API；内核一律用 `ACE_KERNEL` / `ACE_KERNEL_MIXED` 在模块内维护。
- 跨平台：同一份内核源码应能在 CPU / CUDA / Vulkan 等后端编译运行（Vulkan 使用 GLSL 转译，注意其语法约束）。
- 主机侧服务定位：`agserve-server` 必须持续提供 OpenAI / Anthropic / Ollama 兼容接口、管理监控面（REST + Prometheus + 健康检查）以及 Vue 管理控制台静态站点。

## 目录与边界

- `core/`：纯接口层。只放类型、算子契约、模块抽象、注册表；除 `core/include/agserve/core/backend/ace_bridge.h`（模块实现所需的 agCompute 适配头）外，core 头文件不得 include agCompute。
- `modules/<行业名>/<行业名>_module.cpp`：每个目录是一个计算模块（与行业名称对齐），目录内只放该模块源码；实现类放匿名命名空间，通过 `AGSERVE_REGISTER_MODULE` 自注册，不导出头文件。不得再建 `modules/common` 之类的公共目录，模块公用内容放 `core`。
- `runtime/`：GGUF/分词/模型加载/分页 KV 缓存/调度/Engine。运行时通过 `ModuleRegistry::ModuleForOp` 使用模块，不得 include 模块源码。
- `apps/cli`：CLI 实现；`apps/desktop` 暂缓。
- `apps/server`：C++ HTTP 服务（不依赖第三方 C++ 库）。只允许 include `runtime` 公开头（`agserve/runtime/*.h`）、`core` 公开头与自身头文件，**不得 include `runtime/src/` 或 `modules/` 内部文件**。
- `apps/console`：Vue 3 + Vite 静态控制台（无路由/UI/图表第三方库，图标与图表用内联 SVG）。只通过 `/api/admin/*`、`/v1/*`、`/health` 访问服务端；构建产物 `dist/` 由 server 同端口托管。
- 新增模块必须同步登记根 `CMakeLists.txt` 的 `AGSERVE_MODULE_SOURCES`；模块库保持 `POSITION_INDEPENDENT_CODE ON` 并以 `WHOLE_ARCHIVE` 链接进 runtime，避免静态自注册被裁剪。

## KV 缓存归属

- 分页 KV 缓存的块分配、页表、生命周期属于 `runtime`。
- `attention` 模块只负责 `paged_kv_append` 与 `paged_attention` 两个计算算子。

## 服务端约定

- `apps/server` 的协议适配统一走 `api_common.{h,cpp}` 的 `RunGeneration`/`StopFilter`/`RunOptions`，新协议复用同一套生成、取消、停止序列与指标记录逻辑。
- 模型工作线程单线程驱动 `Engine::Submit`/`Step`；`Engine::Cancel` 可跨线程调用（通过取消收件箱在下一步生效）。
- 管理面不得返回 API Key 等敏感信息；`/api/admin/overview`、`/api/admin/models` 等响应字段只增不改。
- 静态站点托管要防止路径穿越，`/assets/*` 长缓存、`index.html` 不缓存，非静态路由回退 `index.html`。
- 控制台默认每 3 秒轮询 `/api/admin/overview`；交互页「在线体验」通过 `/v1/chat/completions` SSE 流式渲染。

## 文档与门禁

- 文档在 `docs/`，每篇 md 必须有 front-matter（`kind`/`id`/`title`/`status`/`created`，`design` 加 `impl`），规范见 `docs/005-spec/001-文档登记规范.md`。
- 改动前先读相关 docs；新增模块/能力/约束同步更新对应文档与 `README.md`。新增 HTTP 路由或参数必须同步 `docs/004-ref/002-HTTP-API参考.md`。
- 提交前运行 `node scripts/gate.mjs`（静态检查 + 控制台构建 + CMake 构建 + ctest）。`--quick` 可只跑静态检查。
- 端到端测试依赖 `models/qwen2.5-0.5b-instruct-q4_k_m.gguf`，缺失时自动 skip。
- 控制台改动后运行 `cd apps/console && npm run build`；若网络受限无法 `npm install`，不要提交 `node_modules/` 或 `dist/`（两者已在 `.gitignore`）。

## 验证要求

- 改内核后至少验证 CPU 与 Vulkan 单设备（`--device cpu` / `--device vulkan:0`），以及多设备 `--placement layer` 与 `--placement tensor` 的输出一致性。
- 改服务端后运行 `python3 tests/test_server.py --server build/bin/agserve-server --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --console apps/console/dist`（或 `ctest -R ServerE2E`）。
- 当前环境 GPU 可能被其他进程占满；CUDA 大块分配失败先检查 `nvidia-smi`，不要误判为引擎问题。
- 贪心解码（`--temperature 0`）在单设备/多设备/并发路径上应保持一致结果；服务端流式与非流式拼接结果必须一致。

## 内核编写注意

- Vulkan 转译不支持：三元运算符 `?:`、GLSL 保留字（如 `half`）、局部指针变量（`T* base`）、在 helper 中动态索引数组。
- 量化块布局：Q4_K/Q5_K 的 `d`/`dmin` 在块首；**Q6_K 的 `d` 在块尾（偏移 208）**。
- Qwen2 的 RoPE 是 half-split（mode 1），默认按架构自动选择。

## 提交

- 提交信息用中文 Conventional Commits 风格（如 `feat(server): ...`），不擅自推送远端。
