---
kind: ref
id: RE-002
title: HTTP 服务接口参考
status: active
created: 2026-12-29
---

# HTTP 服务接口参考

`agserve-server` 在同一端口提供三类行业兼容接口、管理监控接口与静态控制台。所有 JSON 接口默认 UTF-8，支持跨域（`Access-Control-Allow-Origin: *`）。

## 1. 鉴权与通用约定

- 启动参数 `--api-key KEY` 开启鉴权后，`/v1/*`、`/api/*`、`/metrics` 需要以下任一方式携带密钥：
  - `Authorization: Bearer KEY`
  - `x-api-key: KEY`
  - 查询参数 `?api_key=KEY`
- `/health`、`/healthz`、`/readyz` 与静态站点不要求鉴权。
- `model` 为空字符串时使用默认模型；指定不存在的模型返回 404/400 错误而非回退。
- 生成参数统一支持：`temperature`（0 为贪心）、`top_p`、`top_k`、`seed`、最大生成长度与 `stop`（OpenAI/Anthropic/Ollama 字段名各异）。

## 2. OpenAI 兼容接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/models` | 已加载模型列表（`{object:"list",data:[{id,object:"model",created,owned_by,context_length,architecture,placement}]}`） |
| GET | `/v1/models/{id}` | 单个模型对象；不存在返回 404 |
| POST | `/v1/chat/completions` | 对话补全；支持 `stream`、`stream_options.include_usage`、`stop`、`max_tokens`/`max_completion_tokens`、`n=1`；`content` 可为内容数组（`text` + 图像，见下） |
| POST | `/v1/completions` | 文本补全；`prompt` 为字符串或单元素字符串数组，支持流式 |
| POST | `/v1/embeddings` | 明确返回不支持错误（当前引擎聚焦文本生成） |

请求示例：

```json
POST /v1/chat/completions
{
  "model": "qwen2.5-0.5b-instruct-q4_k_m",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "你好"}
  ],
  "temperature": 0,
  "top_p": 0.9,
  "top_k": 40,
  "max_tokens": 64,
  "stop": ["\n\n"],
  "stream": false
}
```

- 非流式响应：`chat.completion`，包含 `choices[0].message.{role,content}`、`finish_reason`（`stop`/`length`/`stop_sequence`/`cancelled`）与 `usage.{prompt_tokens,completion_tokens,total_tokens}`。
- 流式响应：`Content-Type: text/event-stream`，首条 chunk 带 `delta.role="assistant"`，随后每条 chunk 带 `delta.content`，结束 chunk 带 `finish_reason`，若开启 `include_usage` 会追加一条 `choices: []` 且带 `usage` 的 chunk，最后以 `data: [DONE]` 结束。
- 多模态输入：`messages[].content` 可为数组，文本块用 `{"type":"text","text":"..."}`，图像块支持 OpenAI 的 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`（也兼容 `image_url` 直接为字符串）、`{"type":"input_image","image_url":"data:..."}` 以及 Anthropic 的 `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}`。图像必须是 base64 data URL；远程 `http(s)://` 地址返回 400 `remote image URLs are not supported; pass a base64 data URL`，base64 非法返回 400 `invalid base64 image data`。模型需以 `--vision-mmproj` 启动，否则请求被拒绝（`model was loaded without --vision-mmproj`）。每个图像块在 prompt 中插入 `<|vision_start|><|image_pad|><|vision_end|>`，由引擎展开为视觉 token；单请求最多 32 张图。
- 错误格式：`{"error":{"message":"...","type":"invalid_request_error","code":null}}`。

## 3. Anthropic 兼容接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/messages` | 消息接口；支持 `system`（字符串或内容块数组）、`max_tokens`、`stop_sequences`、`stream` |
| POST | `/v1/messages/count_tokens` | 使用模型分词器统计 `messages`（可含 `system`）的输入 token 数，返回 `{input_tokens}` |

- 非流式响应：`{"id","type":"message","role":"assistant","model","content":[{"type":"text","text":"..."}],"stop_reason":"end_turn|max_tokens|stop_sequence|cancelled","usage":{"input_tokens","output_tokens"}}`。
- 流式响应事件序列：`message_start` → `content_block_start` → 多个 `content_block_delta`（`delta.type="text_delta"`）→ `content_block_stop` → `message_delta` → `message_stop`。SSE 事件同时带 `event:` 行与 JSON 中的 `type`。
- 错误格式：`{"type":"error","error":{"type":"...","message":"..."}}`。

## 4. Ollama 兼容接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/tags` | 模型标签列表（`models[].{name,model,modified_at,size,digest,details}`） |
| GET | `/api/version` | `{"version":"..."}` |
| GET | `/api/ps` | 当前加载的模型及过期时间等运行信息 |
| POST | `/api/show` | 模型详情：`model` + 架构、上下文长度、参数规模、模板、能力等 |
| POST | `/api/chat` | 对话；`messages` 支持 `system`/`user`/`assistant`；默认流式 NDJSON |
| POST | `/api/generate` | 文本生成；`prompt` 与可选 `system`；默认流式 NDJSON |

- 生成参数位于 `options`：`temperature`、`top_p`、`top_k`、`seed`、`num_predict`、`stop`；`stream: false` 时返回单个完整 JSON 对象。
- 流式响应每行一个 JSON 对象；最后一行的 `done: true` 并携带 `done_reason`、`prompt_eval_count`、`eval_count` 等统计字段。
- 错误格式：`{"error":"..."}`。

## 5. 管理与监控接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/admin/overview` | 聚合：`service`、`http`、`requests`、`models`、`default_model`、`kv_cache`、`devices`、`modules`、`history` |
| GET | `/api/admin/models` | 已加载模型（含完整 `info` 与 `stats`）、`discovered` 扫描结果、`model_dirs`、`default_model` |
| POST | `/api/admin/models/load` | 加载模型：`{path, id?, devices?, placement?, context?/context_length?, kv_blocks?, kv_block_size?, max_sequences?, max_batch_tokens?, vision_mmproj?/mmproj?, draft?, spec?/spec_tokens?, dflash2_pack?, draft_conf?}`；返回 `{ok:true, model}` |
| POST | `/api/admin/models/unload` | 卸载非默认模型：`{id}`；默认模型拒绝卸载 |
| POST | `/api/admin/models/default` | 切换默认模型：`{id}` |
| GET | `/api/admin/metrics` | `requests` 汇总、`http` 计数与逐路由计数、`per_model`、`history` |
| GET | `/api/admin/requests?limit=N` | 活跃请求 `active[]` 与最近完成请求 `recent[]`（limit 1–200） |
| GET | `/api/admin/devices` | 参与推理的设备：`id`、`kind`、`index`、`name`、`total_memory`、`models` |
| GET | `/api/admin/modules` | 自注册计算模块：`name`、`kind`、`ops` |
| GET | `/api/admin/config` | 非敏感配置：host/port、版本、是否需鉴权、模板、模型目录、控制台路径、请求体上限等 |
| GET | `/api/admin/kv` | 各模型分页 KV：`blocks`、`used`、`block_size`、`utilization` 与总计 |
| GET | `/health`（别名 `/healthz`、`/readyz`） | 健康检查：`status`、`service`、`version`、`uptime_seconds`、`models_loaded`、`models[]` |
| GET | `/metrics` | Prometheus 文本格式指标 |

- 按模型推理配置（Qwen4）：`/api/admin/models/load` 支持在加载时覆盖 `vision_mmproj`（别名 `mmproj`，视觉投影器 GGUF）、`draft`（`mtp`/`dflash2`）、`spec`/`spec_tokens`（草稿 token 数 0–31）、`dflash2_pack`（`draft=dflash2` 时必填）、`draft_conf`（0–1，默认 0.35）、`ple_device`/`cold_device`（多设备角色，需在 `devices` 中）与 `hot_experts`（每层热专家数，0=按显存自动）；不传则继承服务启动参数。`draft` 非法、`draft=dflash2` 缺少 `dflash2_pack`、`spec` 越界或 `draft_conf` 越界会在加载前返回 400。模型列表/详情中的 `info` 会回显解析后的 `spec_tokens`、`draft`、`dflash2_pack`、`draft_conf`、`vision_mmproj`，以及 Qwen4 多设备角色的 `ple_device`、`cold_device`、`hot_cold_experts`。加载/卸载/切换默认与 `devices`/`placement` 等配置在控制台「模型」页同样可操作。

Prometheus 指标（前缀 `agserve_`）：

- `agserve_uptime_seconds`、`agserve_http_requests_total{method,path}`
- `agserve_requests_started_total` / `_completed_total` / `_failed_total` / `_cancelled_total`、`agserve_requests_active`
- `agserve_prompt_tokens_total`、`agserve_completion_tokens_total`、`agserve_tokens_per_second`
- `agserve_request_ttft_milliseconds_{sum,count}`、`agserve_request_latency_milliseconds_{sum,count}`
- `agserve_model_requests_total{model}`、`agserve_model_requests_failed_total{model}`、`agserve_model_prompt_tokens_total{model}`、`agserve_model_completion_tokens_total{model}`
- `agserve_model_kv_blocks_used{model}`、`agserve_model_kv_blocks_total{model}`

## 6. 静态站点

- `GET /` 返回 `apps/console` 构建产物 `dist/index.html`（未构建时返回引导占位页）。
- `GET /assets/*` 带 `Cache-Control: public, max-age=31536000, immutable`；其他文件 `no-cache`。
- 无扩展名的未知路径回退到 `index.html`（SPA 客户端路由，如 `/models`、`/system`）。
- 路径中包含 `..`、反斜杠或空字节的请求被拒绝。

## 7. 服务端启动参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model FILE` | — | 启动时加载模型（可重复）；配合 `--model-id ID` 指定 id |
| `--models-dir DIR` | `models` | 发现/查找 GGUF 的目录（可重复；`--model` 给相对名时会在此查找） |
| `--device SPEC` | `auto` | 推理设备：`auto`/`cpu`/`cuda:0`/`cpu,vulkan:0` 等 |
| `--placement MODE` | `single` | `single` / `layer` / `tensor` |
| `--context N` | 模型默认 | 上下文长度上限 |
| `--kv-blocks N` / `--kv-block-size N` | 自动 / 16 | 分页 KV 块池配置 |
| `--max-sequences N` / `--max-batch-tokens N` | 8 / 128 | 连续批处理上限 |
| `--rope-mode N` | -1 | `-1` 自动、`0` interleaved、`1` half-split |
| `--host ADDR` / `--port PORT` | `127.0.0.1` / `8080` | 监听地址 |
| `--api-key KEY` | 空 | 开启接口鉴权 |
| `--chat-template NAME` | `auto` | `auto` / `chatml` / `llama` / `raw` |
| `--web-root DIR` | 自动解析 | 控制台静态资源目录 |
| `--max-body-bytes N` | 8388608 | HTTP 请求体上限 |
| `--no-metrics-sampler` | 开 | 关闭指标历史采样线程 |
| `--vision-mmproj FILE` | 空 | Qwen4 视觉投影器 GGUF（mmproj），加载后支持图像输入 |
| `--spec N` | 0（dflash2 为 6） | Qwen4 投机解码每步草稿 token 数 |
| `--draft MODE` | `mtp` | 草稿模式：`mtp`（MTP 层）或 `dflash2` |
| `--dflash2-pack FILE` | 空 | DFlash2 DF2P v1 权重包（`--draft dflash2` 时必填） |
| `--draft-conf F` | 0.35 | DFlash2 选择器置信度阈值 |
| `--ple-device SPEC` | 最后一台设备 | Qwen4 PLE 角色设备（需在 `--device` 列表中，如 `hip:0`、`cpu`） |
| `--cold-device SPEC` | `devices[1]` | Qwen4 冷专家角色设备（需在 `--device` 列表中） |
| `--hot-experts N` | 0（自动） | Qwen4 每层热专家数；0 按主设备显存预算自动填充，显式值优先 |
| `--verbose` / `--version` / `--help` | — | 诊断与信息 |
