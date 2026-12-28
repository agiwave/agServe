---
kind: guide
id: docs/README
title: agServe 文档中心
status: active
created: 2026-12-28
---

# agServe 文档中心

> **文档驱动开发**：本目录是 agServe 的单一事实来源，结构事实以代码和门禁为准。

## 目录与分类

| 目录 | kind | 回答什么 |
|---|---|---|
| `001-goal/` | goal | 项目要达成什么、范围与边界 |
| `003-design/` | design | 系统怎么设计、为什么这样分层/放置 |
| `004-ref/` | ref | 现行模块、算子、量化格式等参考事实 |
| `005-spec/` | spec | 必须成立的规范（文档登记、模块开发） |
| `006-guide/` | guide | 怎么构建、运行、调试 |
| `007-task/` | task | 还要做什么、当前进度（唯一允许写过程） |

## 登记规则

- 每篇文档文件即登记条目，开头必须有 front-matter：`kind`、`id`、`title`、`status`、`created`，`design` 文档还必须写 `impl`。
- `status`：`draft` / `active` / `retired`；`impl`：`done` / `partial` / `planned` / `none`。
- `id` 全仓唯一，编号前缀按类别：`GOAL-` / `DE-` / `RE-` / `SP-` / `GU-` / `TA-`。
- 文档间链接使用相对路径，且目标文件必须存在。
- 现行文档不写变更史，历史看 `git log`。

规范细节见 [SP-001 文档登记规范](005-spec/001-文档登记规范.md)。

## 入口

- [GOAL-001 项目目标与范围](001-goal/001-项目目标.md)
- [DE-001 核心架构](003-design/001-核心架构.md)
- [DE-002 运行时与调度](003-design/002-运行时与调度.md)
- [DE-003 多设备放置](003-design/003-多设备放置.md)
- [RE-001 计算模块与算子](004-ref/001-计算模块与算子.md)
- [SP-001 文档登记规范](005-spec/001-文档登记规范.md)
- [SP-002 模块开发规范](005-spec/002-模块开发规范.md)
- [GU-001 构建与运行](006-guide/001-构建与运行.md)
- [TA-001 路线图与待办](007-task/001-路线图.md)

门禁：`node scripts/gate.mjs` 校验本文档登记、相对链接、模块注册一致性、core 纯度，并执行构建与测试。
