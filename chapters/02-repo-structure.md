# 第二章：仓库结构

> "一个项目的目录结构就是它的架构蓝图。理解 TensorZero 的 crate 组织方式，就是理解它如何将五大核心能力分解为可独立演进的模块。"

## Workspace 组织

TensorZero 采用 Rust 的 Workspace 机制管理所有代码。整个项目的根 `Cargo.toml` 定义了一个包含 20 多个成员的工作空间：

```toml
# 文件: crates/Cargo.toml
[workspace]
members = [
    "autopilot-client",
    "autopilot-tools",
    "autopilot-worker",
    "config-applier",
    "durable-tools",
    "durable-tools-spawn",
    "evaluations",
    "gateway",
    "tensorzero-core",
    "tensorzero-client",
    "tensorzero-types",
    "tensorzero-types-providers",
    "tensorzero-optimizers",
    "tensorzero-python",
    "tensorzero-node",
    # ... 更多成员
]
resolver = "2"
```

Workspace 的 `[workspace.package]` 统一了版本号（当前为 `2026.3.2`）、最低 Rust 版本要求（`1.93.0`）和 License（`Apache-2.0`）。这意味着所有 crate 共享同一发布节奏，保证了跨 crate 的版本兼容性。采用日历化版本号（年.月.补丁）而非语义化版本号，说明项目处于快速迭代阶段，每个发布都可能包含新特性。

## 核心 Crate

### tensorzero-core

这是整个项目的心脏，包含了推理引擎、配置系统、Provider 抽象等核心逻辑。从其 `lib.rs` 可以看到完整的模块划分：

```rust
// 文件: crates/tensorzero-core/src/lib.rs
pub mod cache;          // 推理缓存
pub mod config;         // 配置系统
pub mod cost;           // 成本计算
pub mod db;             // 数据库抽象
pub mod endpoints;      // API 端点
pub mod function;       // Function 抽象
pub mod inference;      // 推理引擎
pub mod model;          // Model 与 Provider
pub mod providers;      // 18+ 提供商实现
pub mod variant;        // Variant 策略
pub mod tool;           // 工具调用
pub mod observability;  // 可观测性
pub mod optimization;   // 优化
pub mod evaluations;    // 评估
pub mod experimentation; // 实验
```

这个 crate 有意设计为一个纯库（lib crate），而非可执行文件。所有的核心逻辑都在这里实现，Gateway 只是它的一个薄壳调用者。这样做的好处是：其他入口（如 Python SDK、评估服务、Autopilot 工作线程）都可以直接依赖 core 库，而不必通过 HTTP 接口间接调用。这种"厚库薄壳"的架构模式在高性能系统中非常常见。

### gateway

Gateway crate 是面向用户的可执行入口。它依赖 `tensorzero-core`，负责启动 HTTP 服务器、解析命令行参数、初始化数据库连接和运行数据库迁移。它使用 `axum` 框架构建路由，使用 `mimalloc` 作为高性能内存分配器，并集成了 `autopilot-worker` 用于后台自动化任务。Gateway 本身的代码量很少，绝大部分逻辑通过调用 core 库完成。

### tensorzero-types

这个 crate 定义了在 core 和各语言 SDK 之间共享的基础类型，如 `Input`、`InputMessage`、`InputMessageContent`、`File` 等。将这些类型单独抽取为独立 crate 的原因是依赖隔离：Python SDK 和 Node SDK 需要引用这些类型来进行序列化和反序列化，但它们不需要也不应该引入 core 的全部依赖（如数据库驱动、Provider 实现等）。这种做法在 Rust 生态中被称为"类型 crate"模式。

### tensorzero-types-providers

专门存放与 Provider 相关的类型定义，从 `tensorzero-types` 中进一步分离出来。这一层细粒度的拆分反映了团队对编译时间和依赖树的关注——修改某个 Provider 的类型定义时，不会触发整个 types crate 及其下游的重新编译。

## 辅助 Crate

### evaluations

独立的评估服务 crate，实现了多种评估策略，包括 LLM 裁判（用另一个 LLM 来评判输出质量）和启发式规则（如正则匹配、JSON 格式校验等）。评估服务可以独立部署，也可以嵌入到 Gateway 进程中运行。

### tensorzero-optimizers

优化器 crate 封装了 prompt 优化、模型选择等优化算法。它读取可观测性数据库中的历史推理数据和反馈，输出改进后的配置建议。

### autopilot 系列

`autopilot-client`、`autopilot-tools`、`autopilot-worker` 三个 crate 构成了 TensorZero Autopilot。Autopilot 是一个自动化的 AI 工程师角色，它能够分析可观测性数据中的模式和问题，自动优化 prompt 和模型配置，设置评估基准，并运行 A/B 测试来验证优化效果。这三个 crate 分别负责客户端交互、工具实现和后台工作执行。

### durable-tools 系列

`durable-tools` 和 `durable-tools-spawn` 提供了持久化工具调用的能力。在 LLM 的工具调用场景中，某些工具的执行时间可能很长（如数据库查询、外部 API 调用）。这两个 crate 基于外部的 `durable` 框架实现了可持久化的异步工作流，确保长时运行的工具调用不会因为进程重启而丢失状态。

### 其他辅助 Crate

- `tensorzero-auth`：API 认证，让客户端无需共享 Provider API Key
- `tensorzero-derive`：自定义派生宏，简化序列化等重复代码
- `tensorzero-config-paths`：配置文件路径解析
- `minijinja-utils`：MiniJinja 模板引擎的封装
- `reqwest-sse-stream`：SSE 流式响应的 reqwest 扩展
- `config-applier`：配置的动态应用

## SDK Crate

### tensorzero-python

基于 `pyo3` 构建的 Python SDK，让 Python 应用可以原生调用 TensorZero 的功能。在 core 的代码中可以频繁看到 `#[cfg(feature = "pyo3")]` 条件编译标记，这意味着核心类型可以直接暴露给 Python，而非通过额外的类型转换层。这种设计确保了 Python SDK 与 Rust 核心使用完全相同的数据结构。

### tensorzero-node

Node.js SDK crate，为 JavaScript 和 TypeScript 生态提供原生绑定。与之配套的 `tensorzero-ts-types` 利用 `ts-rs` 库自动从 Rust 类型定义生成 TypeScript 类型声明文件，消除了手动维护类型同步的负担。

## 非 Rust 目录

除了 `crates/` 目录下的 Rust 代码，仓库还包含：

- **`ui/`**：基于 Web 技术构建的可视化界面，用于浏览推理数据、评估结果等
- **`docs/`**：项目文档源码
- **`examples/`**：各种使用场景的示例代码
- **`recipes/`**：常见优化配方（如 prompt 优化脚本）
- **`clients/`**：各语言客户端的额外代码

根目录的 `pnpm-workspace.yaml` 和 `package.json` 表明 UI 和 Node SDK 使用 pnpm 管理 JavaScript 依赖。

## 关键依赖

从 `[workspace.dependencies]` 可以看出项目的技术选型：

- **异步运行时**：`tokio` + `futures` + `async-stream`
- **Web 框架**：`axum`（高性能异步 HTTP）
- **序列化**：`serde` + `serde_json`（启用了 `preserve_order`）
- **模板引擎**：`minijinja`（Jinja2 的 Rust 移植）
- **数据库**：`sqlx`（PostgreSQL）、ClickHouse 客户端
- **缓存**：`moka`（高性能并发缓存）+ `redis`（Valkey）
- **对象存储**：`object_store`（S3、GCS 支持）
- **密钥管理**：`secrecy`（防止密钥意外泄露到日志中）

## 本章小结

TensorZero 的仓库采用 Rust Workspace 组织 20 多个 crate，核心逻辑集中在 `tensorzero-core` 中，`gateway` 作为薄壳入口，`tensorzero-types` 提供跨 SDK 共享的基础类型。辅助 crate 覆盖了评估、优化、Autopilot、持久化工具等能力，而 Python/Node SDK 通过条件编译提供了原生语言绑定。这种分层结构使得各模块可以独立演进，同时通过共享类型和统一版本保持一致性。
