# 第一章：项目概览

> "构建 LLM 应用的难点不在于调用模型，而在于让模型调用在生产环境中可靠、可观测、可持续优化。TensorZero 正是为此而生。"

## TensorZero 的定位

TensorZero 是一个面向生产环境的 LLM 应用基础设施。它不是又一个"LLM 框架"，而是介于应用代码和模型提供商之间的一层**结构化中间件**。它的核心理念是：LLM 应用需要像传统软件一样拥有严谨的工程化基础设施——统一的接口、完整的可观测性、系统化的优化闭环。

TensorZero 的官方定位是"open-source stack for industrial-grade LLM applications"。这里的"industrial-grade"体现在两个方面：一是极致的运行时性能（小于 1 毫秒的 p99 延迟开销），二是从推理到优化的全链路闭环能力。

当前 LLM 应用开发面临的困境是：大多数团队将大量精力花在与模型提供商的 API 对接、日志收集、prompt 迭代的人工实验上。这些工作重复、琐碎，却又不可或缺。TensorZero 将这些共性需求抽象为标准化的基础设施层，让应用开发者可以专注于业务逻辑本身。

## 五大核心能力

TensorZero 围绕五个核心能力构建了完整的 LLM 应用生命周期管理体系。

### Gateway（网关）

Gateway 是 TensorZero 的运行时核心。它通过统一的 API 接口接入所有主流 LLM 提供商——Anthropic、OpenAI、AWS Bedrock、GCP Vertex、Mistral 等 18 家以上。支持工具调用、结构化输出（JSON）、批量推理、多模态文件输入、推理缓存等高级特性。应用只需对接一次 TensorZero 的 API，即可自由切换底层模型，无需修改任何业务代码。

### Observability（可观测性）

每次推理的完整上下文——输入消息、输出内容、模型延迟、Token 用量、成本——都会被结构化存储到 PostgreSQL 或 ClickHouse 数据库中。数据可通过 API 编程访问，也可在内置的 Web UI 中可视化浏览和筛选。与传统的日志系统不同，TensorZero 的可观测性是结构化的、可查询的，它为后续的自动化评估和优化提供了坚实的数据基座。

### Optimization（优化）

优化是 TensorZero 区别于普通 API 网关的核心能力。基于可观测性层采集到的推理数据和用户反馈，系统可以持续优化 prompt 模板、模型选择和推理策略。内置的高级推理策略包括 Best-of-N 采样（生成多个候选取最优）、Mixture-of-N 融合（多候选合成）、DICL（从历史数据动态检索上下文示例）等。

### Evaluation（评估）

评估模块使用启发式规则、LLM 裁判等多种方式，对单次推理结果或端到端工作流进行质量基准测试。评估结果不仅用于质量监控，更直接反馈到优化循环中，驱动 prompt 和模型的持续改进。

### Experimentation（实验）

实验模块为模型更新和 prompt 迭代提供了安全的灰度发布机制。内置 A/B 测试框架、流量路由策略、多级回退（fallback）和自动重试，确保任何变更都可以小范围验证后再全面推广。

## 整体架构

TensorZero 的整体架构可以概括为一条数据流水线：

```
客户端请求 → Gateway（路由、模板渲染、推理）→ 模型提供商
                ↓
        Observability（存储推理数据）
                ↓
        Evaluation（评估质量）
                ↓
        Optimization（优化 prompt/模型）
                ↓
        Experimentation（A/B 测试验证）→ 反馈至 Gateway 配置
```

Gateway 是运行时的核心组件，以 Rust 编写的高性能 HTTP 服务器形式运行。配置系统基于 TOML 文件，定义了 Function、Variant、Model、Provider 四层抽象层次。客户端可以通过官方的 Python SDK、Node SDK，或者任何兼容 OpenAI 协议的 SDK，甚至直接通过 HTTP API 接入。数据存储层支持 PostgreSQL 和 ClickHouse，分别适用于不同规模的部署场景。

## 为什么选择 Rust

在 `crates/gateway/src/main.rs` 中可以看到，Gateway 使用了 `mimalloc` 作为全局内存分配器，搭配 `axum` 异步 Web 框架和 `tokio` 运行时：

```rust
// 文件: crates/gateway/src/main.rs
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;
```

选择 Rust 不是技术炫耀，而是源于明确的工程需求。LLM Gateway 作为每一次推理请求的必经之路，其延迟开销直接叠加到用户感知的端到端延迟上。如果 Gateway 自身引入了几十毫秒的额外延迟，那么在延迟敏感的交互式场景中就会成为瓶颈。TensorZero 实现了小于 1 毫秒的 p99 延迟开销（在每秒超过一万次请求的压力下），这在 Python 或 Go 实现的网关中几乎不可能达到。

Rust 还带来了另外两个关键优势。首先是内存安全：项目的 `Cargo.toml` 中配置了 `unsafe_code = "forbid"`，从根本上杜绝了不安全的内存操作。其次是强大的类型系统：Rust 的枚举、trait 和生命周期机制让编译器承担了大量原本需要在运行时进行的校验工作。正如我们将在第四章中看到的，推理请求经历的多阶段类型变换完全依赖类型系统来保证正确性，这在动态类型语言中只能依靠单元测试和人工审查。

## 设计哲学

### 渐进式采用

TensorZero 的设计哲学是"按需取用，渐进采用"。用户可以从最简单的场景入手——仅将 TensorZero 当作一个高性能的 LLM API 网关使用，享受统一接口和回退机制带来的便利。随着需求的增长，可以逐步启用可观测性（连接数据库存储推理数据）、评估（配置自动化质量检测）、优化（使用高级推理策略）和实验（开启 A/B 测试）等能力。这种渐进式设计降低了初始采用门槛，同时保留了全面升级的空间。

### 结构化接口

与许多 LLM 框架使用自由文本接口不同，TensorZero 强制要求通过 JSON Schema 定义输入输出的结构。Function 分为 Chat 和 Json 两种类型，其中 Json 类型要求必须提供输出 Schema。这种结构化约束看似增加了前期配置成本，但为后续的自动化评估和优化奠定了不可替代的基础——只有当输入输出具有明确的结构定义时，系统才能自动生成评估指标、进行回归测试、比较不同 prompt 版本的效果。

### 工程严谨性

在工作空间的配置文件中，多达 30 条 Clippy deny 规则覆盖了从 `unwrap_used`（禁止使用可能导致 panic 的 unwrap）到 `large_futures`（防止异步函数占用过多栈空间）等方方面面。这种对代码质量的严格追求不仅是团队风格的体现，更是"工业级"定位的技术保障——当你的 Gateway 承载着数千 QPS 的生产流量时，任何一个未处理的 panic 都可能造成连锁故障。

## 本章小结

TensorZero 是一个用 Rust 构建的、面向生产的 LLM 应用基础设施，提供 Gateway、Observability、Optimization、Evaluation、Experimentation 五大核心能力。它以极致性能（小于 1ms p99 延迟）、结构化接口和渐进式采用为设计哲学，目标是让 LLM 应用像传统软件一样拥有成熟的工程化基础设施。下一章我们将深入仓库结构，了解这些能力在代码层面是如何组织的。
