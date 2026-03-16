# 第十九章 可观测性与认证

> "系统的可靠性不仅取决于正确运行时的表现，更取决于出错时的可见性。" —— 可观测性和认证是生产环境中不可或缺的两根支柱。TensorZero 通过 OpenTelemetry 集成和自定义的 overhead 追踪层提供深度可观测性，通过基于 API Key 的 Axum 中间件保障接口安全。本章将剖析这两个生产就绪子系统的设计思路和实现细节。

## 19.1 OpenTelemetry 集成：分布式追踪与指标导出

TensorZero 的可观测性架构围绕三个相互关联的系统构建：Rust 的 `tracing` 库提供结构化日志和 span 管理，`tracing-opentelemetry` 桥接层将 span 数据导出为 OpenTelemetry 格式，`metrics` 库配合 Prometheus 导出器提供聚合指标。

```rust
// 文件: crates/tensorzero-core/src/observability/mod.rs
// 主要入口：
// * setup_observability - 注册全局 Tracing subscriber，
//   附带（初始禁用的）OpenTelemetry 层
// * ObservabilityHandle - 处理延迟的追踪配置和 OTLP 关闭
// * setup_metrics - 构建 Prometheus 指标导出器
```

这里有一个有趣的"先有鸡还是先有蛋"的问题：`tracing` 必须在配置文件解析之前就初始化，否则解析过程中产生的警告和错误日志会丢失；但 OTLP 导出的配置项（端点地址、采样率等）本身存储在配置文件中，只有解析完成后才能获取。`ObservabilityHandle` 通过一种巧妙的两阶段初始化解决了这个问题：首先注册一个附带已禁用 OpenTelemetry 层的全局 subscriber，然后在配置文件解析完成后通过回调方法启用和配置 OTLP 导出。这样，早期的日志通过标准的 tracing 输出捕获，而后期的追踪数据则可以通过 OTLP 协议发送到 Jaeger、Grafana Tempo 等外部系统。

### 自定义 Header 转发机制

TensorZero 支持在请求级别注入追踪元数据。客户端可以在 HTTP 请求中附加以 `tensorzero-otlp-traces-extra-header-` 为前缀的自定义 Header，这些 Header 会被转发到 OTLP 导出端点。类似地，`tensorzero-otlp-traces-extra-resource-` 前缀的 Header 会作为资源属性添加到 span 中。`tensorzero_tracing_middleware` 中间件负责检测和验证这些前缀——它会尝试将 Header 值解析为合法的 `tonic::metadata::MetadataMap`，解析失败的请求会被直接拒绝。这种设计让用户可以在不修改 Gateway 配置的情况下关联外部系统的追踪上下文，例如将前端请求的 trace ID 传播到 LLM 调用的追踪链中。

## 19.2 请求日志：ConnectionDropGuard 与精确延迟测量

请求级别的可观测性由一个精心设计的中间件实现。核心数据结构 `ConnectionDropGuard` 使用 RAII 模式确保请求指标在任何退出路径下都能被正确记录：

```rust
// 文件: crates/tensorzero-core/src/observability/request_logging.rs
struct ConnectionDropGuard {
    count_per_route: Arc<AtomicU32>,
    latency_span: Option<Span>,
    request_logging_data: Option<HttpMetricData>,
    span: Span,
    start_time: Instant,
    finished_with_latency: Cell<Option<Duration>>,
    status: Option<StatusCode>,
}
```

这个结构体中的每个字段都有明确的职责。`count_per_route` 使用原子整数追踪每个路由的当前并发请求数——在请求开始时递增，在 `Drop` 实现中递减，确保即使请求因为客户端断开连接而异常终止也不会导致计数器泄漏。`start_time` 记录请求开始的精确时刻，而 `finished_with_latency` 通过 `Cell` 包装实现内部可变性，在 `mark_finished()` 调用时（通常在响应体发送完毕后）捕获精确的客户端感知延迟。

这里的关键设计决策是区分"span 持续时间"和"客户端感知延迟"。一个推理请求的 tracing span 可能因为后台异步任务（ClickHouse 数据写入、速率限制状态更新等）而持续远超响应体发送完成的时间。但用户真正关心的延迟指标是从发送请求到收到完整响应的时间。`finished_with_latency` 字段精确捕获了这个时间窗口，并将其传递给 overhead 追踪系统进行进一步分析。

## 19.3 Overhead Tracking：精确分离内部与外部耗时

`OverheadTimingLayer` 是 TensorZero 可观测性体系中最独特的组件。它通过 tracing 的 Layer 机制，在不修改任何业务逻辑代码的情况下，自动计算每个请求中 TensorZero 自身的处理开销：

```rust
// 文件: crates/tensorzero-core/src/observability/overhead_timing.rs
pub struct OverheadTimingLayer { _private: () }

pub const TENSORZERO_TRACK_OVERHEAD_ATTRIBUTE_NAME: &str =
    "tensorzero.overhead.track";
pub const TENSORZERO_EXTERNAL_SPAN_ATTRIBUTE_NAME: &str =
    "tensorzero.overhead.external_span";
```

整个 overhead 计算通过两个 span 属性驱动。在顶层请求处理 span 上标记 `tensorzero.overhead.track`，在所有外部 HTTP 调用的 span 上标记 `tensorzero.overhead.external_span`。当外部 span 关闭时，Layer 的 `on_close` 回调将该 span 的时间区间记录到父级追踪 span 的 `OverheadSpanData` 中。最终调用 `set_inference_latency_and_record` 时，从总延迟中减去所有外部时间区间的合并长度，得到 overhead 值。

并行外部调用的正确处理是这个系统的技术亮点。当 `best_of_n` 变体并发调用多个候选模型时，多个外部 span 的时间区间可能存在重叠。`DisjointIntervals` 数据结构维护一组互不重叠的时间区间集合——每当新增一个区间时，自动与已有区间合并重叠部分。这确保了重叠的外部调用不会被重复计算。例如三个候选调用从时刻零到时刻五、从时刻一到时刻八、从时刻二到时刻七同时运行，合并后的外部时间为零到八共八个时间单位，而非三个调用时长之和。

overhead 指标以 `tensorzero_inference_latency_overhead_seconds` 的 histogram 形式暴露给 Prometheus。如果由于测量精度问题导致排除的外部时间超过了总延迟（理论上不应该发生但实际可能出现微小误差），系统会将 overhead 安全地 clamp 到零并输出警告日志，而不是产生负数或 panic。这种防御性编程体现了生产级系统对异常情况的严谨处理。

## 19.4 tensorzero-auth：API Key 设计与验证

`tensorzero-auth` crate 实现了完整的 API Key 认证体系。密钥格式为 `sk-t0-<public_id>-<long_key>`，其中各部分有严格的长度和字符限制：

```rust
// 文件: crates/tensorzero-auth/src/key.rs
pub struct TensorZeroApiKey {
    pub public_id: String,       // 12 位字母数字
    pub hashed_long_key: SecretString, // SHA-256 哈希后的密钥
}
```

`public_id` 是密钥的可读标识符（12 位字母数字字符），用于日志记录和追踪，即使泄露也不会危及安全。`long_key` 是实际的密钥部分（48 位字母数字字符），`parse()` 方法在解析后立即使用 SHA-256 进行单向哈希，原始密钥不会被存储在内存中。`secure_fresh_api_key()` 使用操作系统提供的密码学安全随机数生成器生成新密钥，通过 `rand::rng()` 获取经过操作系统熵池播种的随机源，确保生成的密钥具有足够的随机性。

### Axum 认证中间件

认证逻辑通过 Axum 中间件注入到请求处理管线中，采用"默认认证、白名单豁免"的安全策略：

```rust
// 文件: crates/tensorzero-auth/src/middleware.rs
pub struct TensorzeroAuthMiddlewareStateInner {
    pub unauthenticated_routes: &'static [&'static str],
    pub auth_cache: Option<Cache<String, AuthResult>>,
    pub pool: Option<sqlx::PgPool>,
    pub error_json: bool,
    pub base_path: Option<String>,
}
```

中间件首先检查当前路由是否在 `unauthenticated_routes` 白名单中。这种"默认保护"策略比"默认开放、逐路由添加保护"更安全——如果开发者新增了一个路由但忘记添加认证，该路由会自动受到保护，而不是暴露在外。

认证流程提取 `Authorization: Bearer <key>` 头部，解析密钥格式后在 PostgreSQL 中查找匹配记录。为了降低频繁认证的数据库压力，系统使用 `moka::sync::Cache` 缓存认证结果。缓存键由 `public_id` 和 `hashed_long_key` 的组合构成——这个设计选择对安全至关重要。如果仅使用 `public_id` 作为缓存键，攻击者可以构造一个具有相同 `public_id` 但不同 `long_key` 的伪造密钥，利用缓存命中绕过密钥验证。组合缓存键确保了每个唯一的完整密钥都有独立的缓存条目。

即使缓存命中，中间件仍会重新检查密钥的过期时间。因为缓存条目可能在密钥过期之前被存储，如果不进行二次检查，已过期的密钥可能在缓存存活期内继续被认为有效。`AuthResult` 枚举清晰地区分了四种认证结果：`Success`（成功）、`Disabled`（已禁用，附带禁用时间）、`Expired`（已过期，附带过期时间）和 `MissingKey`（密钥不存在）。认证成功后，`RequestApiKeyExtension` 被插入请求扩展中，下游的限流和审计逻辑可以通过它获取密钥信息。

中间件还支持 OpenAI 兼容路由的错误格式——当请求路径匹配 `/openai/v1` 前缀时，错误响应会以 OpenAI 格式（`{"error": {"message": "..."}}`）返回。

## 19.5 Rate Limiting 与认证的集成

速率限制与认证系统紧密协作。`ScopeInfo` 结构体携带请求标签和可选的 API Key 信息，作为限流决策的上下文。限流配置存储在 `Config.rate_limiting` 中，由 `RateLimitingManager` 统一管理。当启用 API Key 认证时，限流可以按密钥粒度进行——不同的 API Key 拥有独立的速率配额。

限流检查在推理路径中通过 `InferenceClients.rate_limiting_manager` 在模型调用之前执行，被限流的请求会收到明确的错误响应而非被静默丢弃。限流状态的更新则通过 `deferred_tasks` 异步完成——推理响应返回后，限流计数器的更新作为后台任务执行，避免增加请求的响应延迟。分布式部署场景下，限流状态通过 PostgreSQL 实现跨实例共享。

## 本章小结

TensorZero 的可观测性系统通过三层架构提供了从宏观到微观的完整洞察能力：Prometheus 指标提供聚合视图和告警基础，OpenTelemetry 追踪提供请求级的调用链详情，自定义的 Overhead Tracking 精确分离了网关内部处理与外部 API 调用的耗时，帮助运维团队识别性能瓶颈。认证系统采用"默认安全"的设计哲学——白名单豁免、组合缓存键、过期时间二次检查——在每个可能的攻击面上都做了防御性处理。限流机制与认证深度集成，支持按密钥粒度的配额管理和异步状态更新。
