## 第七章 HTTP Gateway

> 网关是系统的第一道也是最后一道关口。它不仅要处理请求路由，还要在高并发场景下优雅地管理连接——这恰恰是最容易被忽视的工程难题。

### 7.1 TensorzeroHttpClient：多池 HTTP/2 连接管理

TensorZero 的 HTTP 客户端不是简单的 `reqwest::Client` 封装，而是一个精心设计的多池连接管理器。理解其设计需要先了解一个关键限制：HTTP/2 协议允许在单个 TCP 连接上多路复用多个请求流，但服务端通过 `max_concurrent_streams` 参数限制了并发流的数量。

```rust
// 文件: crates/tensorzero-core/src/http.rs
pub struct TensorzeroHttpClient {
    clients: Arc<[OnceCell<LimitedClient>]>,
    fallback_client: Arc<LimitedClient>,
    global_outbound_http_timeout: Duration,
}
```

### 7.2 为什么需要 1024 个 Client 实例

核心问题在于 `reqwest` 的底层库 `hyper`：当协商了 HTTP/2 连接后，`reqwest::Client` 对同一个（host, port）只会维持一个 TCP 连接。如果并发请求数超过服务端的 `max_concurrent_streams` 限制（OpenAI、Anthropic、GCP Vertex 等主流 Provider 通常设为 100），`hyper` 会将后续请求排队等待。

```rust
// 文件: crates/tensorzero-core/src/http.rs
const MAX_NUM_CLIENTS: usize = 1024;
const CONCURRENCY_LIMIT: u8 = 100;
```

TensorZero 的解决方案是维护一个包含 1024 个 `LimitedClient` 的数组，每个 Client 跟踪自身的并发请求数。当请求到来时，`take_ticket` 方法遍历数组找到第一个未满的 Client：

```rust
// 文件: crates/tensorzero-core/src/http.rs
fn take_ticket(&self) -> LimitedClientTicket<'_> {
    for client_cell in self.clients.iter() {
        let client = match client_cell.get_or_try_init(|| {
            Ok::<_, Error>(LimitedClient {
                concurrent_requests: Arc::new(AtomicU8::new(0)),
                client: build_client(self.global_outbound_http_timeout)?,
            })
        }) { /* ... */ };
        let val = client.concurrent_requests.fetch_update(
            Ordering::SeqCst, Ordering::SeqCst,
            |val| if val < CONCURRENCY_LIMIT { Some(val + 1) } else { None },
        );
        if val.is_ok() {
            return LimitedClientTicket { client: CowNoClone::Borrowed(client), should_decrement: true };
        }
    }
    // 回退到无限制的 fallback_client
    // ...
}
```

这些 Client 是懒初始化的——通过 `OnceCell`，只有当并发请求真正需要时才会创建新的 `reqwest::Client`。这避免了启动时初始化 1024 个 Client 带来的数秒延迟。理论上最大并发量为 `1024 * 100 = 102,400`，足以覆盖绝大多数生产场景。

### 7.3 连接票据与生命周期管理

`LimitedClientTicket` 是连接管理的关键抽象。它通过 RAII 模式确保并发计数的正确性：

```rust
// 文件: crates/tensorzero-core/src/http.rs
impl Drop for LimitedClientTicket<'_> {
    fn drop(&mut self) {
        if self.should_decrement {
            self.client.concurrent_requests.fetch_sub(1, Ordering::SeqCst);
        }
    }
}
```

对于流式响应，票据的生命周期必须覆盖整个 SSE 流的读取过程。`TensorZeroEventSource` 通过持有一个 `LimitedClientTicket<'static>`（通过 `into_owned` 转换）来实现这一点，确保在流未完全消费前不会释放连接。

### 7.4 Axum 路由注册

Gateway 的路由注册采用了分层架构，从 `crates/gateway/src/routes/external.rs` 构建路由表：

```rust
// 文件: crates/gateway/src/routes/external.rs
pub fn build_otel_enabled_routes() -> (OtelEnabledRoutes, Router<AppStateData>) {
    let mut routes = vec![
        ("/inference", post(endpoints::inference::inference_handler)),
        ("/batch_inference", post(endpoints::batch_inference::start_batch_inference_handler)),
        ("/batch_inference/{batch_id}", get(endpoints::batch_inference::poll_batch_inference_handler)),
        ("/feedback", post(endpoints::feedback::feedback_handler)),
    ];
    routes.extend(build_openai_compatible_routes().routes);
    // ...
}
```

路由被分为两类：支持 OpenTelemetry 追踪的路由和不支持的路由。推理、反馈等核心端点纳入 OTEL 追踪，而 `/metrics`、`/status` 等运维端点则不需要。这种分离通过 `RouteHandlers` 结构体实现：

```rust
// 文件: crates/tensorzero-core/src/endpoints/mod.rs
pub struct RouteHandlers {
    pub routes: Vec<(&'static str, MethodRouter<AppStateData, Infallible>)>,
}
```

### 7.5 中间件与安全层

路由器的构建在 `crates/gateway/src/router.rs` 中完成，中间件按严格顺序叠加：

```rust
// 文件: crates/gateway/src/router.rs
let final_router = router
    .layer(axum::middleware::from_fn(add_version_header))
    .layer(DefaultBodyLimit::max(100 * 1024 * 1024))
    .layer(RequestDecompressionLayer::new())
    .layer(axum::middleware::from_fn_with_state(
        in_flight_requests_data.clone(),
        request_logging_middleware,
    ))
    .with_state(app_state.clone());
```

认证中间件采用了"反向排除"策略——默认所有路由都需要认证，只有 `/status`、`/health` 等明确列出的路由例外。这种设计比"逐路由添加认证"更安全，新增的端点默认就受到保护。

### 7.6 请求生命周期概览

一个典型的推理请求在 Gateway 中经历以下阶段：

1. **接入层**：请求解压（gzip/br/zstd）、Body 大小限制检查（100MB）、请求计数
2. **认证层**：API Key 验证（如果启用）
3. **版本标记**：响应头注入 `x-tensorzero-gateway-version`
4. **路由分发**：Axum 将请求路由到对应的 handler 函数
5. **业务处理**：进入推理、反馈等具体端点逻辑
6. **响应构建**：JSON 序列化或 SSE 流式输出

### 7.7 OpenAI 兼容端点

TensorZero 提供了 OpenAI 兼容的 API 接口，使得现有的 OpenAI SDK 可以直接对接：

```rust
// 文件: crates/tensorzero-core/src/endpoints/openai_compatible/mod.rs
pub fn build_openai_compatible_routes() -> RouteHandlers {
    RouteHandlers {
        routes: vec![
            ("/openai/v1/chat/completions", post(chat_completions_handler)),
            ("/openai/v1/embeddings", post(embeddings_handler)),
        ],
    }
}
```

这两个端点在内部会将 OpenAI 格式的请求转换为 TensorZero 的内部表示，复用相同的推理管线，然后将结果转换回 OpenAI 格式返回。

### 本章小结

TensorZero 的 HTTP Gateway 层解决了两个关键工程问题：通过多池 Client 架构绕过了 HTTP/2 并发流限制，在不修改底层库的情况下实现了高吞吐量；通过分层中间件和反向排除认证策略确保了安全性与可扩展性。Gateway 既提供了原生的 TensorZero API，也提供了 OpenAI 兼容接口，让现有应用的迁移成本降到最低。
