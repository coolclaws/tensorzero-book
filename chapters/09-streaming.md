## 第九章 流式推理

> 流式响应不只是"逐字输出"那么简单。它涉及 SSE 协议、首包验证、Chunk 聚合、错误恢复等多个层次的工程挑战。TensorZero 的流式架构在保持 API 简洁性的同时，应对了这些复杂性。

### 9.1 SSE 流式输出架构

TensorZero 使用 Server-Sent Events（SSE）协议实现流式推理。当客户端在请求中设置 `stream: true`，推理端点返回的不是单个 JSON 响应，而是一个 SSE 事件流：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
match data.output {
    InferenceOutput::NonStreaming(response) => Json(response).into_response(),
    InferenceOutput::Streaming(stream) => {
        let event_stream = prepare_serialized_events(stream, include_raw_response);
        Sse::new(event_stream)
            .keep_alive(axum::response::sse::KeepAlive::new())
            .into_response()
    }
}
```

`KeepAlive` 确保长时间无数据时连接不被中间代理断开。`InferenceStream` 类型定义为 `Pin<Box<dyn FusedStream<Item = Result<InferenceResponseChunk, Error>> + Send>>`，其中 `FusedStream` trait 保证流在结束后不会被重复 poll。

### 9.2 Chunk 类型体系

流式推理的每一个数据块都是 `InferenceResultChunk` 枚举，对应两种函数类型：

```rust
// 文件: crates/tensorzero-core/src/inference/types/streams.rs
pub enum InferenceResultChunk {
    Chat(ChatInferenceResultChunk),
    Json(JsonInferenceResultChunk),
}
```

Chat 类型的 Chunk 包含内容块列表、使用量和原始响应：

```rust
// 文件: crates/tensorzero-core/src/inference/types/streams.rs
pub struct ChatInferenceResultChunk {
    pub content: Vec<ContentBlockChunk>,
    pub usage: Option<Usage>,
    pub raw_usage: Option<Vec<RawUsageEntry>>,
    pub raw_response: Option<Vec<RawResponseEntry>>,
    pub provider_latency: Option<Duration>,
    pub raw_chunk: String,
    pub finish_reason: Option<FinishReason>,
    pub aggregated_response: Option<Vec<ContentBlockChatOutput>>,
}
```

`provider_latency` 记录的是从发出请求到收到该 Chunk 的时间（不是从 TensorZero 请求开始的时间），用于精确的性能分析。`aggregated_response` 只在流的最后一个 Chunk 中填充（当 `include_aggregated_response` 为 true 时），让客户端无需自己聚合。

### 9.3 ContentBlockChunk：流式内容的原子单元

每个 Chunk 中的内容被细分为四种类型：

```rust
// 文件: crates/tensorzero-core/src/inference/types/streams.rs
pub enum ContentBlockChunk {
    Text(TextChunk),
    ToolCall(ToolCallChunk),
    Thought(ThoughtChunk),
    Unknown(UnknownChunk),
}
```

`Text` 是最常见的文本增量。`ToolCall` 携带工具调用参数的增量片段。`Thought` 对应推理模型（如 Claude 的 extended thinking）输出的思维链。`Unknown` 则是兜底类型，保留 Provider 返回的未知格式数据。

每个 Chunk 都带有一个 `id` 字段，用于在聚合阶段将相同 id 的增量合并为完整的内容块。这种基于 id 的合并策略允许 Provider 以任意顺序交错发送不同内容块的片段。

### 9.4 流式错误处理

Provider 的 SSE 流可能在任何时刻出错。`convert_stream_error` 函数将底层的 `ReqwestSseStreamError` 转化为 TensorZero 的错误类型：

```rust
// 文件: crates/tensorzero-core/src/providers/helpers.rs
pub async fn convert_stream_error(
    raw_request: String,
    provider_type: String,
    api_type: ApiType,
    e: reqwest_sse_stream::ReqwestSseStreamError,
    request_id: Option<&str>,
) -> Error {
    match e {
        ReqwestSseStreamError::InvalidStatusCode(_, resp)
        | ReqwestSseStreamError::InvalidContentType(_, resp) => {
            let raw_response = resp.text().await.ok();
            ErrorDetails::FatalStreamError { /* ... */ }.into()
        }
        ReqwestSseStreamError::ReqwestError(inner) => {
            let message = if inner.is_timeout() {
                "Request timed out due to `gateway.global_outbound_http_timeout_ms`..."
            } else { /* ... */ };
            ErrorDetails::FatalStreamError { /* ... */ }.into()
        }
        ReqwestSseStreamError::SseError(_) => {
            ErrorDetails::InferenceServer { /* ... */ }.into()
        }
    }
}
```

错误被分为"致命"和"非致命"两类。HTTP 状态码错误和内容类型错误是致命的——流将立即终止，避免无限等待一个已经断开的连接。SSE 解析错误则被视为非致命，可能允许继续读取后续事件。超时错误会附带配置提示，引导用户调整 `global_outbound_http_timeout_ms` 参数。

### 9.5 Chunk 聚合

流结束后，TensorZero 需要将所有 Chunk 聚合为完整的推理结果用于数据库存储。`collect_chunks` 函数执行这一任务：

```rust
// 文件: crates/tensorzero-core/src/inference/types/streams.rs
pub async fn collect_chunks(args: CollectChunksArgs) -> Result<InferenceResult, Error> {
    let mut blocks: IndexMap<(ContentBlockOutputType, String), ContentBlockOutput> =
        IndexMap::new();
    let raw_response = raw_response.unwrap_or_else(|| {
        value.iter()
            .map(InferenceResultChunk::raw_chunk)
            .filter(|s| !s.is_empty())
            .collect::<Vec<&str>>()
            .join("\n")
    });
    // ...
}
```

聚合使用 `IndexMap` 保持内容块的插入顺序，同时按 `(类型, id)` 元组对同类内容进行合并。这意味着如果文本块和思维链块交错出现，最终结果会将所有文本合并在一起、所有思维链合并在一起，但保持各类型首次出现时的相对顺序。

### 9.6 流式与非流式的代码路径差异

推理端点的 `InferenceOutput` 枚举明确区分了两种路径：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
pub enum InferenceOutput {
    NonStreaming(InferenceResponse),
    Streaming(InferenceStream),
}
```

两种路径在以下方面存在显著差异：

- **响应时机**：非流式等待完整结果后返回；流式在首个 Chunk 可用时即开始传输
- **数据库写入**：非流式可以直接构建完整的数据库记录；流式需要在流结束后通过 `collect_chunks` 聚合再写入
- **错误处理**：非流式的错误直接返回 HTTP 错误码；流式的错误作为 SSE 事件发送，因为 HTTP 状态码 200 已经发出
- **成本计算**：非流式直接从完整响应中提取 usage；流式需要在最后一个 Chunk 中收集或跨 Chunk 累加

### 9.7 OpenAI 兼容的流式端点

OpenAI 兼容端点（`/openai/v1/chat/completions`）也支持流式输出：

```rust
// 文件: crates/tensorzero-core/src/endpoints/openai_compatible/mod.rs
pub fn build_openai_compatible_routes() -> RouteHandlers {
    RouteHandlers {
        routes: vec![
            ("/openai/v1/chat/completions", post(chat_completions_handler)),
            // ...
        ],
    }
}
```

该端点将 TensorZero 内部的 `InferenceResultChunk` 转换为 OpenAI 格式的 SSE 事件（`data: {...}\n\n`），并在流结束时发送 `data: [DONE]` 标记。这使得现有的 OpenAI SDK（包括 Python、TypeScript 等）可以直接消费 TensorZero 的流式响应，无需任何客户端修改。

### 本章小结

TensorZero 的流式推理架构在三个层面做了精心设计：数据层面，`ContentBlockChunk` 的 id 机制支持灵活的内容交错与合并；错误层面，致命与非致命错误的区分避免了无效等待；兼容层面，内部流式格式到 OpenAI SSE 格式的转换确保了生态兼容性。流式推理不仅提升了用户体验（首字延迟更低），也为后续的成本计算和数据持久化提供了完整的 Chunk 聚合机制。
