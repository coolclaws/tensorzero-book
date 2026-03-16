## 第十章 批量推理与嵌入

> 并非所有 AI 任务都需要实时响应。批量推理让大规模离线处理成为可能，而嵌入接口则为语义搜索和检索增强打开了大门。这两个端点共同拓展了 TensorZero 的能力边界。

### 10.1 批量推理端点：设计动机

单次推理适合实时对话场景，但当需要对数千条数据进行一致性评估、批量标注或数据增强时，逐条调用效率低下且成本高昂。TensorZero 的批量推理端点（`/batch_inference`）允许在一次请求中提交多条输入，利用 Provider 的批量 API 获取显著的成本折扣。

```rust
// 文件: crates/tensorzero-core/src/endpoints/batch_inference.rs
pub struct StartBatchInferenceParams {
    pub function_name: String,
    pub episode_ids: Option<BatchEpisodeIdInput>,
    pub inputs: Vec<Input>,
    pub params: BatchInferenceParams,
    pub variant_name: Option<String>,
    pub tags: Option<BatchTags>,
    #[serde(flatten)]
    pub dynamic_tool_params: BatchDynamicToolParams,
    pub output_schemas: Option<BatchOutputSchemas>,
    pub credentials: InferenceCredentials,
}
```

与单次推理的 `Params` 对比，核心区别在于所有可变参数都变成了向量形式。`inputs` 是输入列表，`episode_ids` 是对应的 episode ID 列表，`tags` 是标签列表。这种对齐设计确保每条推理都有独立的元数据。

### 10.2 BatchDynamicToolParams：批量工具配置

批量推理中，每条推理可以有不同的工具配置。`BatchDynamicToolParams` 将每个字段都包装为 `Option<Vec<Option<T>>>`：

```rust
// 文件: crates/tensorzero-core/src/tool/params.rs
pub struct BatchDynamicToolParams {
    pub allowed_tools: Option<Vec<Option<Vec<String>>>>,
    pub additional_tools: Option<Vec<Option<Vec<Tool>>>>,
    pub tool_choice: Option<Vec<Option<ToolChoice>>>,
    pub parallel_tool_calls: Option<Vec<Option<bool>>>,
    pub provider_tools: Option<Vec<Option<Vec<ProviderTool>>>>,
}
```

这三层 `Option` 的嵌套看似复杂，但每一层都有明确含义：最外层 `Option` 表示该字段是否在请求中出现；中间的 `Vec` 与输入列表一一对应；内层的 `Option` 允许部分推理使用默认配置。转换时会严格校验向量长度一致性：

```rust
// 文件: crates/tensorzero-core/src/tool/params.rs
if let Some(allowed_tools) = &allowed_tools
    && allowed_tools.len() != num_inferences
{
    return Err(ErrorDetails::InvalidRequest {
        message: format!(
            "allowed_tools vector length ({}) does not match \
             number of inferences ({})",
            allowed_tools.len(), num_inferences
        ),
    }.into());
}
```

### 10.3 批量推理的创建与轮询

批量推理采用异步模型——创建任务后通过轮询获取结果。路由定义清晰地展示了这两个阶段：

```rust
// 文件: crates/gateway/src/routes/external.rs
("/batch_inference", post(endpoints::batch_inference::start_batch_inference_handler)),
("/batch_inference/{batch_id}", get(endpoints::batch_inference::poll_batch_inference_handler)),
```

创建阶段的处理流程与单次推理类似，但有几个重要约束：

```rust
// 文件: crates/tensorzero-core/src/endpoints/batch_inference.rs
if config.gateway.relay.is_some() {
    return Err(Error::new(ErrorDetails::InvalidRequest {
        message: "start_batch_inference is not supported in relay mode".to_string(),
    }));
}
if !config.gateway.observability.writes_enabled() {
    return Err(Error::new(ErrorDetails::InvalidRequest {
        message: "Batch inference requires observability to be enabled...".to_string(),
    }));
}
```

批量推理不支持 Relay 模式（因为需要直接与 Provider 交互管理批量任务），且必须启用可观测性（需要数据库来存储批量任务状态和结果）。

### 10.4 Provider 批量支持

批量推理的核心价值来自 Provider 层面的支持。以 OpenAI 的 Batch API 为例，系统将多条请求打包为 JSONL 文件上传，然后轮询任务状态。`parse_jsonl_batch_file` 负责解析返回的结果文件：

```rust
// 文件: crates/tensorzero-core/src/providers/helpers.rs
pub async fn parse_jsonl_batch_file<T: DeserializeOwned, E: std::error::Error>(
    bytes: Result<Bytes, E>,
    JsonlBatchFileInfo {
        provider_type, raw_request, raw_response, file_id,
    }: JsonlBatchFileInfo,
    api_type: ApiType,
    mut make_output: impl FnMut(T) -> Result<ProviderBatchInferenceOutput, Error>,
) -> Result<ProviderBatchInferenceResponse, Error> {
    // 解析 JSONL 文件的每一行为批量推理结果
    // ...
}
```

整个批量流程是：创建请求 -> 写入数据库 -> 上传到 Provider -> 返回 batch_id -> 客户端轮询 -> 从 Provider 拉取结果 -> 更新数据库 -> 返回给客户端。数据库在这里扮演了状态机的角色，记录批量任务从创建到完成的每个阶段。

### 10.5 嵌入端点

嵌入（Embeddings）是另一类不需要生成文本的 AI 任务。TensorZero 通过独立的端点提供嵌入服务：

```rust
// 文件: crates/tensorzero-core/src/endpoints/embeddings.rs
pub struct EmbeddingsParams {
    pub input: EmbeddingInput,
    pub model_name: String,
    pub dimensions: Option<u32>,
    pub encoding_format: EmbeddingEncodingFormat,
    pub dryrun: Option<bool>,
    pub credentials: InferenceCredentials,
    pub cache_options: CacheParamsOptions,
    pub include_raw_response: bool,
}
```

与推理端点不同，嵌入端点直接通过 `model_name` 指定模型，不经过函数和变体层。这是因为嵌入模型通常不需要模板处理和实验分组——输入直接发给模型，输出就是向量。

嵌入函数的核心流程精简而高效：

```rust
// 文件: crates/tensorzero-core/src/endpoints/embeddings.rs
pub async fn embeddings(/* ... */) -> Result<EmbeddingResponse, Error> {
    let embedding_model = config.embedding_models
        .get(&params.model_name, config.gateway.relay.as_ref())
        .await?
        .ok_or_else(|| Error::new(ErrorDetails::ModelNotFound { /* ... */ }))?;
    let request = EmbeddingRequest {
        input: params.input,
        dimensions: params.dimensions,
        encoding_format: params.encoding_format,
    };
    let response = embedding_model
        .embed(&request, &params.model_name, &clients)
        .await?;
    // ...
}
```

嵌入也支持 Relay 模式——当配置了 Relay 时，请求直接转发到上游 TensorZero 实例。返回的 `EmbeddingResponse` 包含向量列表、使用量统计和可选的原始响应：

```rust
// 文件: crates/tensorzero-core/src/endpoints/embeddings.rs
pub struct EmbeddingResponse {
    pub embeddings: Vec<Embedding>,
    pub usage: Usage,
    pub model: String,
    pub tensorzero_raw_response: Option<Vec<RawResponseEntry>>,
}
```

### 10.6 OpenAI 兼容的嵌入端点

与推理端点一样，嵌入也提供 OpenAI 兼容接口：

```rust
// 文件: crates/tensorzero-core/src/endpoints/openai_compatible/mod.rs
("/openai/v1/embeddings", post(embeddings_handler)),
```

这使得使用 OpenAI Python SDK 的 `client.embeddings.create()` 可以直接指向 TensorZero Gateway，无需修改调用代码。

### 10.7 批量推理的数据存储

批量推理的状态和结果存储比单次推理复杂得多。每个批量任务需要跟踪：

- 任务元数据：batch_id、函数名、变体名、创建时间
- 各条推理的输入和配置
- 从 Provider 获取的中间状态（文件 ID、任务 ID 等）
- 最终的推理结果

`BatchModelInferenceRow` 和 `BatchRequestRow` 等类型定义了这些数据的存储格式。`BatchStatus` 枚举跟踪任务状态（创建、处理中、完成、失败），轮询端点根据状态决定是返回结果还是继续等待。

### 本章小结

批量推理和嵌入端点拓展了 TensorZero 的应用范围。批量推理通过异步创建-轮询模式和 Provider 原生批量 API 支持，实现了大规模离线处理的成本优化；嵌入端点以简洁的接口设计绕过了函数和变体层的复杂性，直接为语义搜索和向量数据库场景服务。两者都复用了核心的缓存、认证和可观测性基础设施，体现了 TensorZero 架构的良好复用性。
