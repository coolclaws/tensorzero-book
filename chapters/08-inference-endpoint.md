## 第八章 推理端点

> 推理是 TensorZero 的核心使命。一个看似简单的 `/inference` 请求背后，是参数验证、变体选择、缓存查找、Provider 调用、数据持久化等多个阶段的精密协作。

### 8.1 Params 结构体：推理请求的全貌

推理端点接收的参数通过 `Params` 结构体定义，它包含了三十余个字段，覆盖了推理请求的方方面面：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
pub struct Params {
    pub function_name: Option<String>,
    pub model_name: Option<String>,
    pub episode_id: Option<Uuid>,
    pub namespace: Option<Namespace>,
    pub input: Input,
    pub stream: Option<bool>,
    pub params: InferenceParams,
    pub variant_name: Option<String>,
    pub dryrun: Option<bool>,
    pub internal: bool,
    pub tags: HashMap<String, String>,
    #[serde(flatten)]
    pub dynamic_tool_params: DynamicToolParams,
    pub output_schema: Option<Value>,
    pub cache_options: CacheParamsOptions,
    pub credentials: InferenceCredentials,
    pub include_raw_response: bool,
    pub include_raw_usage: bool,
    pub include_aggregated_response: bool,
    pub extra_body: UnfilteredInferenceExtraBody,
    pub extra_headers: UnfilteredInferenceExtraHeaders,
    // ...
}
```

其中 `function_name` 和 `model_name` 是互斥的——前者指定预配置的函数，后者使用默认函数直接调用模型。`dynamic_tool_params` 通过 `#[serde(flatten)]` 展平到请求体顶层，让工具参数的传递更加自然。

为什么需要这么多参数？因为 TensorZero 的推理请求不只是"给模型发一条消息"，它还承载了实验分组（`namespace`）、数据追踪（`episode_id`、`tags`）、工具配置（`dynamic_tool_params`）、缓存控制（`cache_options`）等横切关注点。

### 8.2 请求处理全流程

`inference` 函数是整个推理流程的编排器，代码长达近四千行。其核心流程可以归纳为以下阶段：

**第一阶段：验证与准备**

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
validate_tags(&params.tags, params.internal)?;
let episode_id = params.episode_id.unwrap_or_else(Uuid::now_v7);
let (function, function_name) = find_function(&params, &config).await?;
function.validate_inference_params(&params).await?;
validate_inference_filters(&params.extra_body, &params.extra_headers, /* ... */).await?;
```

系统首先验证标签（禁止外部请求使用 `tensorzero::` 前缀）、生成推理 ID（UUIDv7 确保时间有序）、查找函数配置并验证输入格式。

**第二阶段：工具配置与变体准备**

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
let tool_config = function.prepare_tool_config(
    params.dynamic_tool_params, &config.tools
)?;
let needs_sampling = prepare_candidate_variants(
    &mut candidate_variants, /* ... */
)?;
```

工具配置将静态工具与动态工具合并。变体准备阶段确定是否需要通过实验系统采样——如果客户端指定了具体变体（`variant_name`），则跳过采样直接使用。

**第三阶段：变体选择与推理执行**

当需要采样时，系统进入一个 while 循环，不断尝试直到成功或所有变体耗尽：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
while !candidate_variants.is_empty() {
    let (variant_name, variant) = function
        .experimentation_for_namespace(namespace)
        .sample(&function_name, episode_id, &mut candidate_variants, /* ... */)
        .await;
    let result = Box::pin(infer_variant(/* ... */)).await;
    match result {
        Ok(output) => return Ok(/* ... */),
        Err(e) => {
            variant_errors.insert(variant_name, e);
            continue;
        }
    }
}
Err(ErrorDetails::AllVariantsFailed { errors: variant_errors }.into())
```

这种设计实现了自动容错——如果一个变体（或其背后的 Provider）出错，系统自动尝试下一个变体。`IndexMap` 保持了错误的插入顺序，最终报错时能清晰展示每个变体的失败原因。

### 8.3 缓存系统

TensorZero 的缓存系统通过 `CacheManager` 抽象，支持多种后端：

```rust
// 文件: crates/tensorzero-core/src/cache.rs
pub struct CacheManager {
    client: Arc<dyn CacheQueries>,
}
```

缓存后端的选择遵循明确的优先级规则。当 `cache_config.backend` 为 `Auto` 时：ClickHouse 为主存储则使用 ClickHouse 缓存，Postgres 为主存储则使用 Valkey 缓存。用户也可以显式指定后端，或完全禁用缓存。

缓存键基于模型推理请求的内容哈希（blake3），确保相同输入得到相同结果。缓存命中时，推理结果直接返回，跳过 Provider 调用，显著降低延迟和成本。

### 8.4 后台数据库写入

推理结果的持久化是异步非阻塞的。TensorZero 使用 `TaskTracker`（来自 `tokio-util`）管理后台写入任务：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
let inference_clients = InferenceClients {
    // ...
    deferred_tasks,
    // ...
};
```

`TaskTracker` 跟踪所有进行中的后台任务，在 Gateway 优雅关闭时等待这些任务完成，确保不丢失数据。推理响应在数据库写入完成前就已返回给客户端，这是 TensorZero 实现低延迟的关键。

写入的目标取决于 `PrimaryDatastore` 配置——ClickHouse 或 Postgres。两种后端使用相同的 `DelegatingDatabaseConnection` 抽象，上层代码无需关心具体存储。

### 8.5 Dry-run 模式

`dryrun` 参数提供了一种"只执行不记录"的模式：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
let dryrun = params.dryrun.unwrap_or(false);
if params.internal_dynamic_variant_config.is_some() && !dryrun {
    return Err(ErrorDetails::InvalidRequest {
        message: "If `internal_dynamic_variant_config` is used, \
                  `dryrun` must also be set to true".to_string(),
    }.into());
}
```

Dry-run 模式下，推理正常执行但结果不写入数据库，请求计数器也不递增。这对于调试、测试、以及使用动态变体配置的内部工具（如优化器）至关重要。动态变体配置必须配合 dry-run 使用，防止未经验证的配置污染生产数据。

### 8.6 InferenceMetadata：推理的完整上下文

每次推理产生的元数据通过 `InferenceMetadata` 结构捕获：

```rust
// 文件: crates/tensorzero-core/src/endpoints/inference.rs
struct InferenceMetadata {
    pub function_name: String,
    pub variant_name: String,
    pub episode_id: Uuid,
    pub inference_id: Uuid,
    pub input: Arc<LazyResolvedInput>,
    pub model_name: Arc<str>,
    pub model_provider_name: Arc<str>,
    pub raw_request: String,
    pub raw_response: Option<String>,
    pub tags: HashMap<String, String>,
    pub tool_config: Option<ToolCallConfig>,
    pub cached: bool,
    pub cost_config: Option<CostConfig>,
    // ...
}
```

这个结构记录了推理的全部上下文，包括使用了哪个模型和 Provider、原始请求和响应、是否命中缓存、成本配置等。这些信息不仅用于数据库持久化，也为后续的反馈关联、成本计算和可观测性提供了基础。

### 本章小结

推理端点是 TensorZero 中最复杂的单一端点，其设计体现了三个核心原则：通过变体循环实现自动容错，任何单点故障都不会导致请求失败；通过异步写入实现低延迟，数据持久化不阻塞响应返回；通过 dry-run 模式实现安全调试，让开发和测试流程与生产环境完全隔离。这些机制共同确保了推理流程的可靠性和性能。
