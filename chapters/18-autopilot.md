# 第十八章 Autopilot 系统

> "工具不应是一次性的函数调用，而应是可靠的、可恢复的工作单元。" —— Autopilot 系统将 LLM 的工具调用能力与持久化任务执行框架结合，让 AI Agent 在面对失败、重启甚至进程崩溃时都能从断点恢复继续执行。本章将剖析从工具定义到持久化执行的完整技术栈。

## 18.1 Durable Tools 框架概览

`durable-tools` crate 是 Autopilot 的基础层，它在 `durable` crate 提供的通用持久化任务框架之上构建了面向 AI 工具调用的专用抽象。框架定义了两种截然不同的工具类型：

```rust
// 文件: crates/durable-tools/src/lib.rs
// Tool Types:
// - TaskTool: 持久化工具，作为完整的 durable task 运行
//             可调用其他工具、检查点进度、生成子任务
// - SimpleTool: 轻量工具，在 TaskTool 的 step() 中执行
//               不能调用其他工具，但可以访问数据库
```

为什么要区分这两种工具类型？这是工程复杂度与运行时开销之间的精心权衡。TaskTool 作为独立的持久化任务运行，拥有完整的生命周期管理能力——可以创建检查点保存中间状态，可以生成子任务实现工具间的编排，失败后可以从最近的检查点恢复。但这些能力伴随着显著的开销：每个 TaskTool 都需要在 PostgreSQL 中维护任务状态记录。SimpleTool 则在 TaskTool 的 `step()` 调用内同步执行，虽然也享受检查点保护（step 的结果会被持久化），但不需要独立的任务记录，适合简单的数据库查询、API 调用或计算操作。

### ToolMetadata trait：工具的身份证

所有工具都必须实现 `ToolMetadata` trait，它定义了工具的基本身份信息和类型约束：

```rust
// 文件: crates/durable-tools/src/tool_metadata.rs
pub trait ToolMetadata {
    type SideInfo;    // 隐藏参数，不暴露给 LLM
    type Output;      // 工具输出类型
    type LlmParams;   // LLM 可见的参数 schema

    fn name(&self) -> Cow<'static, str>;
    fn description(&self) -> Cow<'static, str>;
    // parameters_schema() 从 LlmParams 的 JsonSchema 自动派生
}
```

`SideInfo` 是一个巧妙的类型级设计。在许多实际场景中，工具需要接收 LLM 无法也不应该知道的信息——比如数据库凭证、用户身份令牌或内部配置参数。`SideInfo` 在任务创建时由调用方提供，与 `LlmParams` 一起传递给工具的 `execute` 方法，但不会出现在生成的 JSON Schema 中，因此对 LLM 完全不可见。不需要隐藏参数的工具只需设置 `type SideInfo = ()` 即可。参数的 JSON Schema 从 `LlmParams` 类型的 `schemars::JsonSchema` 实现自动派生，避免了手动编写和维护 schema 的负担。

## 18.2 TaskTool 与 SimpleTool 的执行模型

TaskTool 的执行方法接收一个可变的 `ToolContext` 引用，这是工具与持久化框架交互的唯一通道：

```rust
// 文件: crates/durable-tools/src/task_tool.rs
#[async_trait]
pub trait TaskTool: ToolMetadata {
    async fn execute(
        &self,
        llm_params: <Self as ToolMetadata>::LlmParams,
        side_info: <Self as ToolMetadata>::SideInfo,
        ctx: &mut ToolContext,
    ) -> ToolResult<<Self as ToolMetadata>::Output>;
}
```

SimpleTool 的接口类似，但有两个关键差异。首先它接收的是 `SimpleToolContext`（只提供数据库连接池的只读访问），而非完整的 `ToolContext`。其次它额外接收一个 `idempotency_key` 参数，用于确保幂等性。这种限制是有意为之的——SimpleTool 不能调用其他工具，不能创建子任务，不能执行持久化的 sleep 操作。这些限制简化了检查点恢复的语义：当一个包含 SimpleTool 调用的 step 需要重放时，系统可以安全地重新执行 SimpleTool 的逻辑而不用担心副作用。

## 18.3 ToolContext：检查点与工具编排

`ToolContext` 是 TaskTool 执行环境的核心，它封装了 durable 框架的 `TaskContext` 并添加了工具调用特有的功能：

```rust
// 文件: crates/durable-tools/src/context.rs
pub struct ToolContext<S: Clone + Send + Sync + 'static = ()> {
    task_ctx: TaskContext<ToolAppState<S>>,
    app_state: ToolAppState<S>,
    episode_id: Uuid,
    tool_call_counter: u32,
}
```

**检查点机制**通过 `step()` 方法实现。每次调用 `step()` 时，durable 框架首先检查持久化存储中是否存在该 step 名称对应的已保存结果。如果存在（说明之前的执行已经完成了这个 step），直接返回保存的结果而不重新执行闭包。如果不存在，则执行闭包并将结果持久化。这意味着如果任务在第三个 step 之后崩溃并重启，前三个 step 会被"快进"跳过，从第四个 step 开始恢复执行。`StepState` 参数允许在 step 之间传递状态，构建类似状态机的执行流程。

**工具编排**通过 `call_tool()` 方法实现。该方法接受工具名称和 JSON 格式的参数，在工具注册表中查找对应的工具定义，然后根据工具类型选择执行策略。对于 TaskTool，会创建一个子任务并返回异步句柄；对于 SimpleTool，在当前 step 内同步执行。`ToolHandle` 枚举统一了两种模式的返回值：

```rust
// 文件: crates/durable-tools/src/context.rs
pub enum ToolHandle {
    Async(TaskHandle<JsonValue>),  // TaskTool：异步子任务句柄
    Sync(JsonValue),               // SimpleTool：同步执行结果
}
```

`tool_call_counter` 字段为每次工具调用生成单调递增的唯一标识符，用于 durable 框架中的 step 命名和幂等性保证。`episode_id` 将所有工具调用关联到同一个 Episode 下，确保推理和反馈数据的完整追踪。

### ToolAppState：依赖注入容器

所有工具共享的应用状态通过 `ToolAppState` 结构体注入：

```rust
// 文件: crates/durable-tools/src/context.rs
pub struct ToolAppState<S = ()> {
    pool: PgPool,
    tool_registry: Arc<ToolRegistry>,
    t0_client: Arc<dyn TensorZeroClient>,
    extra_state: S,
}
```

泛型参数 `S` 允许用户在不修改框架代码的情况下注入额外的应用级状态。`TensorZeroClient` trait 抽象了与 TensorZero Gateway 的通信方式，支持两种实现：通过 HTTP 调用外部 Gateway 的 `http_gateway_client`，以及在同一进程内直接调用 Gateway handler 的 `EmbeddedClient`。嵌入式客户端避免了网络往返，在 Worker 和 Gateway 共部署时可以显著降低延迟。

## 18.4 ToolExecutor 与 ToolRegistry

`ToolExecutor` 是面向用户的顶层 API，将 durable 客户端和工具注册表封装为统一的操作接口：

```rust
// 文件: crates/durable-tools/src/executor.rs
pub struct ToolExecutor<S: Clone + Send + Sync + 'static = ()> {
    durable: DurableClient<S>,
    registry: Arc<ToolRegistry>,
}
```

Executor 使用 Builder 模式构建，在构建阶段完成数据库连接池初始化、队列配置和工具注册。注册分为 `register_task_tool_instance` 和 `register_simple_tool_instance` 两个方法，分别处理两种工具类型。注册表在 `build()` 调用后通过 `Arc` 冻结为不可变状态，之后所有 Worker 共享同一个注册表实例。这种设计消除了运行时修改注册表的并发风险。

`spawn_tool_by_name` 方法按名称在注册表中查找工具并向 durable 队列提交执行请求，`start_worker` 方法启动 Worker 开始消费队列中的任务。Worker 内部使用可配置的轮询间隔、声明超时和心跳机制确保任务不会因为 Worker 崩溃而永久丢失。

## 18.5 AutopilotWorker：面向生产的任务执行器

`autopilot-worker` crate 在通用的 `ToolExecutor` 之上构建了 Autopilot 专用的 Worker 实现：

```rust
// 文件: crates/autopilot-worker/src/worker.rs
pub struct AutopilotWorkerConfig {
    pub pool: PgPool,
    pub queue_name: String,
    pub t0_client: Arc<dyn TensorZeroClient>,
    pub default_max_attempts: u32,
    pub worker_options: WorkerOptions,
}
```

AutopilotWorker 通过 `ToolVisitor` 模式遍历并注册所有客户端定义的工具。客户端工具通过 `ClientSimpleToolWrapper` 和 `ClientTaskToolWrapper` 适配器包装为框架所需的 trait 对象。Worker 还自动注册 `AutoRejectToolCallTool`，它负责拒绝不在已注册工具集中的调用请求，防止 LLM 幻觉出不存在的工具名称导致任务无限等待。

队列名称默认为 `"autopilot"`，但可以通过环境变量 `TENSORZERO_AUTOPILOT_QUEUE_NAME` 进行覆盖。`default_max_attempts` 控制任务失败后的最大重试次数，`WorkerOptions` 则包含轮询间隔和声明超时等运行时参数。

## 18.6 AutopilotClient：HTTP 客户端与实时事件流

`autopilot-client` crate 提供与 Autopilot 服务交互的客户端实现，支持任务提交、事件监听和工具授权三大核心功能：

```rust
// 文件: crates/autopilot-client/src/client.rs
pub struct AutopilotClientBuilder {
    base_url: Option<Url>,
    api_key: Option<SecretString>,
    spawn_pool: Option<PgPool>,
    spawn_queue_name: String,
    tool_call_cache_capacity: u64,
    available_tools: Option<HashSet<String>>,
    tool_whitelist: Option<HashSet<String>>,
    // ...
}
```

客户端使用 Builder 模式配置，支持自定义 API 端点、认证密钥、超时时间和工具白名单。任务提交通过 `SpawnClient` 直接向 PostgreSQL 的 durable 队列插入任务记录。事件监听通过 SSE（Server-Sent Events）协议实现，使用 `reqwest_sse_stream` 库将 HTTP 长连接转换为类型化的异步 `Stream<Item = StreamUpdate>`。`tool_call_cache` 使用 `moka` 库实现高性能缓存，默认容量 256 条、存活时间一小时，避免对同一工具调用的重复授权查询。`reject_missing_tool` 模块在事件流中检测到不在 `available_tools` 集合中的工具调用请求时，自动向服务端提交拒绝响应，确保任务不会因为客户端不支持某个工具而无限挂起。

## 本章小结

Autopilot 系统通过精心设计的三层架构实现了持久化的 AI Agent 工具执行能力。底层的 `durable-tools` 框架提供了 TaskTool 与 SimpleTool 的二元抽象和基于 step 的检查点机制，在可靠性与性能之间提供了灵活的选择。中间层的 `autopilot-worker` 构建了面向生产的任务执行器，通过 Visitor 模式批量注册工具并自动处理未知工具调用。顶层的 `autopilot-client` 提供了流式事件消费和智能工具授权能力。`SideInfo` 的类型级隔离、`ToolHandle` 的统一句柄设计和 `ToolAppState` 的泛型扩展点，共同构成了一个既类型安全又高度可扩展的工具执行框架。
