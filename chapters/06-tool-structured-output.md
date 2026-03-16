## 第六章 Tool 与结构化输出

> 大语言模型的真正威力不在于生成文本，而在于与外部世界交互。Tool Calling 是连接模型与现实的桥梁，而结构化输出则是确保这座桥梁稳固的基石。

### 6.1 ToolCallConfig：推理时的工具配置核心

在 TensorZero 中，每一次推理请求都可能涉及不同的工具组合。`ToolCallConfig` 是推理时传递给 Provider 的核心配置结构，它决定了 LLM 可以调用哪些工具、以何种方式调用。

```rust
// 文件: crates/tensorzero-core/src/tool/config.rs
pub struct ToolCallConfig {
    pub(crate) static_tools_available: Vec<FunctionToolConfig>,
    pub(crate) dynamic_tools_available: Vec<FunctionToolConfig>,
    pub provider_tools: Vec<ProviderTool>,
    pub openai_custom_tools: Vec<OpenAICustomTool>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: Option<bool>,
    pub allowed_tools: AllowedTools,
}
```

为什么将工具分为 `static_tools_available` 和 `dynamic_tools_available` 两个列表？这源自 TensorZero 对工具来源的严格区分。静态工具在配置文件中定义，启动时编译 JSON Schema；动态工具则由客户端在推理请求中携带，运行时才知道其内容。分开存储让系统能精确追踪工具来源，同时在数据库持久化时保留这一语义。

### 6.2 FunctionToolConfig 枚举：四种工具配置形态

工具在 TensorZero 内部有四种存在形态，体现了不同的生命周期和用途：

```rust
// 文件: crates/tensorzero-core/src/tool/config.rs
pub enum FunctionToolConfig {
    Static(Arc<StaticToolConfig>),
    Dynamic(DynamicToolConfig),
    Implicit(ImplicitToolConfig),
    DynamicImplicit(DynamicImplicitToolConfig),
}
```

`Static` 使用 `Arc` 包裹，因为静态工具在整个进程生命周期中被多个推理请求共享，避免重复分配。`Dynamic` 是客户端通过 `additional_tools` 传入的运行时工具。`Implicit` 和 `DynamicImplicit` 则是 TensorZero 独创的"隐式工具"机制，后文将详细讨论。

每种变体都实现了 `validate_arguments`、`name`、`description` 等统一接口，使得上层代码无需关心工具的具体来源。

### 6.3 JSONSchema 封装与懒编译

JSON Schema 验证是工具系统的性能关键路径。TensorZero 设计了一个精巧的 `JSONSchema` 封装层：

```rust
// 文件: crates/tensorzero-core/src/jsonschema_util.rs
pub struct JSONSchema {
    pub value: Value,
    #[serde(skip)]
    compiled: Arc<OnceCell<Validator>>,
}
```

这里的设计意图值得深入理解。`compiled` 字段使用 `Arc<OnceCell<Validator>>`，实现了懒编译与线程安全共享的统一。系统提供了两种编译路径：

- **同步编译** `compile()`：在配置加载阶段调用，此时没有 tokio 运行时，直接编译并存储验证器。
- **后台编译** `compile_background()`：在推理时创建动态工具使用，调用后立即返回，在后台 tokio 任务中完成编译。

```rust
// 文件: crates/tensorzero-core/src/jsonschema_util.rs
pub fn compile_background(schema: Value) -> Self {
    let this = Self::new_lazy(schema);
    let this_clone = this.clone();
    spawn_ignoring_shutdown(async move {
        let _ = this_clone.get_or_init_compiled().await;
    });
    this
}
```

这种双轨策略确保了启动时的确定性校验（配置错误立即暴露）和运行时的低延迟（Schema 编译与 LLM 推理并行进行，当需要验证 tool call 参数时，编译通常已完成）。

### 6.4 JsonMode 与结构化输出策略

对于 JSON 类型的函数，TensorZero 支持四种输出模式：

```rust
// 文件: crates/tensorzero-core/src/variant/mod.rs
pub enum JsonMode {
    Off,
    On,
    Strict,
    Tool,
}
```

`Off` 表示不强制 JSON 输出，依赖模型自觉。`On` 向 Provider 传递 `response_format: json_object` 提示。`Strict` 要求 Provider 使用严格的 JSON Schema 约束（如 OpenAI 的 Structured Outputs）。`Tool` 则是最有趣的模式——它将 JSON Schema 伪装成 tool call。

### 6.5 Implicit Tool 机制：Schema 到 Tool 的转化

当 `JsonMode` 为 `Tool` 时，TensorZero 会创建一个名为 `respond` 的隐式工具，其参数 Schema 就是函数的输出 Schema：

```rust
// 文件: crates/tensorzero-core/src/tool/mod.rs
pub const IMPLICIT_TOOL_NAME: &str = "respond";
pub const IMPLICIT_TOOL_DESCRIPTION: &str =
    "Respond to the user using the output schema provided.";

pub fn create_dynamic_implicit_tool_config(schema: Value) -> ToolCallConfig {
    let tool_schema = JSONSchema::compile_background(schema);
    let implicit_tool = FunctionToolConfig::DynamicImplicit(
        DynamicImplicitToolConfig { parameters: tool_schema }
    );
    // ...
}
```

为什么需要这种迂回的方式？因为许多 LLM Provider 对 tool call 的 JSON 输出约束比 `response_format` 更强。通过将输出要求包装为"请调用这个 respond 工具"，模型被迫按照精确的 Schema 生成参数，从而实现了更可靠的结构化输出。这是 TensorZero 对不同 Provider 能力差异的一种巧妙抽象。

### 6.6 DynamicToolParams：运行时工具协商

客户端通过 `DynamicToolParams` 在请求级别调整工具行为：

```rust
// 文件: crates/tensorzero-core/src/tool/params.rs
pub struct DynamicToolParams {
    pub allowed_tools: Option<Vec<String>>,
    pub additional_tools: Option<Vec<Tool>>,
    pub tool_choice: Option<ToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    pub provider_tools: Vec<ProviderTool>,
}
```

`allowed_tools` 允许客户端从函数配置的工具集中选择子集，`additional_tools` 则支持临时添加新工具。这种设计让同一个函数配置能够适应不同场景——比如在多轮对话中，第一轮只启用搜索工具，第二轮再启用计算工具。

### 本章小结

TensorZero 的工具与结构化输出系统体现了几个核心设计理念：静态与动态工具的严格分离保证了可追溯性；`JSONSchema` 的双轨编译策略平衡了启动安全性与运行时性能；Implicit Tool 机制则通过将 JSON Schema 伪装为工具调用，巧妙地利用了模型对 tool calling 的强约束能力。这些设计共同构成了一个灵活且可靠的工具调用框架，为上层推理流程提供了坚实的基础。
