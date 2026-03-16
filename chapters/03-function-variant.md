# 第三章：Function 与 Variant

> "Function 定义'做什么'，Variant 定义'怎么做'。这种分离让 TensorZero 能在不修改应用代码的前提下，自由切换推理策略和模型。"

## Function：应用与 LLM 的契约

在 TensorZero 的设计中，Function 是应用代码与 LLM 之间的契约。它定义了一个具有明确输入输出 Schema 的逻辑单元——比如"总结文章"、"提取实体"、"生成代码"。应用代码只需要知道 Function 的名称和 Schema，无需关心底层使用了哪个模型或什么推理策略。

### FunctionConfig 枚举

Function 的核心类型是 `FunctionConfig` 枚举，定义在 `function_config.rs` 中：

```rust
// 文件: crates/tensorzero-core/src/function/function_config.rs
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FunctionConfig {
    Chat(FunctionConfigChat),
    Json(FunctionConfigJson),
}
```

为什么只有两种而不是更多？因为从输出格式的本质来看，LLM 的输出只有两种基本模式：自由文本（Chat）和结构化数据（Json）。工具调用、多轮对话等看似复杂的特性，实际上都属于 Chat 模式的扩展。这种简洁的二分法避免了过度抽象，同时覆盖了几乎所有的实际应用场景。

### FunctionConfigChat

Chat 类型的 Function 用于自由文本对话场景：

```rust
// 文件: crates/tensorzero-core/src/function/function_config.rs
pub struct FunctionConfigChat {
    pub variants: HashMap<String, Arc<VariantInfo>>,
    pub schemas: SchemaData,
    pub tools: Vec<String>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: Option<bool>,
    pub description: Option<String>,
    pub experimentation: ExperimentationConfigWithNamespaces,
}
```

关键字段的设计意图值得逐一分析。`variants` 映射了该 Function 下所有可用的 Variant（推理策略），使用 `Arc<VariantInfo>` 引用计数指针以支持高效共享。`schemas` 定义了输入消息各角色（system、user、assistant）的 JSON Schema 校验规则。`tools` 列出了可供 LLM 调用的工具名称，`tool_choice` 和 `parallel_tool_calls` 精细控制工具调用的行为。`experimentation` 则管理 A/B 测试和流量分配策略，支持按命名空间隔离实验配置。

### FunctionConfigJson

Json 类型强制要求结构化输出：

```rust
// 文件: crates/tensorzero-core/src/function/function_config.rs
pub struct FunctionConfigJson {
    pub variants: HashMap<String, Arc<VariantInfo>>,
    pub schemas: SchemaData,
    pub output_schema: JSONSchema,
    pub json_mode_tool_call_config: ToolCallConfig,
    pub description: Option<String>,
    pub experimentation: ExperimentationConfigWithNamespaces,
}
```

与 Chat 的关键区别在于 `output_schema` 字段——它是必填的 JSON Schema，确保 LLM 输出严格符合预期的数据结构。这个强制约束是 TensorZero 结构化设计哲学的直接体现：当你声明一个 Json Function 时，你就在承诺它的输出永远是可解析的结构化数据。

`json_mode_tool_call_config` 字段则解决了一个实际的兼容性问题：某些模型不原生支持 JSON mode，但支持 Tool Call 功能。TensorZero 可以将 JSON Schema 转换为一个虚拟的工具定义，通过 Tool Call 机制间接获取结构化输出，然后再将结果转换回 JSON 格式。这种透明的协议桥接让应用代码完全不用关心底层模型的能力差异。

## Variant：推理策略的抽象

如果说 Function 定义了"做什么"，那么 Variant 就定义了"怎么做"。一个 Function 可以同时挂载多个不同的 Variant，通过实验系统按照配置的权重进行流量分配。例如，你可以让 80% 的流量走基础的 ChatCompletion 策略，20% 的流量走 BestOfNSampling 策略来对比效果。这种解耦使得推理策略的迭代完全独立于应用代码的变更。

### VariantConfig 枚举

```rust
// 文件: crates/tensorzero-core/src/variant/mod.rs
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VariantConfig {
    ChatCompletion(ChatCompletionConfig),
    BestOfNSampling(BestOfNSamplingConfig),
    Dicl(DiclConfig),
    MixtureOfN(MixtureOfNConfig),
    ChainOfThought(ChainOfThoughtConfig), // 已弃用
}
```

- **ChatCompletion**：最基础也最常用的策略，直接调用一个模型进行推理，大多数场景下这就是你需要的全部
- **BestOfNSampling**：生成 N 个候选答案，用一个独立的评估模型对每个候选打分，选出得分最高的结果返回。适用于对输出质量要求极高、愿意用延迟换质量的场景
- **MixtureOfN**：与 BestOfN 类似地生成 N 个候选，但不是选择最佳，而是用一个融合模型将所有候选合成为一个更优的最终结果
- **Dicl**：Dynamic In-Context Learning，从可观测性数据库中动态检索与当前输入相似的历史示例，注入到上下文中作为 few-shot 示例。这是一种利用历史数据持续提升推理质量的策略
- **ChainOfThought**：思维链推理（已在 2026.2 版本中弃用，推荐使用 ChatCompletion 配合 reasoning 参数实现同等效果）

### VariantInfo 包装

每个 Variant 实际上被包装在 `VariantInfo` 中，附加了通用配置：

```rust
// 文件: crates/tensorzero-core/src/variant/mod.rs
pub struct VariantInfo {
    pub inner: VariantConfig,
    pub timeouts: TimeoutsConfig,
    pub namespace: Option<Namespace>,
}
```

`timeouts` 控制该 Variant 的超时策略——包括整体超时和流式首字节超时等多个维度。`namespace` 支持按命名空间隔离配置，例如不同租户或不同环境可以使用不同的超时阈值。这种"内外分离"的包装模式让通用配置与策略特定配置保持正交，增加新的通用配置项时不需要修改每一种 Variant 的实现。

## Variant Trait：统一的推理接口

所有 Variant 类型都实现了 `Variant` trait，这是整个推理引擎的核心抽象：

```rust
// 文件: crates/tensorzero-core/src/variant/mod.rs
pub trait Variant {
    async fn infer(
        &self,
        input: Arc<LazyResolvedInput>,
        models: InferenceModels,
        function: Arc<FunctionConfig>,
        inference_config: Arc<InferenceConfig>,
        clients: InferenceClients,
        inference_params: InferenceParams,
    ) -> Result<InferenceResult, Error>;

    async fn infer_stream(
        &self,
        input: Arc<LazyResolvedInput>,
        models: InferenceModels,
        function: Arc<FunctionConfig>,
        inference_config: Arc<InferenceConfig>,
        clients: InferenceClients,
        inference_params: InferenceParams,
    ) -> Result<(InferenceResultStream, ModelUsedInfo), Error>;
}
```

`infer` 返回完整结果，`infer_stream` 返回流式响应。两者接收相同的参数：已预处理的输入（`LazyResolvedInput`）、可用的模型表、Function 配置、推理参数等。

为什么输入类型是 `Arc<LazyResolvedInput>` 而不是 `Input`？因为 BestOfNSampling 和 MixtureOfN 需要将同一份输入分发给多个候选 Variant，`Arc` 避免了昂贵的深拷贝，而 `LazyResolved` 意味着文件等网络资源的获取被延迟到真正需要时才执行。

## 配置层次

TensorZero 的配置形成了清晰的四层结构：

```
Function → Variant → Model → Provider
```

- **Function**：定义做什么——输入输出的 Schema 约束、可用的工具列表、实验配置
- **Variant**：定义怎么做——推理策略类型、使用哪个模型、模板配置
- **Model**：定义用什么——模型名称、Provider 路由链（回退顺序）、超时设置
- **Provider**：定义从哪来——API 端点地址、认证凭据、成本计算规则

这种四层分离设计的好处在于，每一层都可以独立变更而不影响其他层。需要切换底层模型时，只需修改 Variant 的模型引用。需要增加 Provider 回退时，只需在 Model 的路由链中添加新的 Provider 名称。需要尝试新的推理策略时，只需为 Function 挂载一个新的 Variant 并配置实验权重。而应用代码始终不需要任何改动——它只知道 Function 的名称和 Schema，对底层的变化完全无感。

## 本章小结

Function 和 Variant 是 TensorZero 配置系统的两个核心抽象。Function 分为 Chat 和 Json 两种类型，定义了应用与 LLM 之间的结构化契约。Variant 实现了 `Variant` trait 的统一推理接口，支持 ChatCompletion、BestOfNSampling、MixtureOfN、Dicl 等多种推理策略。四层配置层次（Function → Variant → Model → Provider）让系统的每一层都能独立演进，是实现渐进式采用和持续优化的架构基础。
