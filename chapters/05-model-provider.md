# 第五章：Model 与 Provider 抽象

> "在 TensorZero 的四层架构中，Model 和 Provider 构成了与外部 LLM 服务交互的最后两层。Model 负责路由决策和回退策略，Provider 负责协议转换和 API 调用。"

## ModelConfig：路由与回退的核心

`ModelConfig` 是 TensorZero 中模型层的核心配置结构：

```rust
// 文件: crates/tensorzero-core/src/model.rs
pub struct ModelConfig {
    pub routing: Vec<Arc<str>>,
    pub providers: HashMap<Arc<str>, ModelProvider>,
    pub timeouts: TimeoutsConfig,
    pub skip_relay: bool,
    pub namespace: Option<Namespace>,
}
```

`routing` 是一个有序的 Provider 名称列表，其顺序定义了回退链的优先级——系统会从第一个开始尝试，只有当前一个失败时才会尝试下一个。`providers` 是 Provider 名称到 `ModelProvider` 配置的哈希映射，包含了完整的连接和计费信息。将路由顺序和 Provider 配置分开存储的设计，使得同一个 Provider 配置可以被多个 Model 在不同优先级位置引用，实现了配置的灵活复用。

`skip_relay` 字段与 TensorZero 的 Relay 模式（多层级部署架构）相关——在某些部署场景中，请求需要经过中继节点转发，但特定的模型可以跳过中继直接与 Provider 通信以降低延迟。`namespace` 字段则支持按命名空间隔离超时配置和其他运行时参数。

## ModelProvider：单个提供商的完整配置

```rust
// 文件: crates/tensorzero-core/src/model.rs
pub struct ModelProvider {
    pub name: Arc<str>,
    pub config: ProviderConfig,
    pub extra_headers: Option<ExtraHeadersConfig>,
    pub extra_body: Option<ExtraBodyConfig>,
    pub timeouts: TimeoutsConfig,
    pub discard_unknown_chunks: bool,
    pub cost: Option<CostConfig>,
    pub batch_cost: Option<CostConfig>,
}
```

每个 `ModelProvider` 封装了与单个提供商交互所需的全部信息。`config` 持有具体的 Provider 实现（如 Anthropic 的 API 客户端配置）。`extra_headers` 和 `extra_body` 允许在推理请求中注入额外的 HTTP 头和请求体字段——这对于需要自定义认证头或 Provider 特定参数的企业用户非常有用。

`cost` 和 `batch_cost` 分别定义了实时推理和批量推理的成本计算规则，让 TensorZero 可以精确追踪每次调用的货币成本。`discard_unknown_chunks` 控制是否丢弃流式响应中无法识别的内容块——不同 Provider 可能在流式响应中返回 TensorZero 未建模的特殊数据块，这个开关提供了一种优雅的容错机制。

## ProviderConfig：18+ 提供商的统一枚举

```rust
// 文件: crates/tensorzero-core/src/model.rs
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ProviderConfig {
    Anthropic(AnthropicProvider),
    AWSBedrock(AWSBedrockProvider),
    AWSSagemaker(AWSSagemakerProvider),
    Azure(AzureProvider),
    DeepSeek(DeepSeekProvider),
    Fireworks(FireworksProvider),
    GCPVertexAnthropic(GCPVertexAnthropicProvider),
    GCPVertexGemini(GCPVertexGeminiProvider),
    GoogleAIStudioGemini(GoogleAIStudioGeminiProvider),
    Groq(GroqProvider),
    Hyperbolic(HyperbolicProvider),
    Mistral(MistralProvider),
    OpenAI(OpenAIProvider),
    OpenRouter(OpenRouterProvider),
    SGLang(SGLangProvider),
    TGI(TGIProvider),
    Together(TogetherProvider),
    VLLM(VLLMProvider),
    XAI(XAIProvider),
}
```

这个枚举覆盖了从云端商业 API（Anthropic、OpenAI、Azure、DeepSeek）到云平台托管（AWS Bedrock、GCP Vertex、AWS SageMaker）再到自托管推理引擎（vLLM、SGLang、TGI）的广泛生态。每个枚举变体内部包含该 Provider 特有的配置，如 API 端点地址、认证方式（API Key、OAuth、AWS IAM）、模型名称映射等。

使用枚举而非 trait 对象来表示 Provider 是一个经过深思熟虑的设计选择——枚举在编译期确定了所有可能的 Provider 类型，避免了动态分发的性能开销，同时让编译器能够在添加新 Provider 时强制处理所有分支。

对应的实现文件分布在 `crates/tensorzero-core/src/providers/` 目录下：

```
// 文件: crates/tensorzero-core/src/providers/mod.rs
pub mod anthropic;
pub mod aws_bedrock;
pub mod azure;
pub mod deepseek;
pub mod fireworks;
pub mod gcp_vertex_anthropic;
pub mod gcp_vertex_gemini;
pub mod google_ai_studio_gemini;
pub mod openai;
// ... 等等
```

## InferenceProvider Trait

每个 Provider 都实现了 `InferenceProvider` trait，这是与外部 API 交互的统一接口：

```rust
// 文件: crates/tensorzero-core/src/inference/mod.rs
pub trait InferenceProvider {
    fn infer<'a>(
        &'a self,
        request: ModelProviderRequest<'a>,
        client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProvider,
    ) -> impl Future<Output = Result<ProviderInferenceResponse, Error>> + Send + 'a;

    fn infer_stream<'a>(
        &'a self,
        request: ModelProviderRequest<'a>,
        client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProvider,
    ) -> impl Future<Output = Result<
        (PeekableProviderInferenceResponseStream, String), Error
    >> + Send + 'a;
}
```

`infer` 用于同步推理，返回完整的 `ProviderInferenceResponse`。`infer_stream` 用于流式推理，返回一个可窥视（Peekable）的响应流和原始请求字符串。

注意这里没有使用传统的 `async_trait` 宏，而是直接用了 `impl Future` 返回类型——这是 Rust 异步 trait 的原生语法。项目在 `lib.rs` 开头声明了 `#![expect(async_fn_in_trait)]`，要求最低 Rust 1.93 版本以获得原生异步 trait 支持。相比 `async_trait` 宏的堆分配开销，原生语法可以让编译器对返回的 Future 进行栈分配优化，在高频调用的推理路径上这个差异是有意义的。

## 回退链机制

回退链的实现在 `ModelConfig::infer` 方法中。逻辑清晰直接——按 `routing` 列表的顺序逐个尝试 Provider，失败则记录错误并尝试下一个：

```rust
// 文件: crates/tensorzero-core/src/model.rs
impl ModelConfig {
    pub async fn infer<'request>(
        &self,
        request: &'request ModelInferenceRequest<'request>,
        clients: &InferenceClients,
        model_name: &'request str,
    ) -> Result<ModelInferenceResponse, Error> {
        let mut provider_errors: IndexMap<String, Error> = IndexMap::new();
        // ...
        for provider_name in &self.routing {
            let provider = self.providers.get(provider_name).ok_or_else(|| {
                Error::new(ErrorDetails::ProviderNotFound {
                    provider_name: provider_name.to_string(),
                })
            })?;
            // 尝试推理，失败则继续下一个 Provider
        }
        // 所有 Provider 都失败时，汇总所有错误返回
    }
}
```

每次 Provider 调用之前，还会对请求进行内容块过滤（`filter_content_blocks`）。例如，Anthropic 的 thinking block 在发送给 OpenAI 时需要被移除，而 `Unknown` 类型的内容块会根据 `model_name` 和 `provider_name` 的匹配关系决定是否保留。这种过滤确保了每个 Provider 只收到它能理解的内容。

## 回退链中的错误处理

回退链不是简单地吞掉错误。每次 Provider 失败时，错误被收集到 `provider_errors`（一个有序 Map）中。当所有 Provider 都失败时，TensorZero 会将所有错误汇总为一个完整的错误报告，而不是只返回最后一个失败。这对调试生产问题至关重要——你可以看到每个 Provider 分别因为什么原因失败。

失败的 Provider 的原始请求和响应信息也会被保留在 `failed_raw_response` 中，最终写入可观测性数据库，为事后分析提供完整的上下文。

## ModelProvider 的请求分发

在 `ModelProvider` 层面，`infer` 方法通过匹配 `ProviderConfig` 枚举分发到具体 Provider：

```rust
// 文件: crates/tensorzero-core/src/model.rs
let res = match &self.config {
    ProviderConfig::Anthropic(provider) => {
        provider.infer(request, &clients.http_client, &clients.credentials, self).await
    }
    ProviderConfig::AWSBedrock(provider) => {
        provider.infer(request, &clients.http_client, &clients.credentials, self).await
    }
    // ... 每个 Provider 的分发
};
```

在分发之前，还会执行速率限制检查（`consume_tickets`），确保不会超出用户配置的 QPS 或成本限制。速率限制的粒度可以精确到 Provider 级别，也可以按标签（tag）做更细粒度的控制。

## 设计思考：为什么 Model 和 Provider 分两层

将 Model 和 Provider 分为两层而非合并为一层，是因为两者解决的问题不同。Model 层关注的是"用哪个 Provider，以什么顺序"——这是路由和可靠性问题。Provider 层关注的是"如何与这个具体的 API 通信"——这是协议转换问题。

这种分层让你可以为同一个"模型"（如 Claude 3.5 Sonnet）配置多个 Provider（直接 Anthropic API + AWS Bedrock 回退），每个 Provider 有独立的认证、成本和超时配置。

## 本章小结

Model 与 Provider 构成了 TensorZero 与外部 LLM 服务交互的底层抽象。`ModelConfig` 通过 `routing` 列表实现了有序回退链，在 Provider 故障时自动切换。`ProviderConfig` 枚举统一了 18 种以上的 LLM 提供商，每种通过 `InferenceProvider` trait 实现标准化的推理接口。回退链中的错误收集和内容块过滤机制，体现了 TensorZero 对生产环境可靠性和可调试性的重视。
