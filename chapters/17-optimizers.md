# 第十七章 优化器

> "推理是单次博弈，优化是重复博弈。" —— TensorZero 的优化器将历史推理数据转化为更好的模型变体，形成 inference、feedback、optimize 的闭环。每种优化器针对不同场景提供差异化的改进策略，从零延迟的 few-shot 学习到耗时数小时的监督微调，从启发式的遗传搜索到基于偏好的强化微调。

## 17.1 Optimizer trait 与 JobHandle

优化器的核心抽象由两个 trait 定义，分别负责启动和轮询两个阶段：

```rust
// 文件: crates/tensorzero-optimizers/src/lib.rs
pub trait Optimizer {
    type Handle: JobHandle;

    fn launch(
        &self,
        client: &TensorzeroHttpClient,
        train_examples: Vec<RenderedSample>,
        val_examples: Option<Vec<RenderedSample>>,
        credentials: &InferenceCredentials,
        db: &Arc<dyn DelegatingDatabaseQueries + Send + Sync>,
        config: Arc<Config>,
    ) -> impl Future<Output = Result<Self::Handle, Error>> + Send;
}

pub trait JobHandle {
    fn poll(
        &self,
        client: &TensorzeroHttpClient,
        credentials: &InferenceCredentials,
        default_credentials: &ProviderTypeDefaultCredentials,
        provider_types: &ProviderTypesConfig,
    ) -> impl Future<Output = Result<OptimizationJobInfo, Error>> + Send;
}
```

为什么采用启动加轮询的两阶段模式而非单一的异步方法？根本原因在于不同优化器的执行周期差异极大。DICL 优化在 `launch` 调用中即同步完成全部工作，`poll` 直接返回已完成状态；而 OpenAI SFT 需要先上传训练文件并提交微调任务，然后可能等待数小时才能完成，期间需要反复轮询远端 API 获取进度。两阶段模式让调用方可以在启动后释放资源，稍后通过轮询检查结果，而不必长时间持有连接。

`OptimizerInfo` 作为顶层的 `Optimizer` 实现，通过 `match &self.inner` 将调用分派到七种具体的 `OptimizerConfig` 变体，每种变体返回对应类型的 `OptimizationJobHandle`。这种分派模式与整个系统中反复出现的枚举分发一脉相承——用编译期的类型安全替代运行时的动态分发，既保证了性能，又确保每新增一种优化器都会被编译器强制要求完整实现。

## 17.2 DICL：判别式上下文学习

DICL（Discriminative In-Context Learning）是一种基于嵌入相似度的 few-shot 优化策略。其核心思想是为每个新请求从历史高质量样本中动态检索最相似的 k 个示例作为上下文，使模型无需微调即可从历史经验中学习。

```rust
// 文件: crates/tensorzero-optimizers/src/dicl.rs
impl Optimizer for DiclOptimizationConfig {
    type Handle = DiclOptimizationJobHandle;

    async fn launch(&self, ...) -> Result<Self::Handle, Error> {
        validate_train_examples(&train_examples)?;
        let all_embeddings = process_embeddings_with_batching(
            &config, &self.embedding_model, client, credentials,
            input_texts, self.batch_size, self.max_concurrency,
            self.dimensions,
        ).await?;
        insert_dicl_examples_with_batching(
            db, examples_with_embeddings, ...
        ).await?;
        Ok(DiclOptimizationJobHandle { embedding_model, k, model })
    }
}
```

DICL 的 `launch` 执行三个步骤：首先验证训练样本的有效性，然后使用配置的嵌入模型将所有输入文本转换为向量表示，最后将样本和嵌入一起批量写入数据库。值得注意的是，嵌入计算使用的是 `stored_input`（未经模板渲染的原始输入），而非 `ModelInput`（渲染后的输入）。这个选择确保了相似度计算不受 prompt 模板变化的影响——当用户后续修改了模板，已存储的嵌入仍然有效。

嵌入处理采用信号量控制并发度。`process_embeddings_with_batching` 将输入文本按 `batch_size` 分组，通过 `Semaphore` 限制最多 `max_concurrency` 个批次同时处理。这种设计在处理大规模训练集时既能充分利用嵌入 API 的吞吐能力，又不会因为过度并发导致请求被限流。

DICL 显式不支持工具调用函数。`validate_function_config` 检查 Chat 函数没有配置工具列表，JSON 函数恰好有一个隐式工具。`validate_train_examples` 还会逐条检查消息内容中是否包含 `ToolCall` 或 `ToolResult`，确保训练数据中不含工具交互记录。这种严格校验的设计理念是"早失败、明确提示"——与其在推理时产生难以调试的错误，不如在优化阶段就拒绝不合规的数据。

## 17.3 SFT 优化：多平台微调

监督微调是最传统也最成熟的模型优化策略。TensorZero 支持通过 OpenAI、Fireworks、Together 和 GCP Vertex 四个平台进行 SFT，它们共享统一的 `Optimizer` trait 接口但内部实现各具特色。

```rust
// 文件: crates/tensorzero-optimizers/src/openai_sft.rs
impl Optimizer for OpenAISFTConfig {
    type Handle = OpenAISFTJobHandle;

    async fn launch(&self, ...) -> Result<Self::Handle, Error> {
        let api_key = openai_credentials.get_api_key(credentials)?;
        let train_rows: Vec<OpenAISupervisedRow> = try_join_all(
            train_examples.iter()
                .map(OpenAISupervisedRow::from_rendered_sample),
        ).await?;
        // 上传训练文件和可选的验证文件
        // 然后创建微调任务并返回 JobHandle
    }
}
```

以 OpenAI SFT 为例，`launch` 阶段首先从 Provider 默认凭证中获取 API Key，然后将内部的 `RenderedSample` 格式转换为 OpenAI 期望的 `OpenAISupervisedRow` 格式。训练数据和验证数据分别上传为文件后，创建微调任务并获得任务标识。`poll` 阶段调用 OpenAI 的微调状态接口检查任务是否完成。

多平台设计的关键洞察是"相同的数据来源、不同的传输协议"。所有 SFT 优化器都接收相同的 `RenderedSample` 列表作为输入，但各自按照目标平台的要求进行格式转换、文件上传和任务管理。Fireworks 和 Together 各有自己的微调 API 端点和文件格式要求，GCP Vertex 则需要通过 Google Cloud Storage 中转训练数据。这种架构让用户可以仅通过修改优化器配置就切换微调提供商，无需改变任何数据准备或评估逻辑。

## 17.4 GEPA：遗传进化提示适应

GEPA（Genetic Evolutionary Prompt Adaptation）是 TensorZero 中最复杂精妙的优化器。它借鉴遗传算法的思想，通过迭代的分析、变异、评估和验证循环来自动改进 prompt 模板，整个过程无需人工干预。

```rust
// 文件: crates/tensorzero-optimizers/src/gepa/mod.rs
pub struct GEPAVariant {
    pub name: VariantName,
    pub config: UninitializedChatCompletionConfig,
}

pub trait GepaClient: Send + Sync {
    fn inference(
        &self,
        params: ClientInferenceParams,
    ) -> impl std::future::Future<Output = Result<InferenceResponse, Error>> + Send;
}
```

**分析阶段**（`analyze.rs`）是 GEPA 的起点。它将评估结果中表现不佳的数据点序列化后传给一个专门的分析函数，让 LLM 识别错误模式和改进方向。序列化时通过 `DATAPOINT_FIELDS_TO_KEEP` 白名单只保留与 prompt 优化相关的字段，排除内部标识符、时间戳和删除标记等无关信息，从而将 token 消耗降到最低。分析结果以结构化的 `Analysis` 对象返回，包含对当前 prompt 问题的诊断和改进建议。

**变异阶段**（`mutate.rs`）接收分析结果，调用变异函数生成改进后的模板集合。`MutateResponse` 要求返回的模板名称必须与父变体的模板结构精确匹配——如果父变体有 `system` 和 `user` 两个模板，变异后也必须恰好有这两个同名模板。这种严格的结构一致性校验防止了 LLM 在变异过程中幻觉出多余或遗漏的模板，保证了新变体的配置有效性。子变体继承父变体的所有非模板配置（如模型选择和超参数），仅替换模板内容。

**评估阶段**（`evaluate.rs`）复用上一章描述的评估框架对新生成的变体进行打分。评估结果以嵌套的哈希映射结构返回：`VariantScores` 将每个变体名映射到 `HashMap<DatapointId, DatapointScores>`，后者再将每个数据点映射到各评估器的得分。这种分层结构支持后续按数据点粒度的 Pareto 前沿分析。

**验证阶段**（`validate.rs`）在优化开始前对配置和训练样本进行全面预检。`FunctionContext` 结构体携带函数配置、静态工具信息和评估配置三方面的上下文，并支持通过 `to_serializable()` 转换为可序列化形式以实现持久化检查点。最低训练样本要求为四个。验证确保函数存在、评估配置有效且训练数据格式正确。

GEPA 通过 Pareto 前沿（`pareto.rs`）在多个评估指标之间寻找最优折衷——只有在所有指标上都不劣于现有最佳变体的候选才会被保留。这意味着用户不需要手动权衡不同指标的重要性，算法会自动维护一组互不支配的最优解集合。

## 17.5 RFT：OpenAI 强化微调

强化微调（Reinforcement Fine-Tuning）是 OpenAI 提供的一种基于偏好数据的模型优化方式。与 SFT 使用输入输出对不同，RFT 使用 `dispreferred_outputs` 字段提供的负面样本来引导模型学习什么样的输出是不好的。

```rust
// 文件: crates/tensorzero-optimizers/src/openai_rft.rs
impl Optimizer for OpenAIRFTConfig {
    type Handle = OpenAIRFTJobHandle;

    async fn launch(&self, ...) -> Result<Self::Handle, Error> {
        let train_rows: Vec<OpenAIReinforcementRow> = try_join_all(
            train_examples.iter()
                .map(OpenAIReinforcementRow::from_rendered_sample),
        ).await?;
        // 与 SFT 共享文件上传和任务管理流程
    }
}
```

RFT 与 SFT 在架构层面高度相似——它们共享相同的文件上传机制、任务创建接口和状态轮询逻辑。核心区别在于数据格式（`OpenAIReinforcementRow` 包含偏好信号）和微调方法标识（`Reinforcement` 而非 `Supervised`）。这种设计充分复用了已有的基础设施，同时清晰地分离了两种训练范式的语义差异。

## 本章小结

TensorZero 的优化器体系通过 `Optimizer` 加 `JobHandle` 的两阶段抽象统一了执行周期差异巨大的各种优化策略。DICL 利用嵌入相似度提供零延迟的动态 few-shot 优化，特别适合快速迭代的场景。四平台 SFT 连接了业界主流的微调服务，让用户可以无缝切换。GEPA 通过遗传算法四阶段循环自动改进 prompt 模板，是目前系统中最具创新性的优化器。RFT 则利用偏好信号进行强化微调。新增优化器只需实现两个 trait 并在枚举中添加对应变体，上层的数据准备、评估和调度逻辑可以完全复用。
