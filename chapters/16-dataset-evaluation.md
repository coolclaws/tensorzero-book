# 第十六章 数据集与评估

> "没有度量就没有优化。" —— 评估系统是 TensorZero 从"推理网关"迈向"学习平台"的关键桥梁。只有将推理结果与参考答案或 LLM 裁判进行系统化比对，才能为后续的优化器提供可靠的信号。本章将深入分析数据集管理的存储策略和评估框架的四层架构。

## 16.1 Dataset 管理：Datapoint 的生命周期

TensorZero 的数据集以 Datapoint 为基本单元。每个 Datapoint 包含输入（`Input`）、可选的参考输出（`output`）、函数名、数据集名等元信息。系统在 ClickHouse 中按 Chat 和 JSON 两种类型分表存储，通过 `DatasetQueries` trait 统一数据访问接口，提供创建、读取、更新、删除等完整的生命周期管理能力。

```rust
// 文件: crates/tensorzero-core/src/db/clickhouse/dataset_queries.rs
#[async_trait]
impl DatasetQueries for ClickHouseConnectionInfo {
    async fn get_dataset_metadata(
        &self,
        params: &GetDatasetMetadataParams,
    ) -> Result<Vec<DatasetMetadata>, Error> {
        // 按 function_name 过滤，支持 limit/offset 分页
    }
}
```

为什么选择按类型分表而非单一多态表？原因在于 Chat 和 JSON 两种 Datapoint 的输出结构差异显著——Chat 的输出是 `Vec<ContentBlockChatOutput>`，包含文本块和工具调用块的混合序列；而 JSON 的输出是 `JsonInferenceOutput`，包含 `parsed`（结构化数据）和 `raw`（原始字符串）两种形式。如果使用单一表来存储这两种截然不同的结构，就需要大量的 nullable 列和运行时类型判断。分表设计不仅避免了这些复杂性，还让 ClickHouse 的列式压缩引擎对每张表进行更紧凑的编码，查询性能也因为避免了无关列的扫描而得到提升。

### 数据集克隆与评估数据集创建

数据集管理的另一个重要功能是从推理样本创建评估数据集。GEPA 优化器在评估阶段会通过 `create_evaluation_dataset` 函数将 `RenderedSample` 转换为 Datapoint 并批量写入数据集。这种"从推理样本到评估数据集"的桥接设计意味着优化器不需要自己实现评估逻辑，而是完全复用评估框架的能力。数据集还支持标记为已过时（`staled_at`）的软删除机制，以及通过 `source_inference_id` 追踪数据点的来源推理记录。

## 16.2 评估框架架构

评估系统的核心入口位于 `evaluations` crate。其整体设计遵循"执行器抽象加流式输出"的模式，将评估逻辑与推理调用方式彻底解耦。

```rust
// 文件: crates/evaluations/src/types.rs
#[async_trait]
pub trait EvaluationsInferenceExecutor: Send + Sync {
    async fn inference(
        &self,
        params: ClientInferenceParams,
    ) -> Result<InferenceOutput, TensorZeroError>;

    async fn feedback(
        &self,
        params: FeedbackParams,
    ) -> Result<FeedbackResponse, TensorZeroError>;

    async fn resolve_storage_path(
        &self,
        storage_path: StoragePath,
    ) -> Result<String, Error>;
}
```

这个 trait 提供了三个核心方法：`inference` 执行推理请求，`feedback` 提交评估反馈，`resolve_storage_path` 解析对象存储中的文件路径。系统提供了两个实现——`ClientInferenceExecutor` 通过 HTTP 客户端调用外部 Gateway，`AppStateInferenceExecutor` 则直接调用 Gateway 内部的 handler 函数，完全绕过网络层。这种双模式架构的价值在于：独立 CLI 工具使用 HTTP 客户端模式，而 Gateway 内嵌的评估端点使用直接调用模式，后者不仅省去了序列化和网络开销，还能在同一进程中共享配置和连接池。

评估结果通过 `mpsc::Receiver<EvaluationUpdate>` 以流的方式异步返回。`EvaluationStreamResult` 同时携带运行信息、评估器配置和批量写入的句柄列表，确保调用方既能实时消费评估进度，又能在最后等待所有异步写入操作完成。这种流式设计避免了在大规模评估中积累过多中间结果导致内存压力。

## 16.3 四种 Evaluator 类型

评估分发通过 `run_evaluator` 函数使用模式匹配，根据评估器配置类型调用对应的处理逻辑。所有评估器使用 `FuturesUnordered` 并发执行，最大化评估吞吐量：

```rust
// 文件: crates/evaluations/src/evaluators/mod.rs
Ok(match evaluator_config {
    EvaluatorConfig::ExactMatch(_) => {
        EvaluatorResult::ExactMatch(
            run_exact_match_evaluator(inference_response, datapoint)?
        )
    }
    EvaluatorConfig::LLMJudge(config) => {
        EvaluatorResult::LLMJudge(
            run_llm_judge_evaluator(params).await?
        )
    }
    EvaluatorConfig::ToolUse(config) => {
        EvaluatorResult::ToolUse(
            run_tool_use_evaluator(inference_response, config)?
        )
    }
    EvaluatorConfig::Regex(config) => {
        EvaluatorResult::Regex(
            run_regex_evaluator(inference_response, config)?
        )
    }
})
```

**ExactMatch** 是最简单的评估器，对 Chat 类型直接比较输出内容向量的相等性（目前是顺序敏感的），对 JSON 类型比较解析后的结构化数据。一个重要的设计选择是：当参考输出缺失时返回 `Ok(None)` 而非报错。这种宽容策略允许数据集中混入无标注的数据点——系统会跳过这些数据点而不会中断整个评估流程。

**LLMJudge** 是最强大也最灵活的评估器。它将推理输入、模型输出以及可选的参考答案拼装为新的 prompt，调用另一个 LLM 进行打分。返回的 `LLMJudgeEvaluationResult` 不仅包含评分值，还携带 `evaluator_inference_id` 用于追溯评估过程本身的推理记录，以及 `human_feedback` 标记用于区分是否源自人工标注。LLM Judge 的评估本身也会通过 feedback 机制记录到系统中，形成可审计的评估链。

**ToolUse** 针对工具调用场景，验证模型是否正确调用了预期的工具。**Regex** 提供基于正则表达式的文本匹配评估，适合检查输出是否包含特定模式。这两种评估器都是纯确定性的同步操作，不涉及任何外部调用。

## 16.4 评估统计与自适应停止

评估完成后，`EvaluationStats` 收集所有数据点的评估结果并计算聚合统计量。统计计算区分了两类评估器的置信区间：

```rust
// 文件: crates/evaluations/src/stats.rs
pub struct EvaluatorStats {
    pub mean: f32,
    pub stderr: f32,
    pub count: usize,
}
```

对于 Bernoulli 型评估器（如 ExactMatch 返回布尔值），`PerEvaluatorStats` 使用 Wilson 置信区间，这比简单的正态近似在样本量较小或成功率接近零或一时更加准确。对于连续型 Float 评估器，则使用标准的 Wald 置信区间（半宽为 `1.96 * stderr`）。`ci_half_width()` 方法根据 `is_bernoulli` 标记自动选择合适的算法。

自适应停止机制是评估框架的一个精巧优化。`StoppingManager` 持续监控每个评估器的置信区间半宽，当某个评估器的精度已经满足 `precision_targets` 中设定的阈值时，通过 `CancellationToken` 通知评估循环跳过该评估器的后续执行。为防止在样本量过小时做出不可靠的停止决策，系统设定了最低 20 个数据点的门槛（`MIN_DATAPOINTS`）。这种机制在大规模评估中可以显著节省推理成本——想象一个 ExactMatch 准确率为百分之九十五的评估器，可能只需要几百个样本就能达到足够的精度，无需遍历整个数据集。

## 16.5 输出格式与结果消费

评估结果支持两种输出格式以适配不同的使用场景。`Pretty` 模式使用 `indicatif` 库的进度条展示实时进度，评估完成后打印人类可读的统计摘要表格，适合在终端中交互式使用。`Jsonl` 模式将每条评估更新以独立的 JSON 行输出，适合管道处理、日志采集和程序化消费。

每条 `EvaluationUpdate` 是一个枚举，`Success` 变体携带完整的 `EvaluationInfo`（包含原始数据点、推理响应、所有评估器的打分结果以及评估器错误信息），`Error` 变体仅携带数据点标识和错误消息。这种设计让消费方可以对成功和失败的评估分别做不同的后处理。评估反馈通过 tag 系统与评估运行绑定，包括 `tensorzero::evaluation_run_id`、`tensorzero::datapoint_id` 和 `tensorzero::evaluator_name` 等结构化标签，实现全链路追踪。

## 本章小结

TensorZero 的评估系统构建了从数据集管理到多维度评估再到统计分析的完整链路。按类型分表的存储策略优化了 ClickHouse 的查询和压缩性能。`EvaluationsInferenceExecutor` trait 的双模式设计兼顾了独立部署和嵌入式运行的灵活性。四种评估器覆盖了从精确匹配到 LLM 裁判的完整评估光谱。自适应停止机制基于置信区间在统计可靠性与推理成本之间找到了动态平衡点。这套评估基础设施是下一章优化器的核心依赖——没有可靠的评估信号，就不可能有可靠的优化方向。
