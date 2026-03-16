# 第十五章 反馈系统

> 推理只是 LLM 应用的起点，反馈才是持续优化的引擎。没有反馈数据，A/B 测试无法得出结论，自适应路由无法调整概率，DICL 无法积累学习样本。TensorZero 的反馈系统将结构化的质量信号与推理记录关联起来，为整个优化闭环提供数据基础。

## Feedback 端点参数设计

反馈的提交通过 `/feedback` 端点完成。参数结构的设计体现了灵活性与约束性的平衡：

```rust
// 文件: crates/tensorzero-core/src/endpoints/feedback/mod.rs
pub struct Params {
    pub episode_id: Option<Uuid>,
    pub inference_id: Option<Uuid>,
    pub metric_name: String,
    pub value: Value,
    pub internal: bool,
    pub tags: HashMap<String, String>,
    pub dryrun: Option<bool>,
}
```

`episode_id` 和 `inference_id` 是互斥的——必须提供其中一个，但不能同时提供。这种约束反映了反馈的两种粒度。Episode 级别的反馈评价整个对话流程的综合质量，比如"这次客服对话是否解决了用户问题"。Inference 级别的反馈评价单次推理的输出质量，比如"这个代码补全建议是否正确"。系统在处理时会验证这一约束：

```rust
// 文件: crates/tensorzero-core/src/endpoints/feedback/mod.rs
if let (Some(_), Some(_)) = (episode_id, inference_id) {
    return Err(ErrorDetails::InvalidRequest {
        message: "Both episode_id and inference_id cannot be provided".to_string(),
    }.into());
}
```

`metric_name` 指向配置中定义的指标名称，也可以是内置的特殊名称 "comment" 或 "demonstration"。`value` 字段使用 `serde_json::Value` 类型，允许灵活的值类型——布尔值、浮点数、字符串或完整的 JSON 对象，具体格式取决于 `metric_name` 对应的反馈类型。`dryrun` 标志允许客户端验证反馈参数的正确性而不实际写入数据库，这在集成测试中特别有用。

## 四种反馈类型：覆盖不同优化场景

TensorZero 支持四种反馈类型，每种服务于不同的优化目标：

```rust
// 文件: crates/tensorzero-core/src/endpoints/feedback/mod.rs
enum FeedbackType {
    Comment,
    Demonstration,
    Float,
    Boolean,
}
```

### Boolean Metric：二元评价

Boolean Metric 用于最简单直接的质量判断，比如"回答是否正确"、"生成的代码是否通过测试"。存储结构包含反馈 ID、目标 ID、指标名和布尔值：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub struct BooleanMetricFeedbackInsert {
    pub id: Uuid,
    pub target_id: Uuid,
    pub metric_name: String,
    pub value: bool,
    pub tags: HashMap<String, String>,
    pub snapshot_hash: SnapshotHash,
}
```

Boolean 反馈在自适应实验中被转换为 0 或 1 的数值参与统计分析。它的优势在于收集成本极低——只需要一个是/否的判断，可以通过自动化测试或简单的用户交互来收集。

### Float Metric：连续评分

Float Metric 适用于连续评分场景，比如"翻译质量评分 4.2/5.0"或"响应相关性 0.85"。它是 Track-and-Stop 自适应算法最常使用的反馈类型，因为浮点数提供了比布尔值更丰富的信息量，使统计检验更快达到显著性。

### Comment：定性洞察

Comment 是自由文本反馈，不参与任何统计分析，但提供了无可替代的定性洞察。Comment 的目标类型可以是推理或 Episode：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub enum CommentTargetType {
    Inference,
    Episode,
}
```

这种区分使得评论能够精确关联到不同粒度的上下文。推理级别的评论适合标注具体的输出问题（如"第三段存在事实性错误"），Episode 级别的评论适合对整体体验的反馈（如"对话引导太慢，需要优化流程"）。

### Demonstration：提供正确答案

Demonstration 是最特殊的反馈类型——它不是对输出质量的评价，而是直接提供了"正确答案"。Demonstration 必须关联到具体的推理 ID，因为它需要与原始推理的输入配对，形成完整的"输入-期望输出"训练样本：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub struct DemonstrationFeedbackInsert {
    pub id: Uuid,
    pub inference_id: Uuid,
    pub value: String,
    pub tags: HashMap<String, String>,
    pub snapshot_hash: SnapshotHash,
}
```

注意这里使用 `inference_id` 而非 `target_id`，因为 Demonstration 只能针对单次推理。DICL Variant 正是依赖 Demonstration 反馈来构建 Few-Shot 示例库——每条 Demonstration 都是一个潜在的上下文学习样本。

## 反馈写入的分发逻辑

反馈处理的核心在 `feedback_inner` 函数中。它首先检查可观测性功能是否启用，然后根据反馈类型分发到不同的写入路径：

```rust
// 文件: crates/tensorzero-core/src/endpoints/feedback/mod.rs
async fn feedback_inner(
    config: &Config,
    database: Arc<dyn FeedbackDatabaseQueries + Send + Sync>,
    deferred_tasks: &TaskTracker,
    params: Params,
) -> Result<FeedbackResponse, Error> {
    if !config.gateway.observability.writes_enabled() {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: "Feedback requires observability to be enabled".to_string(),
        }));
    }
    let feedback_metadata = get_feedback_metadata(config, &params.metric_name,
        params.episode_id, params.inference_id)?;
    match feedback_metadata.r#type {
        FeedbackType::Comment => write_comment(...).await?,
        FeedbackType::Demonstration => write_demonstration(...).await?,
        FeedbackType::Float => write_float(...).await?,
        FeedbackType::Boolean => write_boolean(...).await?,
    }
    Ok(FeedbackResponse { feedback_id })
}
```

反馈写入对可观测性功能的依赖是合理的：没有推理日志，反馈就无法关联到具体的推理或 Episode，写入的数据将成为孤立记录。`FeedbackDatabaseQueries` 是一个复合 Trait，要求同时实现 `InferenceQueries` 和 `FeedbackQueries`，因为写入反馈前需要先验证目标推理记录是否存在。

## 轮询策略：优雅应对异步写入延迟

反馈系统面临一个实际的工程挑战：推理记录的数据库写入是异步和批量的，如果客户端在收到推理响应后立即提交反馈，目标推理记录可能还未落盘。TensorZero 通过精心校准的轮询策略来解决这个时序问题：

```rust
// 文件: crates/tensorzero-core/src/endpoints/feedback/mod.rs
const FEEDBACK_COOLDOWN_PERIOD: Duration = Duration::from_millis(6000);
const FEEDBACK_MINIMUM_WAIT_TIME: Duration = Duration::from_millis(1000);
const FEEDBACK_TARGET_POLL_INTERVAL: Duration = Duration::from_millis(2000);
```

三个常量协同工作，定义了完整的轮询行为。`FEEDBACK_MINIMUM_WAIT_TIME`（1 秒）是首次查询前的最小等待时间。这是必要的，因为推理 ID 在推理请求开始处理时就已生成并返回给客户端，但实际的数据库写入可能在推理完成后才异步执行。

`FEEDBACK_TARGET_POLL_INTERVAL`（2 秒）是两次数据库查询之间的等待间隔。在多数情况下，推理记录会在第一次或第二次轮询时被找到。

`FEEDBACK_COOLDOWN_PERIOD`（6 秒）是总的等待上限。这个数值经过仔细计算：ClickHouse 的批量写入延迟通常约 5 秒，加上约 1 秒的网络和处理抖动。如果 6 秒后仍找不到目标记录，系统有充分的理由判定该推理记录确实不存在（可能是客户端提供了错误的 ID），并返回相应的错误。

## 反馈查询与聚合

反馈数据的读取支持两种模式。按目标查询使用 tagged enum 返回所有类型的反馈：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub enum FeedbackRow {
    Boolean(BooleanMetricFeedbackRow),
    Float(FloatMetricFeedbackRow),
    Comment(CommentFeedbackRow),
    Demonstration(DemonstrationFeedbackRow),
}
```

每个变体携带完整的行数据，包括 `id`、`target_id`、`value`、`tags` 和 `timestamp`。调用方可以根据需要过滤特定类型的反馈。

对于实验分析场景，`get_feedback_by_variant` 直接返回聚合统计：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub struct FeedbackByVariant {
    pub variant_name: String,
    pub mean: f32,
    pub variance: Option<f32>,
    pub count: u64,
}
```

`variance` 在样本量为 1 时为 `None`。这是因为 ClickHouse 使用样本方差公式（分母为 n-1），单个样本无法计算方差。这个细节在自适应算法的 Nursery 阶段尤为重要——只有一条反馈的 Variant 尚不具备参与统计检验的条件。

## 内部反馈与标签系统

TensorZero 区分了外部用户提交的反馈和系统内部自动生成的反馈。当 `internal` 标志为 `true` 时，系统自动添加保留标签：

```rust
// 文件: crates/tensorzero-core/src/endpoints/feedback/mod.rs
if params.internal {
    params.tags.insert("tensorzero::internal".to_string(), "true".to_string());
}
```

内部反馈跳过部分标签验证规则，用于系统自动生成的评估结果——例如 Best-of-N 的评估器输出、自动化评估流水线的结果等。普通用户提交的反馈则受到严格的标签验证，禁止使用 `tensorzero::` 前缀的保留标签，确保系统标签和用户标签之间的边界清晰。此外，认证系统会自动注入 `tensorzero::api_key_public_id` 标签，记录反馈提交者的身份信息，为审计追踪提供支持。

## 本章小结

TensorZero 的反馈系统通过 `Params` 结构支持 Episode 级和 Inference 级两种粒度的反馈提交，`episode_id` 和 `inference_id` 的互斥约束确保了语义的清晰性。四种反馈类型各有分工：Boolean 和 Float 驱动实验分析与自适应路由的统计检验，Demonstration 为 DICL 提供即时可用的训练样本，Comment 提供不可量化的定性洞察。轮询策略通过 1 秒最小等待、2 秒轮询间隔和 6 秒冷却期的三段式设计，优雅地处理了异步批量写入导致的时序问题。`FeedbackByVariant` 聚合结构直接服务于 Track-and-Stop 算法的概率更新，tagged enum 的 `FeedbackRow` 则支持按目标的灵活查询。标签系统通过 `tensorzero::` 前缀保留机制区分了内部反馈和外部反馈，为系统自动评估和用户手动评估提供了统一而安全的数据通道。
