# 第十三章 高级 Variant 策略

> 单一模型的推理结果往往存在不确定性和局限性。当质量要求超越了单次推理所能提供的水平时，我们需要更高级的策略。TensorZero 提供了多种高级 Variant 策略，通过并行推理、集成聚合和基于反馈的动态学习来突破单模型的质量天花板。这些策略将"多模型协作"的理念直接嵌入推理流程。

## BestOfNSampling：N 路并行推理择优

Best-of-N 采样的核心思路简洁而有力：同时向 N 个候选 Variant 发起推理请求，然后用一个独立的评估模型从所有候选结果中选出最优的一个。这种策略以增加推理成本为代价，换取输出质量的显著提升。配置结构定义如下：

```rust
// 文件: crates/tensorzero-core/src/variant/best_of_n_sampling.rs
pub struct BestOfNSamplingConfig {
    weight: Option<f64>,
    candidates: Vec<String>,
    evaluator: BestOfNEvaluatorConfig,
}
```

`candidates` 字段是候选 Variant 名称列表，这些名称指向同一个函数下已定义的其他 Variant。每个候选可以使用不同的模型、不同的模板甚至不同的推理参数。`evaluator` 是一个完整的 `BestOfNEvaluatorConfig`，其内部包装了 `ChatCompletionConfig`——评估模型本身就是一个 LLM 推理配置，可以独立选择模型提供商和参数。

`weight` 字段是可选的，当 Best-of-N 本身作为更上层实验框架中的一个 Variant 时，这个权重决定了它被选中的概率。这种递归组合的能力是 TensorZero 模块化设计的直接体现。

### 评估模型的结构化输出

评估模型需要返回结构化的 JSON 输出，其 Schema 在代码中硬编码为常量：

```rust
// 文件: crates/tensorzero-core/src/variant/best_of_n_sampling.rs
static ref EVALUATOR_OUTPUT_SCHEMA: JSONSchema = {
    JSONSchema::from_value(json!({
        "type": "object",
        "properties": {
            "thinking": { "type": "string" },
            "answer_choice": { "type": "integer" }
        },
        "required": ["thinking", "answer_choice"],
        "additionalProperties": false
    }))
};
```

`thinking` 字段要求评估模型先输出推理过程，解释为什么选择某个特定的候选结果。`answer_choice` 是一个整数索引，指向被选中的候选在列表中的位置。这种"先思考再决策"的设计借鉴了 Chain-of-Thought 推理的理念，经验表明让模型先阐述理由可以提高评估的准确性和一致性。

### 并行推理的延迟与成本权衡

为什么选择 N 路并行而非顺序评估？这涉及延迟与成本之间的核心权衡。并行推理时，所有候选请求同时发出，总延迟等于最慢的候选推理时间加上评估模型的推理时间。如果改为顺序方式——生成一个候选、评估、决定是否继续——虽然在某些情况下可以提前终止以节省 Token 成本，但平均延迟会显著增加。

在 LLM 推理场景中，用户对响应延迟通常比对 API 成本更敏感。并行方案确保了端到端延迟的可预测性，同时所有候选结果都会被完整保存用于后续分析。这种设计还有一个隐含优势：候选之间完全独立，不存在数据依赖，天然适合并行执行。

## MixtureOfN：集成式响应聚合

与 Best-of-N 从多个候选中选择最佳不同，Mixture-of-N 将所有候选结果交给一个"融合器"模型，由其综合生成最终输出。这类似于集成学习（Ensemble Learning）中的 Stacking 方法：

```rust
// 文件: crates/tensorzero-core/src/variant/mixture_of_n.rs
pub struct MixtureOfNConfig {
    weight: Option<f64>,
    candidates: Vec<String>,
    fuser: FuserConfig,
}

pub struct FuserConfig {
    pub inner: ChatCompletionConfig,
}
```

结构与 Best-of-N 非常相似——候选列表加一个处理器。区别在于语义层面：Best-of-N 的评估器是"裁判"，它从已有的答案中选出冠军；Mixture-of-N 的融合器是"编辑"，它阅读所有候选回答后重新撰写一个综合了各自优点的全新回答。融合器可以提取候选 A 的事实准确性、候选 B 的表述清晰度和候选 C 的格式规范性，生成一个超越任何单个候选的输出。

### 流式推理的挑战与方案

Mixture-of-N 在流式推理场景下面临一个固有挑战：融合器必须看到所有候选结果后才能开始生成输出。这意味着流式响应存在一个不可避免的"等待期"。源码中的处理策略是先并行收集所有候选结果，然后将融合器的输出以流式方式返回：

```rust
// 文件: crates/tensorzero-core/src/variant/mixture_of_n.rs
// 在 Variant trait 的 infer 方法中
let (candidate_inference_results, candidate_errors) = self
    .infer_candidates(&input, &models, &function, ...);
```

候选推理结果被完整收集后，连同原始输入一起传给融合器。融合器本身支持流式输出，因此用户可以看到最终结果的逐步生成过程。这种方案是一个务实的折中：虽然首字节延迟较高，但后续的流式体验与普通推理一致。

## DICL：基于反馈的动态上下文学习

DICL（Discrepancy-based In-Context Learning）是 TensorZero 最具创新性的 Variant 策略。它的核心思想是利用历史上获得高质量反馈的推理样本作为 Few-Shot 示例，在不进行模型微调的情况下持续提升推理质量：

```rust
// 文件: crates/tensorzero-core/src/variant/dicl.rs
pub struct DiclConfig {
    weight: Option<f64>,
    embedding_model: Arc<str>,
    k: u32,
    model: Arc<str>,
    system_instructions: ResolvedTomlPathData,
    // ...温度、采样等推理参数
    max_distance: Option<f32>,
}
```

`embedding_model` 指定用于计算语义相似度的嵌入模型。`k` 是检索的近邻数量，类似 KNN 算法中的 K 值。`max_distance` 是可选的余弦距离阈值——当最相似的历史样本仍然距离当前输入很远时，不强行注入质量不佳的示例。

### DICL 的工作流程

DICL 的推理过程分为两步。第一步是检索：将当前输入通过嵌入模型转换为向量表示，然后在数据库中按余弦距离检索最相似的 `k` 个历史样本。数据库层面通过 `DICLQueries` trait 提供支持：

```rust
// 文件: crates/tensorzero-core/src/db/mod.rs
pub trait DICLQueries: Send + Sync {
    async fn insert_dicl_example(&self, example: &StoredDICLExample) -> Result<(), Error>;
    async fn get_similar_dicl_examples(
        &self, function_name: &str, variant_name: &str,
        embedding: &[f32], limit: u32,
    ) -> Result<Vec<DICLExampleWithDistance>, Error>;
}
```

第二步是推理：将检索到的历史样本格式化为 Few-Shot 示例注入到提示中，然后使用增强后的提示进行正常推理。每个历史样本包含输入和对应的高质量输出，模型可以从这些示例中学习到任务模式和质量标准。

### 为什么 DICL 比微调更灵活

传统的模型优化需要收集数据、执行微调、重新部署——这个周期可能需要数小时甚至数天。DICL 的优势在于即时性和零门槛：一旦用户通过 Demonstration 反馈提供了高质量的输出示例，新样本立即可以被后续请求检索到。不需要 GPU 资源、不需要训练流水线、不需要模型版本管理。它本质上是一种"无需训练的持续学习"机制，特别适合数据量较小但需要快速迭代的场景。

## ChainOfThought（已弃用）

Chain-of-Thought Variant 在源码中已明确标记为弃用：

```rust
// 文件: crates/tensorzero-core/src/variant/chain_of_thought.rs
//! DEPRECATED (#5298 / 2026.2+): Chain of thought variant is deprecated
//! now that reasoning models are prevalent.

pub struct ChainOfThoughtConfig {
    pub inner: ChatCompletionConfig,
}
```

它本质上是一个包装了 `ChatCompletionConfig` 的薄层，在推理前自动注入引导模型进行分步思考的提示。随着 OpenAI o1 系列和 Claude 等原生推理模型的普及，模型本身已经具备了深度推理能力。用户现在应直接使用 `chat_completion` Variant 并配置 `reasoning_effort` 等参数来获得更好的推理效果。弃用而非删除的处理方式保证了现有配置的兼容性，体现了负责任的 API 演进策略。

## 本章小结

TensorZero 的高级 Variant 策略体现了"组合优于单一"的设计哲学。Best-of-N 通过并行推理和评估模型择优，以可控的延迟成本换取输出质量提升，评估模型的"先思考再选择"设计提高了选择准确性。Mixture-of-N 通过融合器综合多个候选结果的优点，适合需要多视角整合的复杂任务。DICL 利用嵌入检索和历史反馈实现即时的上下文学习，无需微调即可持续优化。这三种策略都基于现有的 `ChatCompletionConfig` 构建，充分复用了模型推理和模板渲染等基础设施。已弃用的 ChainOfThought 则提醒我们，优秀的框架设计应该随着技术生态的演进而适时精简。
