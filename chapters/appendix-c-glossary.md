# 附录 C 名词解释

> "术语的混乱是理解的最大障碍。" —— TensorZero 引入了一套独特的概念体系来描述从推理到优化的完整流程。本附录对这些核心术语进行统一定义，便于读者在阅读正文时快速参考。

## 核心概念

### Function（函数）

TensorZero 中的逻辑调用单元，对应一个具体的 AI 任务（如"内容摘要"或"情感分析"）。每个 Function 定义了输入 schema、输出类型（Chat 或 Json）和可用工具。Function 本身不绑定任何特定模型，而是通过 Variant 间接关联。配置类型为 `FunctionConfig`，分为 `FunctionConfigChat` 和 `FunctionConfigJson`。

### Variant（变体）

Function 的一种具体实现方式。同一个 Function 可以拥有多个 Variant，每个 Variant 指定不同的模型、prompt 模板或推理策略。Variant 是实验和优化的最小单位——A/B 测试在 Variant 之间进行，优化器输出新的 Variant 配置。常见类型包括 `ChatCompletion`、`DICL`、`BestOfN`、`MixtureOfN` 等。

### Model（模型）

对一个 LLM 模型的抽象，定义了该模型的路由策略和 Provider 列表。一个 Model 可以配置多个 Provider 作为 fallback。配置类型为 `ModelConfig`。

### Provider（提供商）

具体的模型服务提供商实例，如 OpenAI、Anthropic、AWS Bedrock、GCP Vertex 等。每个 Provider 配置包含 API endpoint、认证方式和特定参数。配置类型为 `ProviderConfig`。

## 推理与数据

### Episode（情节）

一组相关推理请求的逻辑分组。同一个 Episode 内的多次推理共享上下文，例如一次多轮对话中的所有交互。Episode 通过 `episode_id`（UUID v7）标识，用于关联推理和反馈数据。

### Inference（推理）

单次 AI 模型调用及其结果。每次推理记录包含输入、输出、使用的 Variant、token 用量等信息。推理 ID 为 UUID v7 格式，同时作为时间戳使用。

### Feedback（反馈）

对推理结果的评价信号。反馈与特定的 Metric 关联，可以是布尔值（如"回答是否正确"）、浮点数（如"质量评分 0-1"）或自由评论。反馈数据驱动实验决策和优化过程。

### Metric（指标）

反馈的类型定义。每个 Metric 指定数据类型（Boolean 或 Float）和优化方向（Maximize 或 Minimize）。例如，"accuracy" 可能是一个需要最大化的 Boolean 指标。

### Namespace（命名空间）

实验配置的作用域。不同的 Namespace 可以独立运行不同的实验策略，互不干扰。例如，可以为不同的用户群组或功能模块配置不同的 Namespace。

## 实验策略

### BestOfN（N 选最优）

一种推理策略，同时调用 N 个候选 Variant，然后通过 Judge 模型选出最佳结果返回。以更高的推理成本换取更好的输出质量。

### MixtureOfN（N 路混合）

一种推理策略，从多个候选 Variant 中随机选择并融合结果。与 BestOfN 类似，但评选逻辑不同。

### Implicit Tool（隐式工具）

JSON 模式下自动创建的虚拟工具。当 Function 配置了 JSON output schema 时，系统会自动生成一个 tool definition 来引导模型输出符合 schema 的 JSON。用户无需手动配置此工具。

### JsonMode（JSON 模式）

Function 的一种输出模式，要求模型返回结构化 JSON 数据。通过 Implicit Tool 或 Provider 原生 JSON 模式实现。输出经过 schema 验证，不符合规范的输出会触发重试。

## 优化策略

### DICL（判别式上下文学习）

Discriminative In-Context Learning 的缩写。一种基于嵌入相似度的 few-shot 优化策略：为训练样本生成嵌入向量并存储在数据库中，推理时从中检索最相似的 k 个样本作为上下文示例。特点是零延迟（优化过程同步完成）、无需微调。

### GEPA（遗传进化提示适应）

Genetic Evolutionary Prompt Adaptation 的缩写。一种基于遗传算法的 prompt 优化策略，通过 analyze（分析）、mutate（变异）、evaluate（评估）和 validate（验证）四个步骤迭代改进 prompt 模板。使用 Pareto 前沿筛选保留多目标最优的变体。

### SFT（监督微调）

Supervised Fine-Tuning 的缩写。使用历史推理中的高质量输入-输出对来微调模型。TensorZero 支持通过 OpenAI、Fireworks、Together 和 GCP Vertex 四个平台进行 SFT。

### RFT（强化微调）

Reinforcement Fine-Tuning 的缩写。OpenAI 特有的微调方式，使用偏好数据（preferred/dispreferred outputs）而非直接的输入-输出对来训练模型。与 SFT 共享相似的任务管理流程。

## Autopilot 系统

### TaskTracker（任务追踪器）

Tokio 生态中的异步任务管理工具（`tokio_util::task::TaskTracker`）。TensorZero 使用它管理后台延迟任务（如数据库写入、限流更新），确保在 Gateway 关闭时所有后台任务都能优雅完成。

### Durable Tool（持久化工具）

基于 `durable-tools` crate 的工具抽象，分为 TaskTool 和 SimpleTool 两类。具备检查点、重试和崩溃恢复能力。在 Autopilot 系统中用于实现可靠的 AI Agent 工作流。

### Autopilot

TensorZero 的持久化 AI Agent 执行系统。由三个 crate 组成：`durable-tools`（基础框架）、`autopilot-worker`（任务执行器）和 `autopilot-client`（HTTP 客户端）。Autopilot 让 LLM 能够在持久化环境中编排工具调用，即使面对进程重启也能从检查点恢复执行。

## 本章小结

本附录定义了 TensorZero 体系中的 20 余个核心术语，涵盖从基础概念（Function、Variant、Model）到高级策略（DICL、GEPA、SFT）再到执行框架（Durable Tool、Autopilot）的完整词汇表。这些术语在源码和配置文件中被广泛使用，理解它们的精确含义是深入阅读源码的前提。建议将本附录作为阅读正文时的常备参考。
