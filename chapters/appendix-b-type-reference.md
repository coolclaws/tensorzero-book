# 附录 B 核心类型速查

> "类型是系统的骨架。" —— 本附录列出 TensorZero 源码中最重要的类型定义及其所在文件，便于读者在阅读源码时快速定位。

## B.1 函数与变体

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `FunctionConfig` | `crates/tensorzero-core/src/function/function_config.rs` | 函数配置枚举，区分 Chat 和 Json 两种类型 |
| `FunctionConfigChat` | `crates/tensorzero-core/src/function/function_config.rs` | Chat 函数配置，含 variants、tools、tool_choice 等字段 |
| `FunctionConfigJson` | `crates/tensorzero-core/src/function/function_config.rs` | JSON 函数配置，含 output_schema 和 json_mode_tool_call_config |
| `FunctionConfigType` | `crates/tensorzero-core/src/function/function_config.rs` | 函数类型枚举（Chat / Json），用于运行时类型判断 |
| `VariantConfig` | `crates/tensorzero-core/src/variant/mod.rs` | 变体配置枚举，包含 ChatCompletion、DICL、BestOfN、MixtureOfN 等变体类型 |

## B.2 模型与 Provider

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `ModelConfig` | `crates/tensorzero-core/src/model.rs` | 模型配置，含路由列表、Provider 映射和超时设置 |
| `ProviderConfig` | `crates/tensorzero-core/src/model.rs` | Provider 配置枚举，覆盖 OpenAI、Anthropic、AWS Bedrock 等所有支持的提供商 |
| `ToolCallConfig` | `crates/tensorzero-core/src/tool/config.rs` | 工具调用配置，定义可用工具列表和调用约束 |

## B.3 推理类型

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `Input` | `crates/tensorzero-types/src/message.rs` | 推理输入，包含 system prompt 和 messages 列表 |
| `ModelInput` | `crates/tensorzero-core/src/inference/types/mod.rs` | 模板渲染后的模型输入，system 为 String，messages 为 `ResolvedRequestMessage` 列表 |
| `ResolvedInput` | `crates/tensorzero-core/src/inference/types/resolved_input.rs` | 完整的解析后输入，包含 messages 和 system，用于模板渲染 |
| `RequestMessage` | `crates/tensorzero-core/src/inference/types/mod.rs` | 原始请求消息，带 role 和 content blocks |
| `ResolvedRequestMessage` | `crates/tensorzero-core/src/inference/types/resolved_input.rs` | 解析后的请求消息，content 为 `Vec<ResolvedContentBlock>` |
| `InferenceResult` | `crates/tensorzero-core/src/inference/types/mod.rs` | 推理结果枚举，包含 Chat 和 Json 两种输出类型 |
| `Usage` | `crates/tensorzero-core/src/inference/types/usage.rs` | Token 使用量统计，含 input_tokens、output_tokens 和 cost |

## B.4 实验与反馈

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `ExperimentationConfig` | `crates/tensorzero-core/src/experimentation/mod.rs` | 实验配置枚举，支持 BestOfN、MixtureOfN、Bandit 等策略 |

## B.5 评估类型

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `EvaluatorConfig` | `crates/tensorzero-core/src/evaluations/mod.rs` | 评估器配置枚举，含 ExactMatch、LLMJudge、ToolUse、Regex 四种类型 |
| `EvaluationCoreArgs` | `crates/evaluations/src/types.rs` | 评估执行参数，包含 executor、db、evaluators、variant 等 |
| `EvaluatorStats` | `crates/evaluations/src/stats.rs` | 评估统计结果，含 mean、stderr、count |
| `EvaluationInfo` | `crates/evaluations/src/stats.rs` | 单个数据点的评估信息，含 datapoint、response 和评估分数 |
| `EvaluationUpdate` | `crates/evaluations/src/stats.rs` | 评估更新枚举，区分 Success、Error 和 RunInfo |

## B.6 优化器类型

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `OptimizerConfig` | `crates/tensorzero-core/src/optimization/mod.rs` | 优化器配置枚举，含 DICL、OpenAISFT、GEPA 等变体 |
| `OptimizationJobHandle` | `crates/tensorzero-core/src/optimization/mod.rs` | 优化任务句柄枚举，每种优化器对应一个变体 |
| `OptimizationJobInfo` | `crates/tensorzero-core/src/optimization/mod.rs` | 优化任务状态，Completed 携带 OptimizerOutput，或 Pending |
| `OptimizerOutput` | `crates/tensorzero-core/src/optimization/mod.rs` | 优化器输出，通常为新的 Variant 配置 |
| `RenderedSample` | `crates/tensorzero-core/src/stored_inference.rs` | 渲染后的训练样本，含 ModelInput、StoredInput、输出和工具参数 |

## B.7 Autopilot 类型

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `ToolContext` | `crates/durable-tools/src/context.rs` | TaskTool 执行上下文，提供 step()、call_tool() 等方法 |
| `ToolAppState` | `crates/durable-tools/src/context.rs` | 工具应用状态，含 PgPool、ToolRegistry 和 TensorZeroClient |
| `ToolExecutor` | `crates/durable-tools/src/executor.rs` | 工具执行器，管理注册、启动和 Worker |
| `ToolHandle` | `crates/durable-tools/src/context.rs` | 工具调用句柄，区分 Async（TaskTool）和 Sync（SimpleTool） |
| `AutopilotClient` | `crates/autopilot-client/src/client.rs` | Autopilot HTTP 客户端，支持 SSE 流和工具授权 |

## B.8 认证与可观测性

| 类型名 | 所在文件 | 说明 |
|--------|---------|------|
| `TensorZeroApiKey` | `crates/tensorzero-auth/src/key.rs` | 解析后的 API Key，含 public_id 和 hashed_long_key |
| `OverheadTimingLayer` | `crates/tensorzero-core/src/observability/overhead_timing.rs` | tracing Layer，计算 TensorZero 内部处理开销 |
| `ConnectionDropGuard` | `crates/tensorzero-core/src/observability/request_logging.rs` | 请求日志守卫，RAII 模式确保指标记录 |

## 本章小结

本附录覆盖了 TensorZero 中约 40 个核心类型。这些类型分布在 `tensorzero-core`、`tensorzero-types`、`evaluations`、`tensorzero-optimizers`、`durable-tools`、`autopilot-client` 和 `tensorzero-auth` 等 crate 中。类型命名遵循 Rust 社区惯例：`Config` 后缀表示配置数据，`Info` 后缀表示运行时信息，枚举表示互斥的变体选择。建议将本附录与 IDE 的"Go to Definition"功能配合使用，以获得最佳的源码阅读体验。
