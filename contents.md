# 完整目录

## 第一部分：宏观认知

- [第 1 章：项目概览](/chapters/01-overview) — TensorZero 的定位、核心特性与架构总览
- [第 2 章：仓库结构](/chapters/02-repo-structure) — Crate 组织、目录布局与构建系统

## 第二部分：核心抽象

- [第 3 章：Function 与 Variant](/chapters/03-function-variant) — FunctionConfig、VariantConfig 与配置层次
- [第 4 章：推理类型系统](/chapters/04-inference-types) — Input 到 StoredInput 的七阶段类型变换
- [第 5 章：Model 与 Provider 抽象](/chapters/05-model-provider) — ModelConfig、ProviderConfig 与路由回退链
- [第 6 章：Tool 与结构化输出](/chapters/06-tool-structured-output) — ToolCallConfig、JSONSchema 与 JsonMode

## 第三部分：推理引擎

- [第 7 章：HTTP Gateway](/chapters/07-http-gateway) — Axum 路由注册、HTTP/2 连接池与请求分发
- [第 8 章：推理端点](/chapters/08-inference-endpoint) — /inference 请求全流程解析
- [第 9 章：流式推理](/chapters/09-streaming) — SSE 流式输出、Chunk 聚合与首包预取
- [第 10 章：批量推理与嵌入](/chapters/10-batch-embeddings) — Batch Inference 与 Embeddings 端点

## 第四部分：实验与路由

- [第 11 章：实验框架](/chapters/11-experimentation) — ExperimentationConfig 与 Variant 选择策略
- [第 12 章：A/B 测试与自适应路由](/chapters/12-ab-testing) — Thompson Sampling、Track & Stop 与 Namespace
- [第 13 章：高级 Variant 策略](/chapters/13-advanced-variants) — BestOfNSampling、MixtureOfN 与 DICL

## 第五部分：数据与反馈

- [第 14 章：数据库抽象层](/chapters/14-database) — ClickHouse、Postgres 与 Valkey 缓存
- [第 15 章：反馈系统](/chapters/15-feedback) — Feedback 端点、Metric 类型与轮询策略
- [第 16 章：数据集与评估](/chapters/16-dataset-evaluation) — Dataset 管理、Evaluator 框架与 LLM Judge

## 第六部分：优化与运维

- [第 17 章：优化器](/chapters/17-optimizers) — SFT、GEPA、DICL 与 RFT 优化管线
- [第 18 章：Autopilot 系统](/chapters/18-autopilot) — Durable Tools 框架与 Autopilot Worker/Client
- [第 19 章：可观测性与认证](/chapters/19-observability-auth) — OpenTelemetry、请求日志与 Auth 中间件

## 附录

- [附录 A：推荐阅读路径](/chapters/appendix-a-reading-path)
- [附录 B：核心类型速查](/chapters/appendix-b-type-reference)
- [附录 C：名词解释](/chapters/appendix-c-glossary)
