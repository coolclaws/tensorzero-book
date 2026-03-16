# 第十四章 数据库抽象层

> LLM 网关的数据需求与传统 Web 应用截然不同：推理日志是高频追加的时序数据，反馈数据需要跨表的复杂聚合查询，缓存层要求亚毫秒级的读写延迟。TensorZero 没有试图用一种数据库满足所有需求，而是通过精心设计的 Trait 体系和多后端架构来分别满足这些异构的数据访问模式。

## Trait 体系：细粒度的关注点分离

TensorZero 没有使用单一的"数据库连接"接口，而是将数据访问拆分为多个高度聚焦的 Trait。每个 Trait 只关注一类数据操作，模块之间的依赖关系因此变得清晰而最小化。核心 Trait 定义在数据库模块的主文件中：

```rust
// 文件: crates/tensorzero-core/src/db/mod.rs
pub trait ClickHouseConnection:
    EpisodeQueries + DatasetQueries + FeedbackQueries + HealthCheckable + Send + Sync {}

pub trait EpisodeQueries: Send + Sync {
    async fn query_episode_table(&self, config: &Config, limit: u32,
        before: Option<Uuid>, after: Option<Uuid>,
        function_name: Option<String>, filters: Option<InferenceFilter>,
    ) -> Result<Vec<EpisodeByIdRow>, Error>;
    async fn query_episode_table_bounds(&self) -> Result<TableBoundsWithCount, Error>;
}
```

`EpisodeQueries` 负责对话 Episode 的查询，支持分页和函数名过滤。`ExperimentationQueries` 负责实验分组的一致性保证——通过 `check_and_set_variant_by_episode` 方法确保同一 Episode 在同一函数下始终使用相同的 Variant。`ConfigQueries` 管理配置快照的读写。`HowdyQueries` 提供系统状态概览数据。

这种细粒度拆分带来两个关键优势。第一，每个模块只依赖它实际使用的查询接口。实验框架只需要 `FeedbackQueries` 来获取反馈统计，完全不关心 `DatasetQueries` 或 `EpisodeQueries`。这种最小依赖原则使得代码的可测试性和可维护性大幅提升。第二，测试时可以使用 `mockall` 库为每个 Trait 生成独立的 Mock 实现，无需构造完整的数据库环境就能验证业务逻辑。

### FeedbackQueries：反馈系统的数据引擎

`FeedbackQueries` 是所有 Trait 中方法最丰富的，它承载了反馈系统的全部读写操作：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub trait FeedbackQueries {
    async fn get_feedback_by_variant(&self, metric_name: &str,
        function_name: &str, variant_names: Option<&Vec<String>>,
        namespace: Option<&str>, max_samples_per_variant: Option<u64>,
    ) -> Result<Vec<FeedbackByVariant>, Error>;

    async fn insert_boolean_feedback(&self, row: &BooleanMetricFeedbackInsert) -> Result<(), Error>;
    async fn insert_float_feedback(&self, row: &FloatMetricFeedbackInsert) -> Result<(), Error>;
    async fn insert_comment_feedback(&self, row: &CommentFeedbackInsert) -> Result<(), Error>;
    async fn insert_demonstration_feedback(&self, row: &DemonstrationFeedbackInsert) -> Result<(), Error>;
}
```

`get_feedback_by_variant` 是自适应实验算法的核心数据源。它返回每个 Variant 的反馈统计——均值、方差和样本数。`namespace` 参数支持按命名空间过滤反馈数据，确保自适应算法只使用目标用户群体的数据。`max_samples_per_variant` 则限制参与统计的样本数量，避免过量的历史数据稀释近期趋势。

### InferenceQueries 与表结构

推理数据的查询通过 `InferenceQueries` trait 提供，而数据写入使用专门的 Insert 类型区分不同的推理形式。Chat 类型推理写入 `ChatInference` 表，JSON 类型推理写入 `JsonInference` 表，底层模型调用写入 `ModelInference` 表。这种按类型分表的设计避免了 Schema 的过度泛化——Chat 推理和 JSON 推理的输出结构截然不同，强行放入同一张表会导致大量空字段。

每条反馈记录都携带 `snapshot_hash` 字段，关联当时的配置快照版本：

```rust
// 文件: crates/tensorzero-core/src/db/feedback.rs
pub struct FloatMetricFeedbackInsert {
    pub id: Uuid,
    pub target_id: Uuid,
    pub metric_name: String,
    pub value: f64,
    pub tags: HashMap<String, String>,
    pub snapshot_hash: SnapshotHash,
}
```

这使得回溯分析成为可能。即使配置已经变更多次，分析人员仍然可以准确知道每条数据是在哪个配置版本下产生的，从而正确解释实验结果。

## ClickHouse 实现：列式存储的时序优势

ClickHouse 是 TensorZero 的默认主存储后端。连接信息通过 trait object 实现了客户端的可替换性：

```rust
// 文件: crates/tensorzero-core/src/db/clickhouse/mod.rs
pub struct ClickHouseConnectionInfo {
    inner: Arc<dyn ClickHouseClient>,
}
```

ClickHouse 的列式存储和高压缩比特别适合 LLM 推理日志这类工作负载。这类数据的特点是写入频率极高、单条记录较大（包含完整的提示和输出文本），但读取通常是按时间范围的聚合查询。列式存储允许查询引擎只扫描需要的列，跳过大体积的文本字段，极大提升了聚合查询的效率。

ClickHouse 模块下的子模块组织清晰，分别对应不同的查询 Trait 实现：`inference_queries.rs` 实现推理数据查询，`feedback.rs` 实现反馈数据操作，`dataset_queries.rs` 实现数据集管理。`migration_manager` 子目录负责数据库 Schema 的版本迁移，`query_builder` 提供类型安全的查询构建器避免 SQL 注入风险。

## Postgres 实现：降低运维门槛的替代方案

对于不希望运维 ClickHouse 集群的团队，TensorZero 提供了功能完整的 Postgres 后端：

```rust
// 文件: crates/tensorzero-core/src/db/postgres/mod.rs
pub enum PostgresConnectionInfo {
    Enabled {
        pool: PgPool,
        batch_sender: Option<Arc<PostgresBatchSender>>,
    },
    Disabled,
}
```

Postgres 实现使用 `sqlx` 连接池管理数据库连接。所有表位于 `tensorzero` Schema 下，通过 `migrations` 目录中的 SQL 文件管理表结构演进。与 ClickHouse 相比，Postgres 的优势在于运维成熟度——大多数团队已经有 Postgres 的运维经验和基础设施。

`batch_sender` 字段揭示了一个关键的性能优化：Postgres 支持批量写入，通过 `PostgresBatchSender` 将多条推理记录合并为单次数据库操作，显著降低了高并发写入的延迟和数据库压力。这种批量策略是应对 LLM 推理日志高写入频率的必要手段。

## DelegatingDatabaseConnection：统一的后端抽象

将 ClickHouse 和 Postgres 统一起来的是委托连接层。`PrimaryDatastore` 枚举决定了观测数据写入哪个后端：

```rust
// 文件: crates/tensorzero-core/src/db/delegating_connection.rs
pub enum PrimaryDatastore {
    ClickHouse,
    Postgres,
    Disabled,
}
```

后端选择支持自动检测和显式配置两种模式。在 `Auto` 模式下，系统优先使用 ClickHouse（如果 `TENSORZERO_CLICKHOUSE_URL` 环境变量已设置），其次 Postgres（如果 `TENSORZERO_POSTGRES_URL` 已设置），最后降级为 `Disabled`。当 `observability.enabled` 显式设为 `true` 时，系统要求对应后端必须可用，否则启动会直接失败并给出清晰的错误信息。这种渐进式配置策略降低了上手门槛——开发者可以不配置任何数据库就启动网关进行本地测试。

## Valkey 缓存层：Redis 兼容的高速缓存

Valkey（Redis 兼容）在 TensorZero 中承担推理缓存和速率限制两个职责：

```rust
// 文件: crates/tensorzero-core/src/db/valkey/mod.rs
pub enum ValkeyConnectionInfo {
    Enabled { connection: Box<ConnectionManager> },
    Disabled,
}
```

缓存操作通过 `CacheQueries` trait 统一抽象：

```rust
// 文件: crates/tensorzero-core/src/db/cache.rs
pub trait CacheQueries: Send + Sync {
    async fn cache_lookup(&self, cache_key: &CacheKey,
        max_age_s: Option<u32>) -> Result<Option<String>, Error>;
    async fn cache_write(&self, cache_key: &CacheKey, data: &str) -> Result<(), Error>;
}
```

`ConnectionManager` 提供自动重连和连接复用，无需显式的连接池管理。值得注意的是，系统区分了完整初始化（通过 `new` 方法，会加载限流 Lua 脚本并迁移旧的速率限制键）和仅缓存初始化（通过 `new_cache_only`），避免了缓存专用实例执行不必要的限流初始化操作。

## 本章小结

TensorZero 的数据库抽象层通过 `EpisodeQueries`、`FeedbackQueries`、`DatasetQueries`、`DICLQueries` 等细粒度 Trait 实现了彻底的关注点分离。ClickHouse 作为默认的列式存储后端，凭借高压缩比和高效聚合查询能力，适合作为大规模推理日志的主存储。Postgres 作为关系型替代方案，降低了运维门槛，批量写入优化确保了写入性能。`DelegatingDatabaseConnection` 通过自动检测和显式配置两种模式统一了后端选择逻辑。Valkey 缓存层提供亚毫秒级的推理缓存和速率限制服务。所有数据记录都关联配置快照哈希，为跨版本的回溯分析提供了坚实的数据基础。
