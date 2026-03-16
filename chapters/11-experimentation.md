# 第十一章 实验框架

> 在机器学习工程中，模型的迭代不仅仅是训练与部署，更关键的是如何在生产环境中系统性地验证每一次改进。TensorZero 将实验框架内置于网关核心，使得 Variant 选择成为推理流程中不可分割的一部分，这一决策深刻影响了整个系统的架构走向。

## 为什么实验框架是内置的而非外部依赖

许多团队在做 A/B 测试时，会引入外部实验平台（如 LaunchDarkly、Optimizely）来管理流量分配。这种方案在传统 Web 应用中行之有效，但在 LLM 推理场景下存在根本性的矛盾。外部系统无法感知 Variant 的语义——它不知道某个 Variant 使用了哪个模型、什么提示模板、多少温度参数。当需要根据模型输出的质量反馈来动态调整流量分配时，外部系统就更加力不从心了。

TensorZero 将实验框架嵌入网关内部，带来三个核心优势。第一，Variant 选择与推理执行在同一进程内完成，避免了额外的网络往返延迟。在高并发场景下，每次推理请求都需要查询实验分组，外部调用会成为性能瓶颈。第二，实验配置与函数配置共享同一份 TOML 文件，消除了配置漂移的风险。开发者不需要在两个系统中同步维护 Variant 列表和权重信息。第三，自适应算法可以直接访问反馈数据库，无需额外的数据管道即可实现实时的概率更新。

从工程实践角度来看，内置实验框架还有一个隐含的优势：它减少了系统的外部依赖数量。在生产环境中，每多一个外部服务就多一个潜在的故障点。当实验平台出现故障时，推理请求将无法确定应该使用哪个 Variant，可能导致服务降级甚至中断。

## ExperimentationConfig 枚举：三种策略模式

实验框架的运行时核心是 `ExperimentationConfig` 枚举，它以简洁的方式表达了三种截然不同的实验策略：

```rust
// 文件: crates/tensorzero-core/src/experimentation/mod.rs
pub enum ExperimentationConfig {
    /// 未配置实验——从所有活跃 Variant 中均匀采样
    #[default]
    Default,
    Static(StaticExperimentationConfig),
    Adaptive(AdaptiveExperimentationConfig),
}
```

`Default` 表示不进行任何实验控制，所有 Variant 均匀分配流量。这是最简单的起步状态，适合早期开发阶段或不需要实验的生产函数。`Static` 支持固定权重的流量分配，适合传统的 A/B 测试场景，开发者可以精确控制每个 Variant 获得的流量比例。`Adaptive` 则实现自适应路由，系统根据收集到的反馈数据动态调整分配概率，无需人工干预即可找到最佳 Variant。

值得深入探讨的是向后兼容设计。旧版本中存在 `Uniform`、`StaticWeights`、`TrackAndStop` 三种遗留类型。在配置加载阶段，它们会被自动转换为新的类型：

```rust
// 文件: crates/tensorzero-core/src/experimentation/mod.rs
UninitializedExperimentationConfig::Uniform(config) => {
    if warn_deprecated {
        tracing::warn!("Experimentation type `uniform` is deprecated. Use `static` instead.");
    }
    match config.into_static_config() {
        Some(static_config) => { static_config.validate(variants)?;
            Ok(ExperimentationConfig::Static(static_config)) }
        None => Ok(ExperimentationConfig::Default),
    }
}
```

这种"加载时转换"的模式保证了运行时代码只需处理三种类型，降低了后续逻辑的复杂度。弃用警告通过日志输出，温和地引导用户迁移到新的配置格式。

## ExperimentationConfigWithNamespaces：基础配置与命名空间覆盖

真实的生产环境中，同一个函数可能需要对不同用户群体执行不同的实验策略。例如，内部测试人员使用自适应路由快速探索新 Variant，而外部用户则使用经过验证的固定配置。`ExperimentationConfigWithNamespaces` 正是为此而设计的复合结构：

```rust
// 文件: crates/tensorzero-core/src/experimentation/mod.rs
pub struct ExperimentationConfigWithNamespaces {
    pub base: ExperimentationConfig,
    pub namespaces: HashMap<String, ExperimentationConfig>,
}
```

`base` 字段是默认的实验配置，当请求没有指定命名空间或指定的命名空间没有专属配置时使用。`namespaces` 是一个从命名空间名到实验配置的映射。查询逻辑简单而优雅：

```rust
// 文件: crates/tensorzero-core/src/experimentation/mod.rs
pub fn get_for_namespace(&self, namespace: Option<&Namespace>) -> &ExperimentationConfig {
    match namespace {
        Some(ns) => self.namespaces.get(ns.as_str()).unwrap_or(&self.base),
        None => &self.base,
    }
}
```

这种"默认加覆盖"的模式在 TensorZero 的配置体系中反复出现。它在灵活性和简洁性之间取得了精妙的平衡——简单场景下只需定义 `base`，复杂场景下按需添加命名空间覆盖，而无需为每个命名空间重复完整的配置内容。

配置加载的过程同样体现了这种层次化设计。`UninitializedExperimentationConfigWithNamespaces` 在 TOML 配置中使用 `#[serde(flatten)]` 将基础配置扁平化，而 `namespaces` 字段则是一个独立的子表。这让配置文件的可读性大大提高。

## VariantSampler Trait：统一的选择接口

所有实验策略都实现了 `VariantSampler` trait，它定义了 Variant 选择的完整生命周期接口：

```rust
// 文件: crates/tensorzero-core/src/experimentation/mod.rs
pub trait VariantSampler {
    async fn setup(&self, db: Arc<dyn FeedbackQueries + Send + Sync>,
        function_name: &str, postgres: &PostgresConnectionInfo,
        cancel_token: CancellationToken) -> Result<(), Error>;
    async fn sample(&self, function_name: &str, episode_id: Uuid,
        active_variants: &mut BTreeMap<String, Arc<VariantInfo>>,
        postgres: &PostgresConnectionInfo) -> Result<(String, Arc<VariantInfo>), Error>;
    fn allowed_variants(&self) -> impl Iterator<Item = &str> + '_;
}
```

`setup` 在网关启动时被调用一次。对于静态实验，这个方法基本是空操作；但对于自适应实验，它会启动后台概率更新任务，并接受 `CancellationToken` 以便优雅关闭。`sample` 是每次推理请求的核心方法，注意它接受的是 `&mut BTreeMap`——被选中的 Variant 会从集合中移除，这样后续的重试逻辑就不会再次选择同一个 Variant。`allowed_variants` 返回当前策略允许使用的所有 Variant 名称迭代器，防止回退机制选择被实验排除在外的 Variant。

## 确定性采样：哈希保证一致性

Variant 选择的确定性是通过 `get_uniform_value` 函数实现的：

```rust
// 文件: crates/tensorzero-core/src/experimentation/mod.rs
pub(crate) fn get_uniform_value(function_name: &str, episode_id: &Uuid) -> f64 {
    let mut hasher = Sha256::new();
    hasher.update(function_name.as_bytes());
    hasher.update(episode_id.as_bytes());
    let hash_value = hasher.finalize();
    let truncated_hash =
        u32::from_be_bytes([hash_value[0], hash_value[1], hash_value[2], hash_value[3]]);
    truncated_hash as f64 / (u32::MAX as f64 + 1.0)
}
```

该函数将函数名与 Episode ID 组合后进行 SHA-256 哈希，截取前 4 字节转换为 `[0, 1)` 区间的均匀分布浮点数。除数使用 `u32::MAX + 1.0` 而非 `u32::MAX`，确保结果严格小于 1.0，避免累积权重采样时因浮点精度导致的边界问题。

这个设计决策对多轮对话至关重要。同一个 Episode 在同一个函数下，无论调用多少次推理，选择的 Variant 始终相同。用户在一个对话 Episode 内的所有交互都会路由到同一个 Variant，确保了体验的一致性。同时，不同函数使用相同 Episode ID 时会得到不同的哈希值，这意味着 Variant 选择是按函数独立的，避免了跨函数的采样偏差。

## 本章小结

TensorZero 的实验框架通过 `ExperimentationConfig` 枚举提供了三种策略模式：默认均匀、静态权重和自适应路由。遗留配置类型在加载阶段自动转换，确保运行时代码的简洁性。`ExperimentationConfigWithNamespaces` 支持按命名空间覆盖实验配置，实现精细化的流量控制。`VariantSampler` trait 统一了所有策略的生命周期接口，包括初始化、采样和 Variant 枚举。基于 SHA-256 的确定性采样保证了同一 Episode 内的一致性，同时保持跨函数的独立性。将实验框架内置于网关而非依赖外部服务，使得 Variant 选择与推理执行紧密耦合，消除了配置漂移、网络延迟和额外故障点的风险。
