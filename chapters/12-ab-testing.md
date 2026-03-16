# 第十二章 A/B 测试与自适应路由

> 经典的 A/B 测试需要预先确定样本量和运行时间，在实验结束前不会根据中间结果调整策略。自适应路由则打破了这一限制，在实验进行过程中根据反馈数据动态调整流量分配。TensorZero 同时支持这两种范式，让用户根据场景自由选择确定性与探索性之间的平衡点。

## StaticExperimentationConfig：固定权重分配

静态实验配置是最直观的 A/B 测试形式，它在实验开始时确定好流量比例，整个实验期间保持不变。核心结构非常简洁：

```rust
// 文件: crates/tensorzero-core/src/experimentation/static_experimentation.rs
pub struct StaticExperimentationConfig {
    pub candidate_variants: WeightedVariants,
    pub fallback_variants: Vec<String>,
}
```

`candidate_variants` 是参与实验的候选 Variant 集合，每个 Variant 都关联一个权重值。`fallback_variants` 是当所有候选都不可用时的备选列表，按优先级排序。这种候选加回退的双层设计贯穿整个实验框架——候选集负责正常的实验流量分配，回退集则保障极端情况下的服务可用性。

配置验证在加载阶段就会检查多种错误条件：候选和回退中的 Variant 名必须在函数中实际存在，两个列表之间不能有重复，权重不能为负数。如果所有候选权重为零且没有回退 Variant，配置也会被拒绝——因为这意味着运行时永远无法选出任何 Variant。

### WeightedVariants 的灵活反序列化

`WeightedVariants` 是一个包装 `BTreeMap<String, f64>` 的新类型，巧妙地支持了两种反序列化格式：

```rust
// 文件: crates/tensorzero-core/src/experimentation/static_experimentation.rs
pub struct WeightedVariants(BTreeMap<String, f64>);
```

当用户在 TOML 配置中提供数组形式 `["variant_a", "variant_b"]` 时，通过自定义的 `Visitor` 实现，每个 Variant 自动分配权重 1.0，即均匀分配。当用户提供映射形式 `{"variant_a": 0.7, "variant_b": 0.3}` 时，则使用显式权重。反序列化过程还会检查重复的 Variant 名称，确保数据一致性。

这种双模式设计大幅降低了简单场景的配置门槛。大多数 A/B 测试只需要均匀流量分配，用户只需列出 Variant 名称即可。需要精确控制时再切换到显式权重模式，整个过程无需变更配置结构。

### 加权采样算法的实现细节

静态实验的采样通过 `sample_weighted` 纯函数实现，它不持有任何状态：

```rust
// 文件: crates/tensorzero-core/src/experimentation/static_experimentation.rs
pub(crate) fn sample_weighted(
    active_variants: &BTreeMap<String, Arc<VariantInfo>>,
    candidate_variants: &BTreeMap<String, f64>,
    fallback_variants: &[String],
    uniform_sample: f64,
) -> Result<String, Error> {
    let total_weight = active_variants.keys()
        .map(|name| candidate_variants.get(name).unwrap_or(&0.0))
        .sum::<f64>();
    if total_weight <= 0.0 {
        for variant_name in fallback_variants {
            if active_variants.contains_key(variant_name) {
                return Ok(variant_name.clone());
            }
        }
        Err(ErrorDetails::NoFallbackVariantsRemaining.into())
    } else {
        let random_threshold = uniform_sample * total_weight;
        let mut cumulative_weight = 0.0;
        // ...累积权重采样
    }
}
```

算法首先计算所有活跃候选 Variant 的总权重。如果总权重为零——所有候选都已被移除或不可用——则按顺序从回退列表中选取第一个可用的 Variant。否则，使用经典的累积分布采样。将均匀样本值乘以总权重得到阈值，然后遍历候选集，找到累积权重首次超过阈值的 Variant。

这里使用 `BTreeMap` 而非 `HashMap` 有其深意。`BTreeMap` 的键按字典序排列，配合确定性的均匀样本值（基于 Episode ID 的 SHA-256 哈希），保证了给定输入下的采样结果完全可复现。如果使用 `HashMap`，迭代顺序在不同运行间可能不同，会破坏确定性保证。

代码中还处理了浮点精度导致的极端情况：当所有候选的累积权重都未超过阈值时（极罕见的浮点精度边界），会选择最后一个正权重候选作为兜底，而非随意返回。

## AdaptiveExperimentationConfig：自适应路由架构

当用户希望系统自动发现最佳 Variant 而非手动设定流量比例时，自适应实验配置登场：

```rust
// 文件: crates/tensorzero-core/src/experimentation/adaptive_experimentation.rs
pub struct AdaptiveExperimentationConfig {
    pub algorithm: AdaptiveExperimentationAlgorithm,
    pub inner: TrackAndStopConfig,
}

pub enum AdaptiveExperimentationAlgorithm {
    #[default]
    TrackAndStop,
}
```

当前唯一支持的算法是 Track-and-Stop。枚举虽然只有一个变体，但这种架构预留了清晰的扩展点——未来添加 Thompson Sampling 或 UCB 等新算法只需在枚举中增加变体，而 `load()` 方法负责分发到对应的配置加载逻辑。配置中 Track-and-Stop 的参数通过 `#[serde(flatten)]` 被扁平化到自适应配置层级，简化了 TOML 配置的嵌套深度。

## Track-and-Stop 算法：三阶段实验策略

Track-and-Stop 是一种基于 Bandit 理论的自适应实验策略，它会根据观测到的反馈数据自动调整采样概率，并在有足够统计证据时自动终止实验：

```rust
// 文件: crates/tensorzero-core/src/experimentation/track_and_stop/mod.rs
pub struct TrackAndStopConfig {
    metric: String,
    candidate_variants: Vec<String>,
    fallback_variants: Vec<String>,
    min_samples_per_variant: u64,  // 默认 10
    delta: f64,                     // 默认 0.05
    epsilon: f64,
    update_period: Duration,        // 默认 300 秒
    min_prob: Option<f64>,
    max_samples_per_variant: Option<u64>,  // 默认 10000
    state: Arc<ArcSwap<TrackAndStopState>>,
}
```

算法分为三个阶段。**Nursery 阶段**是冷启动期：每个新 Variant 使用轮询采样（Round-Robin），直到积累了 `min_samples_per_variant` 条反馈数据。**Bandit 阶段**是核心探索期：后台任务每隔 `update_period` 重新从数据库查询反馈数据，计算渐近最优采样概率，通过 `ArcSwap` 原子替换共享状态，使前台采样逻辑能够立即看到新的概率分布。**Stopping 阶段**是收敛期：当统计检验确定某个 Variant 在置信度 `delta` 和容差 `epsilon` 内显著优于其他 Variant 时，实验自动停止，所有流量切换到获胜者。

### TrackAndStopState 状态机

状态机的设计覆盖了所有可能的实验阶段组合：

```rust
// 文件: crates/tensorzero-core/src/experimentation/track_and_stop/mod.rs
pub enum TrackAndStopState {
    Stopped { winner_variant_name: String },
    NurseryOnly(Nursery),
    BanditsOnly { sampling_probabilities: HashMap<String, f64> },
    NurseryAndBandits { nursery: Nursery, sampling_probabilities: HashMap<String, f64> },
    NurseryAndStopped { nursery: Nursery, stopped_variant_name: String },
}
```

五个状态中，`NurseryAndBandits` 是最常见的过渡状态：部分 Variant 已经积累了足够数据进入 Bandit 阶段，另一部分新 Variant 仍在 Nursery 中冷启动。`NurseryAndStopped` 处理一种特殊的场景：旧的 Variant 集已经产生了获胜者，但新加入的 Variant 需要在 Nursery 中积累数据后再重新进入竞争。

### Nursery 的无锁轮询

Nursery 使用原子计数器实现线程安全的轮询采样：

```rust
// 文件: crates/tensorzero-core/src/experimentation/track_and_stop/mod.rs
fn get_variant_idx_round_robin(&self) -> u64 {
    self.index.fetch_add(1, Ordering::Relaxed) % self.variants.len() as u64
}
```

`fetch_add` 的原子性保证了高并发场景下每个 Variant 都能获得大致相等的采样机会。`Relaxed` 内存序足够，因为这里不需要与其他操作建立 happens-before 关系，仅需要原子递增本身的正确性。

## Namespace 分组路由的实际应用

命名空间机制使得同一函数可以针对不同场景执行不同的实验策略。一个典型的应用场景是按部署环境分流：开发环境中使用自适应实验快速探索新 Variant，预发布环境中进行固定比例的 A/B 测试验证结论，生产环境中只使用经过验证的稳定 Variant。

自适应算法还支持按 `namespace` 过滤反馈数据。这意味着 "premium_users" 命名空间的自适应实验只会参考高端用户的反馈，不会被其他用户群体的数据所干扰。`max_samples_per_variant` 参数限制参与统计的最近样本数，避免历史数据对当前决策造成过大影响。

## 本章小结

TensorZero 的实验系统提供了两种互补的策略。`StaticExperimentationConfig` 通过 `WeightedVariants` 和累积分布采样实现经典 A/B 测试，`BTreeMap` 保证了采样的确定性和可复现性，双模式反序列化降低了配置复杂度。`AdaptiveExperimentationConfig` 通过 Track-and-Stop 算法实现自适应路由，分为 Nursery 冷启动、Bandit 探索和 Stopping 收敛三个阶段，使用 `ArcSwap` 实现前后台无锁的状态同步。候选加回退的双层架构贯穿两种策略，在实验探索与服务可靠性之间取得了平衡。命名空间覆盖机制使精细化的用户群体分流和环境隔离成为可能。
