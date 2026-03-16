# 第四章：推理类型系统

> "在 TensorZero 中，一次推理请求不是一个简单的函数调用，而是经历多个精心设计的类型变换阶段。每个阶段都有明确的职责边界，类型系统在编译期保证了不可能跳过任何一步。"

## 类型变换全景

TensorZero 推理引擎的核心设计理念是：用类型系统编码数据处理的每个阶段。源码中的注释清晰地描述了这条变换链：

```
                                              → RequestMessage → StoredRequestMessage
Input → LazyResolvedInput → ResolvedInput
                                              → StoredInput
```

上半分支用于实际模型推理，下半分支用于数据持久化。两条路径从 `ResolvedInput` 分叉，因为推理需要经过模板渲染的请求消息，而存储需要保留原始输入结构。

## 第一阶段：Input

`Input` 是客户端请求反序列化后的原始类型，定义在 `tensorzero-types` crate 中，被 core 重新导出：

```rust
// 文件: crates/tensorzero-core/src/inference/types/mod.rs
pub use tensorzero_types::{Input, InputMessage, InputMessageContent};
```

此时数据保持客户端提交的原始形态：文件可能是 URL（尚未下载），模板参数尚未渲染，遗留格式（如旧版的 `{"type": "text", "value": ...}` 块）尚未标准化。`Input` 的存在是为了保持反序列化的纯粹性——不在反序列化阶段执行任何网络请求或状态变更等副作用操作。这种设计让请求的解析和处理完全解耦，也使得输入校验可以在不触发任何外部交互的情况下完成。

## 第二阶段：LazyResolvedInput

`LazyResolvedInput` 完成两件关键工作：标准化遗留输入格式，以及**构造但不执行**文件获取的 Future。

```rust
// 文件: crates/tensorzero-core/src/inference/types/mod.rs
impl InputExt for Input {
    fn into_lazy_resolved_input(
        self,
        context: &FetchContext<'_>,
    ) -> Result<LazyResolvedInput, Error> {
        Ok(LazyResolvedInput {
            system: self.system,
            messages: self
                .messages
                .into_iter()
                .map(|message| message.into_lazy_resolved_input_message(context))
                .collect::<Result<Vec<LazyResolvedInputMessage>, Error>>()?,
        })
    }
}
```

为什么要"懒"解析？因为 BestOfNSampling 和 MixtureOfN 策略需要将同一份输入分发给多个候选 Variant。如果在这一阶段就下载文件，当输入通过 `Arc` 共享时，所有候选 Variant 可以共享同一个 Future——避免重复下载同一个文件 URL。这是一个精妙的性能优化。

## 第三阶段：ResolvedInput

`ResolvedInput` 通过 `await` 所有懒加载的 Future，将文件 URL 解析为内存中的实际数据：

```rust
// 文件: crates/tensorzero-core/src/inference/types/mod.rs
impl LazyResolvedInput {
    pub async fn resolve(self) -> Result<ResolvedInput, Error> {
        let messages = futures::future::try_join_all(
            self.messages
            // ... 解析每条消息中的文件
        ).await?;
        // ...
    }
}
```

经过这一阶段，所有网络资源都已就绪，后续的处理步骤不需要再做任何 I/O 操作——这是一个重要的分界线。将网络 I/O 集中在这一步完成，使得后续的模板渲染和 Provider 调用逻辑可以保持为纯同步计算，大大简化了错误处理和测试。

值得注意的是，模板在此阶段仍未渲染——这是有意为之的设计。因为不同的 Variant 可能使用完全不同的模板配置，模板渲染必须推迟到确定具体使用哪个 Variant 之后才能进行。

## 第四阶段：RequestMessage

`RequestMessage` 是面向特定 Variant 的推理请求。在这一阶段，MiniJinja 模板引擎会将模板与输入参数渲染为最终的 prompt 文本。模板渲染是不可逆的——一旦渲染完成，就无法回退到 `ResolvedInput`，因为模板变量已经被替换为具体文本。

这也是为什么类型变换在 `ResolvedInput` 处分叉：存储层需要原始输入（包含模板参数），而不是渲染后的文本。

## 第五阶段：StoredRequestMessage

`StoredRequestMessage` 是写入 `ModelInference` 表的数据格式。与 `RequestMessage` 的主要区别是：文件内容被替换为对象存储路径（只存路径，不存文件本体），以减小数据库存储开销。

## 第六阶段：StoredInput

`StoredInput` 用于写入 `ChatInference` 或 `JsonInference` 表。它保留了原始输入的结构（经过模板渲染后），但同样将文件内容替换为存储路径：

```rust
// 文件: crates/tensorzero-core/src/inference/types/mod.rs
pub use stored_input::{
    StoredInput, StoredInputMessage, StoredInputMessageContent, StoredRequestMessage,
};
```

## InputMessageContent：内容的多态性

无论在哪个阶段，消息内容都由 `InputMessageContent` 枚举表达：

```rust
// 文件: crates/tensorzero-types/src/message.rs
pub enum InputMessageContent {
    Text(Text),
    Template(Template),
    ToolCall(ToolCallWrapper),
    ToolResult(ToolResult),
    RawText(RawText),
    Thought(Thought),
    File(File),
    Unknown(Unknown),
}
```

- **Text**：带有模板名称和参数的文本块，会经过 MiniJinja 模板引擎渲染为最终文本
- **Template**：显式的命名模板调用，可以指定任意模板名称和参数对象，提供了比 Text 更灵活的模板使用方式
- **RawText**：不经任何模板渲染的原始文本，直接透传给模型。适用于不需要模板化的固定内容
- **Thought**：模型的推理思考过程块，对应 Anthropic 的 extended thinking 等功能。它可以携带签名信息以验证来源的完整性
- **ToolCall / ToolResult**：工具调用请求和返回结果，构成了 Function Calling 的完整双向协议
- **File**：多模态文件输入，支持图片、PDF 等多种格式
- **Unknown**：Provider 特定的未知内容块，用于透传 TensorZero 尚未显式建模的内容类型（如 Anthropic 的 `redacted_thinking`），保证了系统的前向兼容性

## 文件处理的生命周期

`File` 类型在 `file.rs` 中定义了完整的生命周期：

```rust
// 文件: crates/tensorzero-core/src/inference/types/file.rs
// File 的四种来源：
// - Url：需要下载的 URL
// - Base64：已编码的内联数据
// - ObjectStoragePointer：对象存储的元数据指针
// - ObjectStorage：完整的对象存储文件（元数据 + 数据）
```

文件的生命周期流转为：`File` → `LazyFile`（带有共享 Future）→ `ObjectStorageFile`（完整数据）→ `StoredFile`（仅存储路径）。当需要重新读取存储的文件时，`StoredFile` 可以通过 `reresolve()` 方法从对象存储中重新获取数据。

这种设计确保了三个重要的性能和存储特性。第一，文件只在真正需要时被下载，避免了不必要的网络开销。第二，多个消费者（例如 BestOfN 的多个候选 Variant）可以通过共享 Future 共享同一次下载的结果。第三，持久化到数据库时只存储对象存储的路径引用而非文件内容本身，极大地减少了数据库的存储压力。当后续需要重新访问文件时，可以通过存储路径从对象存储（如 S3 或 GCS）中重新获取。

## 为什么需要这么多阶段

初看之下，六个阶段的类型变换似乎过于复杂。但每个阶段都解决了一个具体问题：

1. **Input**：保持反序列化纯粹，无副作用
2. **LazyResolvedInput**：标准化格式 + 延迟 I/O，支持共享
3. **ResolvedInput**：完成所有 I/O，后续处理纯计算
4. **RequestMessage**：模板渲染，面向特定 Variant
5. **StoredRequestMessage**：持久化模型层输入，文件转为引用
6. **StoredInput**：持久化推理层输入，保留原始结构

Rust 的类型系统在编译期保证了这些阶段的正确性：你无法将 `Input` 直接传递给需要 `ResolvedInput` 的函数，编译器会阻止你跳过文件解析步骤。

## 本章小结

TensorZero 的推理类型系统将一次推理请求分解为六个阶段的类型变换，每个阶段都有明确的职责：从反序列化（Input）、格式标准化与延迟 I/O（LazyResolvedInput）、资源解析（ResolvedInput），到模板渲染（RequestMessage）和持久化（StoredInput/StoredRequestMessage）。`InputMessageContent` 的八种变体覆盖了文本、模板、工具调用、文件等所有内容类型。这套类型系统是 TensorZero 选择 Rust 的核心原因之一——编译期的类型检查替代了运行时的防御性编程。
