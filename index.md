---
layout: home

hero:
  name: TensorZero 源码解析
  text: 面向生产的 LLM Gateway
  tagline: 结构化推理与实验反馈闭环
  image:
    src: /logo.png
    alt: TensorZero
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: 完整目录
      link: /contents

features:
  - icon:
      src: /icons/gateway.svg
    title: Rust 高性能 Gateway
    details: 基于 Axum 构建的统一 LLM 网关，p99 延迟不到 1ms，支持 18+ 家 Provider 自动路由与回退
  - icon:
      src: /icons/structured.svg
    title: 结构化推理
    details: Function / Variant / Model 三层抽象，JSON Schema 验证、Tool Use、MiniJinja 模板引擎深度集成
  - icon:
      src: /icons/experiment.svg
    title: 内置实验框架
    details: Static 加权采样、Adaptive Thompson Sampling、Namespace 分组，A/B 测试与自适应路由开箱即用
  - icon:
      src: /icons/feedback.svg
    title: 反馈优化闭环
    details: 从 Feedback 收集到 Metric 聚合，再到 SFT / GEPA / DICL 优化器，形成完整的数据飞轮
---
