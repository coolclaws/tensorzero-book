import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'TensorZero 源码解析',
  description: '面向生产的 LLM Gateway，结构化推理与实验反馈闭环',
  lang: 'zh-CN',
  base: '/',

  head: [
    ['link', { rel: 'icon', type: 'image/png', href: '/logo.png' }],
  ],

  themeConfig: {
    logo: { src: '/logo.png', alt: 'TensorZero' },
    nav: [
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: '目录', link: '/contents' },
      { text: 'GitHub', link: 'https://github.com/coolclaws/tensorzero-book' },
    ],
    sidebar: [
      {
        text: '第一部分：宏观认知',
        items: [
          { text: '01 项目概览', link: '/chapters/01-overview' },
          { text: '02 仓库结构', link: '/chapters/02-repo-structure' },
        ],
      },
      {
        text: '第二部分：核心抽象',
        items: [
          { text: '03 Function 与 Variant', link: '/chapters/03-function-variant' },
          { text: '04 推理类型系统', link: '/chapters/04-inference-types' },
          { text: '05 Model 与 Provider 抽象', link: '/chapters/05-model-provider' },
          { text: '06 Tool 与结构化输出', link: '/chapters/06-tool-structured-output' },
        ],
      },
      {
        text: '第三部分：推理引擎',
        items: [
          { text: '07 HTTP Gateway', link: '/chapters/07-http-gateway' },
          { text: '08 推理端点', link: '/chapters/08-inference-endpoint' },
          { text: '09 流式推理', link: '/chapters/09-streaming' },
          { text: '10 批量推理与嵌入', link: '/chapters/10-batch-embeddings' },
        ],
      },
      {
        text: '第四部分：实验与路由',
        items: [
          { text: '11 实验框架', link: '/chapters/11-experimentation' },
          { text: '12 A/B 测试与自适应路由', link: '/chapters/12-ab-testing' },
          { text: '13 高级 Variant 策略', link: '/chapters/13-advanced-variants' },
        ],
      },
      {
        text: '第五部分：数据与反馈',
        items: [
          { text: '14 数据库抽象层', link: '/chapters/14-database' },
          { text: '15 反馈系统', link: '/chapters/15-feedback' },
          { text: '16 数据集与评估', link: '/chapters/16-dataset-evaluation' },
        ],
      },
      {
        text: '第六部分：优化与运维',
        items: [
          { text: '17 优化器', link: '/chapters/17-optimizers' },
          { text: '18 Autopilot 系统', link: '/chapters/18-autopilot' },
          { text: '19 可观测性与认证', link: '/chapters/19-observability-auth' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录 A：推荐阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录 B：核心类型速查', link: '/chapters/appendix-b-type-reference' },
          { text: '附录 C：名词解释', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],
    outline: { level: [2, 3], label: '本页目录' },
    search: { provider: 'local' },
    footer: {
      message: '基于 MIT 协议发布',
      copyright: 'Copyright © 2025-present',
    },
  },

  markdown: { lineNumbers: true },
})
