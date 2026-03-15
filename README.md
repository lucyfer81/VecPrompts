# VecPrompts

提示词 RAG 应用 - 检索增强生成高质量提示词。

## 功能

- 从 prompts.csv 和 AI 工具提示词库导入数据
- Parent-Child Chunking 处理长文档
- 向量检索相关提示词
- LLM 融合改写生成新提示词

## 安装

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 SILICONFLOW_API_KEY

# 2. 安装依赖
uv sync
```

## 使用

```bash
# 导入数据（首次运行）
uv run python ingest.py

# 启动交互式 CLI
uv run python prompt_rag.py
```

## CLI 命令

| 命令 | 说明 |
|------|------|
| 直接输入需求 | 检索并生成提示词 |
| `:q` | 退出 |
| `:h` | 帮助 |
| `:k N` | 设置返回结果数量 |
