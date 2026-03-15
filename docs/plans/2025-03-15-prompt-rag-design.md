# VecPrompts - 提示词 RAG 应用设计文档

## 概述

构建一个提示词 RAG（检索增强生成）应用：
1. 将多个来源的提示词写入向量数据库
2. 用户输入需求后，检索相关提示词并由 LLM 融合改写成新提示词

## 技术选型

| 组件 | 选择 | 说明 |
|------|------|------|
| 向量数据库 | ChromaDB | 轻量级，纯 Python，无需额外服务 |
| LLM/Embedding | SiliconFlow | 配置在 .env，兼容 OpenAI API |
| 包管理 | uv | 虚拟环境在 .venv |
| CLI 交互 | prompt-toolkit | 解决汉字输入问题 |

## 项目结构

```
VecPrompts/
├── .env                    # SiliconFlow 配置
├── .venv/                  # uv 虚拟环境
├── pyproject.toml          # uv 依赖管理
├── ingest.py               # 数据导入脚本
├── prompt_rag.py           # 主程序 CLI
└── chroma_db/              # ChromaDB 持久化存储
```

## 数据源

| 数据源 | 路径 | 规模 | 格式 |
|--------|------|------|------|
| prompts.csv | ~/code-universe/prompts.chat/prompts.csv | ~74,892 条 | CSV (act, prompt, for_devs, type, contributor) |
| AI工具提示词 | ~/code-universe/system-prompts-and-models-of-ai-tools/ | ~100 文件 | .txt/.md/.json |

## Parent-Child Chunking 策略

### 问题
- 整文档 embedding 精度下降，往往只代表文档前面部分
- 长 AI 工具提示词（如 Cursor Agent 38KB）需要 chunk 但不能破坏结构

### 解决方案
采用 Parent-Child Chunking：
- **Child chunks**：按 `##` 标题分割，用于精确检索
- **Parent**：完整文档，作为返回上下文
- 检索时匹配 child，通过 `parent_id` 获取完整 parent

### 存储结构

```python
# prompts.csv 的记录（无需 Parent-Child）
{
    "id": "csv_001",
    "document": "I want you to act as a linux terminal...",
    "metadata": {
        "source": "prompts_csv",
        "name": "Linux Terminal",
        "type": "role_play"
    }
}

# AI工具的 Parent
{
    "id": "cursor_agent_parent",
    "document": "完整 38KB 提示词...",
    "metadata": {
        "source": "ai_tools",
        "tool_name": "Cursor",
        "file_name": "Agent Prompt 2.0.txt",
        "is_parent": True
    }
}

# AI工具的 Child chunks
{
    "id": "cursor_agent_chunk_1",
    "document": "<communication>部分的完整内容...",
    "metadata": {
        "source": "ai_tools",
        "tool_name": "Cursor",
        "parent_id": "cursor_agent_parent",
        "section": "communication",
        "is_parent": False
    }
}
```

## CLI 交互设计

使用 `prompt-toolkit` 解决汉字输入删除问题，提供交互式体验：

```
$ python prompt_rag.py

🔮 VecPrompts - 提示词 RAG 助手
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

请输入您的需求（输入 :q 退出）：
> 我需要一个帮助写Python单元测试的提示词

🔍 正在检索相关提示词...
   找到 5 条相关参考

✨ 正在生成提示词...

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【生成的提示词】
I want you to act as a Python testing expert...

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 处理流程

```
用户需求
    ↓
① Embedding (SiliconFlow)
    ↓
② 向量检索 (ChromaDB)
    ├── 匹配到 child chunk → 获取 parent 完整文档
    └── 匹配到 prompts.csv 记录 → 直接使用
    ↓
③ 组装上下文
    - 检索到的 top-k 提示词
    - 用户原始需求
    ↓
④ LLM 融合改写 (SiliconFlow)
    ↓
⑤ 输出新生成的提示词
```

## LLM 改写 Prompt 模板

```
你是一个提示词专家。用户需要一个提示词，我们检索到了以下相关参考：

【参考提示词 1】(来源: Cursor Agent)
{prompt_1}

【参考提示词 2】(来源: prompts.csv - Linux Terminal)
{prompt_2}
...

【用户需求】
{user_query}

请参考上述提示词的风格、结构和技巧，融合改写成一个符合用户需求的新提示词。
要求：
1. 保持提示词的完整性和可用性
2. 借鉴参考提示词的优秀写法
3. 直接输出改写后的提示词，无需解释
```

## 依赖

```toml
[project]
name = "vecprompts"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "chromadb>=0.4.0",
    "openai>=1.0.0",
    "python-dotenv>=1.0.0",
    "prompt-toolkit>=3.0.0",
]
```

## 环境配置

```bash
# SiliconFlow 配置
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_API_KEY=sk-xxx
SILICONFLOW_MODEL=Qwen/Qwen2.5-72B-Instruct
SILICONFLOW_EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5

# ChromaDB
CHROMA_PERSIST_DIR=./chroma_db
```

## 使用方式

```bash
# 1. 安装依赖
uv sync

# 2. 导入数据（只需运行一次）
uv run python ingest.py

# 3. 启动交互式 CLI
uv run python prompt_rag.py
```
