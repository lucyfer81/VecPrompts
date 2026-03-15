# VecPrompts 实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 构建提示词 RAG 应用，支持从多个数据源导入提示词到向量库，并通过交互式 CLI 检索和生成新提示词。

**Architecture:** ChromaDB 存储向量，SiliconFlow 提供 Embedding 和 LLM 能力。采用 Parent-Child Chunking 策略处理长 AI 工具提示词，child 用于检索，parent 提供完整上下文。

**Tech Stack:** Python 3.10+, ChromaDB, OpenAI SDK (兼容 SiliconFlow), prompt-toolkit, uv

---

## Task 1: 项目初始化

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`

**Step 1: 创建 pyproject.toml**

```toml
[project]
name = "vecprompts"
version = "0.1.0"
description = "Prompt RAG application with vector search"
requires-python = ">=3.10"
dependencies = [
    "chromadb>=0.4.0",
    "openai>=1.0.0",
    "python-dotenv>=1.0.0",
    "prompt-toolkit>=3.0.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

**Step 2: 创建 .env.example**

```bash
# SiliconFlow 配置
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_API_KEY=your-api-key-here
SILICONFLOW_MODEL=Qwen/Qwen2.5-72B-Instruct
SILICONFLOW_EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5

# ChromaDB
CHROMA_PERSIST_DIR=./chroma_db

# 数据源路径
PROMPTS_CSV_PATH=~/code-universe/prompts.chat/prompts.csv
AI_TOOLS_PATH=~/code-universe/system-prompts-and-models-of-ai-tools
```

**Step 3: 安装依赖**

Run: `uv sync`
Expected: 依赖安装成功，.venv 目录创建

**Step 4: 提交**

```bash
git add pyproject.toml .env.example
git commit -m "chore: init project with uv and dependencies"
```

---

## Task 2: 配置加载模块

**Files:**
- Create: `config.py`

**Step 1: 创建配置加载模块**

```python
"""配置加载模块"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """应用配置"""

    # SiliconFlow
    SILICONFLOW_BASE_URL: str = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    SILICONFLOW_API_KEY: str = os.getenv("SILICONFLOW_API_KEY", "")
    SILICONFLOW_MODEL: str = os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen2.5-72B-Instruct")
    SILICONFLOW_EMBEDDING_MODEL: str = os.getenv(
        "SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5"
    )

    # ChromaDB
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    # 数据源路径
    PROMPTS_CSV_PATH: str = os.path.expanduser(
        os.getenv("PROMPTS_CSV_PATH", "~/code-universe/prompts.chat/prompts.csv")
    )
    AI_TOOLS_PATH: str = os.path.expanduser(
        os.getenv("AI_TOOLS_PATH", "~/code-universe/system-prompts-and-models-of-ai-tools")
    )

    # RAG 参数
    TOP_K: int = 5

    @classmethod
    def validate(cls) -> None:
        """验证必要配置"""
        if not cls.SILICONFLOW_API_KEY:
            raise ValueError("SILICONFLOW_API_KEY is required in .env")


config = Config()
```

**Step 2: 验证配置加载**

Run: `uv run python -c "from config import config; print(config.SILICONFLOW_BASE_URL)"`
Expected: 输出 `https://api.siliconflow.cn/v1`

**Step 3: 提交**

```bash
git add config.py
git commit -m "feat: add config module with dotenv support"
```

---

## Task 3: Embedding 服务

**Files:**
- Create: `embedder.py`

**Step 1: 创建 Embedding 服务**

```python
"""Embedding 服务 - 使用 SiliconFlow API"""
from openai import OpenAI
from config import config


class Embedder:
    """文本向量化服务"""

    def __init__(self):
        self.client = OpenAI(
            api_key=config.SILICONFLOW_API_KEY,
            base_url=config.SILICONFLOW_BASE_URL,
        )
        self.model = config.SILICONFLOW_EMBEDDING_MODEL

    def embed(self, text: str) -> list[float]:
        """将文本转换为向量"""
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量向量化"""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in response.data]


# 单例
embedder = Embedder()
```

**Step 2: 测试 embedding**

Run: `uv run python -c "from embedder import embedder; print(len(embedder.embed('测试')));"`
Expected: 输出向量维度（如 `1024`）

**Step 3: 提交**

```bash
git add embedder.py
git commit -m "feat: add embedder service with SiliconFlow API"
```

---

## Task 4: 向量存储服务

**Files:**
- Create: `vector_store.py`

**Step 1: 创建向量存储服务**

```python
"""向量存储服务 - ChromaDB 封装"""
import chromadb
from chromadb.config import Settings
from config import config


class VectorStore:
    """向量数据库操作"""

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="prompts",
            metadata={"description": "Prompt collection for RAG"},
        )

    def add(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """添加文档到向量库"""
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict:
        """查询相似文档"""
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    def get(self, ids: list[str]) -> dict:
        """根据 ID 获取文档"""
        return self.collection.get(ids=ids, include=["documents", "metadatas"])

    def count(self) -> int:
        """返回文档数量"""
        return self.collection.count()

    def delete_all(self) -> None:
        """清空集合"""
        self.client.delete_collection("prompts")
        self.collection = self.client.get_or_create_collection(
            name="prompts",
            metadata={"description": "Prompt collection for RAG"},
        )


# 单例
vector_store = VectorStore()
```

**Step 2: 测试向量存储**

Run: `uv run python -c "from vector_store import vector_store; print(vector_store.count())"`
Expected: 输出 `0`（初始为空）

**Step 3: 提交**

```bash
git add vector_store.py
git commit -m "feat: add vector store service with ChromaDB"
```

---

## Task 5: 数据加载器 - CSV

**Files:**
- Create: `loaders/__init__.py`
- Create: `loaders/csv_loader.py`

**Step 1: 创建 loaders 包**

```python
# loaders/__init__.py
"""数据加载器模块"""
from .csv_loader import load_prompts_csv

__all__ = ["load_prompts_csv"]
```

**Step 2: 创建 CSV 加载器**

```python
"""CSV 数据加载器 - 加载 prompts.csv"""
import csv
from pathlib import Path
from config import config


def load_prompts_csv() -> list[dict]:
    """
    加载 prompts.csv 文件

    Returns:
        list of dict: 每条记录包含 id, document, metadata
    """
    csv_path = Path(config.PROMPTS_CSV_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(f"prompts.csv not found: {csv_path}")

    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            # 组合 act + prompt 作为完整文档
            document = f"【角色】{row.get('act', '')}\n\n{row.get('prompt', '')}"

            records.append({
                "id": f"csv_{idx:06d}",
                "document": document,
                "metadata": {
                    "source": "prompts_csv",
                    "name": row.get("act", ""),
                    "type": row.get("type", "unknown"),
                    "for_devs": row.get("for_devs", ""),
                    "contributor": row.get("contributor", ""),
                },
            })

    return records


if __name__ == "__main__":
    # 测试加载
    records = load_prompts_csv()
    print(f"Loaded {len(records)} records from prompts.csv")
    if records:
        print(f"First record: {records[0]['metadata']['name']}")
```

**Step 3: 测试 CSV 加载**

Run: `uv run python loaders/csv_loader.py`
Expected: 输出 `Loaded 74891 records from prompts.csv` 及第一条记录名称

**Step 4: 提交**

```bash
git add loaders/
git commit -m "feat: add CSV loader for prompts.csv"
```

---

## Task 6: 数据加载器 - AI工具提示词

**Files:**
- Create: `loaders/ai_tools_loader.py`

**Step 1: 创建 AI 工具加载器**

```python
"""AI工具提示词加载器 - Parent-Child Chunking"""
import re
from pathlib import Path
from config import config


def split_by_sections(text: str) -> list[dict]:
    """
    按 ## 标题分割文本为多个 chunk

    Returns:
        list of dict: 每个 chunk 包含 section_name, content
    """
    # 匹配 ## 或 <tag> 格式的标题
    pattern = r'^(##\s+.+|<[a-zA-Z_-]+>)$'
    lines = text.split('\n')

    chunks = []
    current_section = "header"
    current_content = []

    for line in lines:
        if re.match(pattern, line):
            # 保存上一个 section
            if current_content:
                chunks.append({
                    "section": current_section,
                    "content": '\n'.join(current_content).strip(),
                })
            current_section = line.strip('# <>').strip() or "unnamed"
            current_content = [line]
        else:
            current_content.append(line)

    # 保存最后一个 section
    if current_content:
        chunks.append({
            "section": current_section,
            "content": '\n'.join(current_content).strip(),
        })

    return chunks


def load_ai_tools() -> list[dict]:
    """
    加载 AI 工具提示词目录

    Returns:
        list of dict: 包含 parent 和 child chunks
    """
    ai_tools_path = Path(config.AI_TOOLS_PATH)
    if not ai_tools_path.exists():
        raise FileNotFoundError(f"AI tools directory not found: {ai_tools_path}")

    records = []
    supported_extensions = {".txt", ".md"}

    # 遍历子目录
    for tool_dir in ai_tools_path.iterdir():
        if not tool_dir.is_dir() or tool_dir.name.startswith('.'):
            continue

        tool_name = tool_dir.name

        # 遍历工具目录下的文件
        for file_path in tool_dir.iterdir():
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in supported_extensions:
                continue

            # 跳过非提示词文件
            if file_path.name.lower() in {"license.md", "readme.md"}:
                continue

            try:
                content = file_path.read_text(encoding="utf-8")
            except Exception:
                continue

            if not content.strip():
                continue

            file_stem = file_path.stem.replace(" ", "_").lower()
            parent_id = f"ai_{tool_name.replace(' ', '_')}_{file_stem}"

            # 添加 Parent 记录
            records.append({
                "id": parent_id,
                "document": content,
                "metadata": {
                    "source": "ai_tools",
                    "tool_name": tool_name,
                    "file_name": file_path.name,
                    "is_parent": True,
                },
            })

            # 如果文档较长，生成 Child chunks
            if len(content) > 2000:
                chunks = split_by_sections(content)
                for chunk_idx, chunk in enumerate(chunks):
                    if len(chunk["content"]) < 100:  # 跳过太短的 chunk
                        continue

                    records.append({
                        "id": f"{parent_id}_chunk_{chunk_idx:03d}",
                        "document": chunk["content"],
                        "metadata": {
                            "source": "ai_tools",
                            "tool_name": tool_name,
                            "file_name": file_path.name,
                            "parent_id": parent_id,
                            "section": chunk["section"],
                            "is_parent": False,
                        },
                    })

    return records


if __name__ == "__main__":
    # 测试加载
    records = load_ai_tools()
    print(f"Loaded {len(records)} records from AI tools")
    parents = [r for r in records if r["metadata"].get("is_parent")]
    children = [r for r in records if not r["metadata"].get("is_parent")]
    print(f"Parents: {len(parents)}, Children: {len(children)}")
```

**Step 2: 测试 AI 工具加载**

Run: `uv run python loaders/ai_tools_loader.py`
Expected: 输出加载的记录数和 parent/child 统计

**Step 3: 更新 loaders/__init__.py**

```python
"""数据加载器模块"""
from .csv_loader import load_prompts_csv
from .ai_tools_loader import load_ai_tools

__all__ = ["load_prompts_csv", "load_ai_tools"]
```

**Step 4: 提交**

```bash
git add loaders/
git commit -m "feat: add AI tools loader with parent-child chunking"
```

---

## Task 7: 数据导入脚本

**Files:**
- Create: `ingest.py`

**Step 1: 创建数据导入脚本**

```python
"""数据导入脚本 - 将提示词导入向量库"""
from embedder import embedder
from vector_store import vector_store
from loaders import load_prompts_csv, load_ai_tools


def ingest_batch(records: list[dict], batch_size: int = 100) -> None:
    """批量导入记录到向量库"""
    total = len(records)
    imported = 0

    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]

        # 生成 embeddings
        documents = [r["document"] for r in batch]
        embeddings = embedder.embed_batch(documents)

        # 添加到向量库
        vector_store.add(
            ids=[r["id"] for r in batch],
            documents=documents,
            metadatas=[r["metadata"] for r in batch],
            embeddings=embeddings,
        )

        imported += len(batch)
        print(f"Progress: {imported}/{total} ({imported * 100 // total}%)")


def main():
    print("=" * 50)
    print("VecPrompts - 数据导入")
    print("=" * 50)

    # 检查现有数据
    current_count = vector_store.count()
    if current_count > 0:
        confirm = input(f"向量库已有 {current_count} 条记录，是否清空并重新导入？(y/N): ")
        if confirm.lower() == "y":
            vector_store.delete_all()
            print("已清空向量库")
        else:
            print("取消导入")
            return

    # 导入 prompts.csv
    print("\n[1/2] 导入 prompts.csv...")
    csv_records = load_prompts_csv()
    print(f"加载 {len(csv_records)} 条记录")
    ingest_batch(csv_records)

    # 导入 AI 工具提示词
    print("\n[2/2] 导入 AI 工具提示词...")
    ai_records = load_ai_tools()
    print(f"加载 {len(ai_records)} 条记录（含 parent 和 child chunks）")
    ingest_batch(ai_records)

    # 完成
    final_count = vector_store.count()
    print("\n" + "=" * 50)
    print(f"导入完成！共 {final_count} 条记录")
    print("=" * 50)


if __name__ == "__main__":
    main()
```

**Step 2: 运行导入测试（小批量）**

Run: `uv run python ingest.py`
Expected: 导入进度显示，最终输出总记录数

**Step 3: 提交**

```bash
git add ingest.py
git commit -m "feat: add data ingestion script"
```

---

## Task 8: LLM 生成服务

**Files:**
- Create: `generator.py`

**Step 1: 创建 LLM 生成服务**

```python
"""LLM 生成服务 - 融合改写提示词"""
from openai import OpenAI
from config import config


SYSTEM_PROMPT = """你是一个提示词专家。你的任务是根据用户需求和参考提示词，融合改写出一个高质量的提示词。

你需要：
1. 理解用户的具体需求
2. 分析参考提示词的风格、结构和技巧
3. 融合多个参考的优点，创建符合用户需求的新提示词

输出要求：
- 直接输出改写后的提示词，无需任何解释
- 提示词应该完整、可用
- 借鉴参考提示词的优秀写法"""


def build_user_prompt(user_query: str, references: list[dict]) -> str:
    """构建用户 prompt，包含检索到的参考"""
    parts = [f"【用户需求】\n{user_query}\n"]

    parts.append("【参考提示词】")
    for idx, ref in enumerate(references, 1):
        source = ref.get("source", "unknown")
        name = ref.get("name", ref.get("tool_name", "unnamed"))
        document = ref.get("document", "")

        # 截断过长的文档
        if len(document) > 2000:
            document = document[:2000] + "...(已截断)"

        parts.append(f"\n--- 参考 {idx} ({source}: {name}) ---\n{document}")

    return "\n".join(parts)


class Generator:
    """提示词生成服务"""

    def __init__(self):
        self.client = OpenAI(
            api_key=config.SILICONFLOW_API_KEY,
            base_url=config.SILICONFLOW_BASE_URL,
        )
        self.model = config.SILICONFLOW_MODEL

    def generate(self, user_query: str, references: list[dict]) -> str:
        """
        根据用户需求和参考提示词生成新提示词

        Args:
            user_query: 用户需求描述
            references: 检索到的参考提示词列表

        Returns:
            生成的新提示词
        """
        user_prompt = build_user_prompt(user_query, references)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=2000,
        )

        return response.choices[0].message.content


# 单例
generator = Generator()
```

**Step 2: 提交**

```bash
git add generator.py
git commit -m "feat: add LLM generator service for prompt synthesis"
```

---

## Task 9: RAG 检索服务

**Files:**
- Create: `rag.py`

**Step 1: 创建 RAG 检索服务**

```python
"""RAG 检索服务 - 整合 embedding, 向量检索和 parent 解析"""
from embedder import embedder
from vector_store import vector_store
from config import config


def retrieve(user_query: str, top_k: int | None = None) -> list[dict]:
    """
    检索相关提示词

    Args:
        user_query: 用户需求
        top_k: 返回数量，默认使用配置值

    Returns:
        list of dict: 检索结果，包含 document 和 metadata
    """
    if top_k is None:
        top_k = config.TOP_K

    # 1. 生成查询向量
    query_embedding = embedder.embed(user_query)

    # 2. 向量检索
    results = vector_store.query(
        query_embedding=query_embedding,
        n_results=top_k,
    )

    # 3. 处理结果 - 如果是 child，获取 parent
    final_results = []
    parent_ids_fetched = set()

    for idx, (doc, meta, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ):
        # 如果是 child chunk，获取完整的 parent 文档
        if not meta.get("is_parent", True) and "parent_id" in meta:
            parent_id = meta["parent_id"]

            # 避免重复获取同一个 parent
            if parent_id in parent_ids_fetched:
                continue

            parent_ids_fetched.add(parent_id)

            # 获取 parent 文档
            parent_result = vector_store.get([parent_id])
            if parent_result["documents"]:
                final_results.append({
                    "document": parent_result["documents"][0],
                    "source": meta.get("source"),
                    "name": meta.get("tool_name"),
                    "distance": distance,
                })
        else:
            final_results.append({
                "document": doc,
                "source": meta.get("source"),
                "name": meta.get("name", meta.get("tool_name")),
                "distance": distance,
            })

    return final_results
```

**Step 2: 提交**

```bash
git add rag.py
git commit -m "feat: add RAG retrieval service with parent resolution"
```

---

## Task 10: 交互式 CLI

**Files:**
- Create: `prompt_rag.py`

**Step 1: 创建交互式 CLI**

```python
#!/usr/bin/env python3
"""VecPrompts - 提示词 RAG 交互式 CLI"""
from prompt_toolkit import prompt
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from config import config
from rag import retrieve
from generator import generator


def print_header():
    """打印欢迎信息"""
    print("\n" + "━" * 50)
    print("🔮 VecPrompts - 提示词 RAG 助手")
    print("━" * 50)
    print("输入您的需求，我将帮您生成提示词")
    print("输入 :q 退出，:h 查看帮助")
    print("━" * 50 + "\n")


def print_help():
    """打印帮助信息"""
    print("\n【帮助】")
    print("  直接输入需求描述，我会检索相关提示词并生成新的")
    print("  :q  - 退出程序")
    print("  :h  - 显示帮助")
    print("  :k N - 设置返回结果数量（默认 5）")
    print()


def process_query(user_input: str, top_k: int) -> None:
    """处理用户查询"""
    # 1. 检索
    print("\n🔍 正在检索相关提示词...")
    results = retrieve(user_input, top_k=top_k)
    print(f"   找到 {len(results)} 条相关参考")

    # 显示检索来源
    for idx, r in enumerate(results, 1):
        print(f"   [{idx}] {r['source']}: {r['name'][:30]}... (距离: {r['distance']:.4f})")

    # 2. 生成
    print("\n✨ 正在生成提示词...")
    generated = generator.generate(user_input, results)

    # 3. 输出结果
    print("\n" + "━" * 50)
    print("【生成的提示词】")
    print("━" * 50)
    print(generated)
    print("━" * 50 + "\n")


def main():
    """主循环"""
    config.validate()
    print_header()

    top_k = config.TOP_K
    history = FileHistory(".prompt_history")

    while True:
        try:
            user_input = prompt(
                "请输入需求> ",
                history=history,
                auto_suggest=AutoSuggestFromHistory(),
                multiline=False,
            ).strip()

            if not user_input:
                continue

            # 命令处理
            if user_input == ":q":
                print("再见！\n")
                break
            elif user_input == ":h":
                print_help()
            elif user_input.startswith(":k "):
                try:
                    top_k = int(user_input[3:])
                    print(f"已设置返回数量: {top_k}\n")
                except ValueError:
                    print("无效数字\n")
            else:
                process_query(user_input, top_k)

        except KeyboardInterrupt:
            print("\n\n再见！\n")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}\n")


if __name__ == "__main__":
    main()
```

**Step 2: 测试 CLI**

Run: `uv run python prompt_rag.py`
Expected: 显示欢迎信息，可以输入需求进行测试

**Step 3: 提交**

```bash
git add prompt_rag.py
git commit -m "feat: add interactive CLI with prompt-toolkit"
```

---

## Task 11: 最终集成测试与文档

**Files:**
- Create: `README.md`
- Update: `.gitignore`

**Step 1: 创建 .gitignore**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
.venv/

# 环境配置
.env

# ChromaDB
chroma_db/

# 历史记录
.prompt_history

# IDE
.idea/
.vscode/
*.swp
```

**Step 2: 创建 README.md**

```markdown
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
```

**Step 3: 最终提交**

```bash
git add .gitignore README.md
git commit -m "docs: add README and gitignore"
```

---

## 完成检查清单

- [ ] `uv sync` 成功安装所有依赖
- [ ] `.env` 配置正确
- [ ] `uv run python ingest.py` 成功导入数据
- [ ] `uv run python prompt_rag.py` CLI 正常运行
- [ ] 输入中文需求能正确处理
- [ ] 生成的提示词符合预期
