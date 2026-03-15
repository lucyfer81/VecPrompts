# RAG Enhancement Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 修复 5 个 RAG 核心问题：Top-K 消耗陷阱、精准度与完整性脱节、分片语义孤岛、相似度权重未利用、元数据字段不统一。

**Architecture:** 先统一 PromptRecord 数据模型，再基于新模型重构 loaders、vector_store、rag、generator。

**Tech Stack:** Python 3.13, dataclasses, ChromaDB, OpenAI API

---

## Task 1: 创建 PromptRecord 数据模型

**Files:**
- Create: `models.py`

**Step 1: 创建 models.py**

```python
"""统一数据模型"""
from dataclasses import dataclass, field


@dataclass
class PromptRecord:
    """统一的提示词记录结构"""
    id: str
    content: str                    # 核心文本内容
    title: str                      # 提示词名称/角色
    source_type: str                # 来源类型: "csv" | "ai_tools"
    source_file: str                # 源文件名
    is_fragment: bool = False       # 是否为片段
    parent_id: str | None = None    # 如果是片段，指向父记录
    section: str | None = None      # 片段所属章节
    extra: dict = field(default_factory=dict)  # 额外元数据

    def to_chroma_metadata(self) -> dict:
        """转换为 ChromaDB metadata 格式"""
        meta = {
            "title": self.title,
            "source_type": self.source_type,
            "source_file": self.source_file,
            "is_parent": not self.is_fragment,
        }
        if self.parent_id:
            meta["parent_id"] = self.parent_id
        if self.section:
            meta["section"] = self.section
        meta.update(self.extra)
        return meta
```

**Step 2: 验证语法正确**

Run: `python -c "from models import PromptRecord; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add models.py
git commit -m "feat: add PromptRecord data model"
```

---

## Task 2: 修改 csv_loader.py

**Files:**
- Modify: `loaders/csv_loader.py`

**Step 1: 修改 csv_loader.py 输出 PromptRecord**

```python
"""CSV 数据加载器 - 加载 prompts.csv"""
import csv
import sys
from pathlib import Path
from models import PromptRecord
from config import config

# 增大 CSV 字段大小限制
csv.field_size_limit(sys.maxsize)


def load_prompts_csv() -> list[PromptRecord]:
    """
    加载 prompts.csv 文件

    Returns:
        list of PromptRecord: 统一格式的记录列表
    """
    csv_path = Path(config.PROMPTS_CSV_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(f"prompts.csv not found: {csv_path}")

    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            # 组合 act + prompt 作为完整文档
            content = f"【角色】{row.get('act', '')}\n\n{row.get('prompt', '')}"

            record = PromptRecord(
                id=f"csv_{idx:06d}",
                content=content,
                title=row.get("act", "unnamed"),
                source_type="csv",
                source_file="prompts.csv",
                is_fragment=False,
                extra={
                    "type": row.get("type", "unknown"),
                    "for_devs": row.get("for_devs", ""),
                    "contributor": row.get("contributor", ""),
                },
            )
            records.append(record)

    return records


if __name__ == "__main__":
    # 测试加载
    records = load_prompts_csv()
    print(f"Loaded {len(records)} records from prompts.csv")
    if records:
        print(f"First record: {records[0].title}")
```

**Step 2: 验证语法正确**

Run: `python -c "from loaders.csv_loader import load_prompts_csv; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add loaders/csv_loader.py
git commit -m "refactor: csv_loader outputs PromptRecord"
```

---

## Task 3: 修改 ai_tools_loader.py

**Files:**
- Modify: `loaders/ai_tools_loader.py`

**Step 1: 修改 ai_tools_loader.py 输出 PromptRecord + 语义增强**

```python
"""AI工具提示词加载器 - Parent-Child Chunking with Context Enhancement"""
import re
from pathlib import Path
from models import PromptRecord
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


def load_ai_tools() -> list[PromptRecord]:
    """
    加载 AI 工具提示词目录

    Returns:
        list of PromptRecord: 包含 parent 和 child chunks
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
            records.append(PromptRecord(
                id=parent_id,
                content=content,
                title=f"{tool_name}/{file_path.name}",
                source_type="ai_tools",
                source_file=file_path.name,
                is_fragment=False,
                extra={"tool_name": tool_name},
            ))

            # 如果文档较长，生成 Child chunks（带语义增强）
            if len(content) > 2000:
                chunks = split_by_sections(content)
                for chunk_idx, chunk in enumerate(chunks):
                    if len(chunk["content"]) < 100:  # 跳过太短的 chunk
                        continue

                    # 语义增强：注入 Parent 背景信息
                    enhanced_content = (
                        f"[来源: {tool_name}] [文件: {file_path.name}]\n"
                        f"{chunk['content']}"
                    )

                    records.append(PromptRecord(
                        id=f"{parent_id}_chunk_{chunk_idx:03d}",
                        content=enhanced_content,
                        title=f"{tool_name}/{file_path.name}#{chunk['section']}",
                        source_type="ai_tools",
                        source_file=file_path.name,
                        is_fragment=True,
                        parent_id=parent_id,
                        section=chunk["section"],
                        extra={"tool_name": tool_name},
                    ))

    return records


if __name__ == "__main__":
    # 测试加载
    records = load_ai_tools()
    print(f"Loaded {len(records)} records from AI tools")
    parents = [r for r in records if not r.is_fragment]
    children = [r for r in records if r.is_fragment]
    print(f"Parents: {len(parents)}, Children: {len(children)}")
```

**Step 2: 验证语法正确**

Run: `python -c "from loaders.ai_tools_loader import load_ai_tools; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add loaders/ai_tools_loader.py
git commit -m "refactor: ai_tools_loader outputs PromptRecord with context enhancement"
```

---

## Task 4: 更新 loaders/__init__.py

**Files:**
- Modify: `loaders/__init__.py`

**Step 1: 查看当前内容**

Run: `cat loaders/__init__.py`

**Step 2: 更新导出**

```python
"""数据加载器"""
from loaders.csv_loader import load_prompts_csv
from loaders.ai_tools_loader import load_ai_tools

__all__ = ["load_prompts_csv", "load_ai_tools"]
```

**Step 3: Commit**

```bash
git add loaders/__init__.py
git commit -m "refactor: update loaders __init__"
```

---

## Task 5: 修改 ingest.py

**Files:**
- Modify: `ingest.py`

**Step 1: 修改 ingest.py 使用 PromptRecord**

```python
"""数据导入脚本 - 将提示词导入向量库"""
import time
from embedder import embedder
from vector_store import vector_store
from loaders import load_prompts_csv, load_ai_tools


def ingest_batch(records: list, batch_size: int = 20) -> None:
    """批量导入 PromptRecord 到向量库"""
    total = len(records)
    imported = 0

    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]

        # 重试机制
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # 生成 embeddings
                documents = [r.content for r in batch]
                embeddings = embedder.embed_batch(documents)

                # 添加到向量库
                vector_store.add(
                    ids=[r.id for r in batch],
                    documents=documents,
                    metadatas=[r.to_chroma_metadata() for r in batch],
                    embeddings=embeddings,
                )
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"\n批次 {i//batch_size + 1} 失败，重试 {attempt + 2}/{max_retries}...")
                    time.sleep(2)
                else:
                    print(f"\n跳过批次 {i//batch_size + 1}: {e}")
                    # 逐条处理失败的批次
                    for record in batch:
                        try:
                            emb = embedder.embed(record.content)
                            vector_store.add(
                                ids=[record.id],
                                documents=[record.content],
                                metadatas=[record.to_chroma_metadata()],
                                embeddings=[emb],
                            )
                        except Exception as e2:
                            print(f"  跳过记录 {record.id}: {str(e2)[:50]}")
                    break

        imported += len(batch)
        print(f"\rProgress: {imported}/{total} ({imported * 100 // total}%)", end="", flush=True)

    print()  # 换行


def main():
    print("=" * 50)
    print("VecPrompts - 数据导入")
    print("=" * 50)

    # 检查现有数据
    current_count = vector_store.count()
    if current_count > 0:
        print(f"向量库已有 {current_count} 条记录")
        confirm = input("是否清空并重新导入？(y/N): ")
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
    parents = [r for r in ai_records if not r.is_fragment]
    children = [r for r in ai_records if r.is_fragment]
    print(f"加载 {len(ai_records)} 条记录（Parents: {len(parents)}, Children: {len(children)}）")
    ingest_batch(ai_records)

    # 完成
    final_count = vector_store.count()
    print("\n" + "=" * 50)
    print(f"导入完成！共 {final_count} 条记录")
    print("=" * 50)


if __name__ == "__main__":
    main()
```

**Step 2: 验证语法正确**

Run: `python -c "from ingest import ingest_batch; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add ingest.py
git commit -m "refactor: ingest uses PromptRecord"
```

---

## Task 6: 修改 rag.py - 循环补偿检索

**Files:**
- Modify: `rag.py`

**Step 1: 重写 rag.py**

```python
"""RAG 检索服务 - 整合 embedding, 向量检索和 parent 解析"""
from embedder import embedder
from vector_store import vector_store
from config import config


def retrieve(user_query: str, top_k: int | None = None) -> list[dict]:
    """
    检索相关提示词（带循环补偿）

    Args:
        user_query: 用户需求
        top_k: 返回数量，默认使用配置值

    Returns:
        list of dict: 检索结果，包含 document, title, source, distance, matched_chunk
    """
    if top_k is None:
        top_k = config.TOP_K

    # 1. 生成查询向量
    query_embedding = embedder.embed(user_query)

    # 2. 循环补偿检索
    final_results = []
    parent_ids_fetched = set()
    multiplier = 1
    max_attempts = 3

    while len(final_results) < top_k and multiplier <= max_attempts:
        n_results = top_k * multiplier
        results = vector_store.query(
            query_embedding=query_embedding,
            n_results=n_results,
        )

        # 处理本轮结果
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # 如果是 child chunk，获取 parent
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
                        "title": meta.get("title", "unnamed"),
                        "source": meta.get("source_type"),
                        "distance": distance,
                        "matched_chunk": doc,  # 保存触发检索的 child
                    })
            else:
                # 直接添加 parent 记录
                final_results.append({
                    "document": doc,
                    "title": meta.get("title", "unnamed"),
                    "source": meta.get("source_type"),
                    "distance": distance,
                    "matched_chunk": None,
                })

            if len(final_results) >= top_k:
                break

        multiplier += 1

    return final_results[:top_k]
```

**Step 2: 验证语法正确**

Run: `python -c "from rag import retrieve; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add rag.py
git commit -m "feat: add loop compensation retrieval and matched_chunk"
```

---

## Task 7: 修改 generator.py - 锚点截断 + 权重感知

**Files:**
- Modify: `generator.py`

**Step 1: 重写 generator.py**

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
- 优先模仿 [⭐ 核心参考] 的结构和风格
- [✓ 辅助参考] 可借鉴部分技巧
- [○ 弱相关灵感] 仅作发散思路参考"""


def get_relevance_label(distance: float) -> str:
    """根据向量距离判断相关度"""
    if distance < 0.3:
        return "⭐ 核心参考"
    elif distance < 0.5:
        return "✓ 辅助参考"
    else:
        return "○ 弱相关灵感"


def anchor_truncate(full_doc: str, chunk: str, max_len: int) -> str:
    """以匹配的 chunk 为中心截断"""
    chunk_start = full_doc.find(chunk)
    if chunk_start == -1:
        return full_doc[:max_len] + "...(已截断)"

    # 计算 chunk 中心位置
    center = chunk_start + len(chunk) // 2
    half_len = max_len // 2

    start = max(0, center - half_len)
    end = min(len(full_doc), start + max_len)

    # 调整 start 以避免截断后超出范围
    if end - start < max_len:
        start = max(0, end - max_len)

    result = full_doc[start:end]
    if start > 0:
        result = "..." + result
    if end < len(full_doc):
        result = result + "...(已截断)"

    return result


def build_user_prompt(user_query: str, references: list[dict]) -> str:
    """构建用户 prompt，包含检索到的参考"""
    parts = [f"【用户需求】\n{user_query}\n"]

    parts.append("【参考提示词】")
    for idx, ref in enumerate(references, 1):
        title = ref.get("title", "unnamed")
        document = ref.get("document", "")
        distance = ref.get("distance", 0)
        matched_chunk = ref.get("matched_chunk")

        # 根据距离计算相关度等级
        relevance = get_relevance_label(distance)

        # 截断过长的文档
        max_len = 2000
        if len(document) > max_len:
            if matched_chunk:
                # 锚点截断：以匹配点为中心
                document = anchor_truncate(document, matched_chunk, max_len)
            else:
                # 兜底：头部截断
                document = document[:max_len] + "...(已截断)"

        parts.append(f"\n--- 参考 {idx} [{relevance}] ({title}) ---\n{document}")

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

**Step 2: 验证语法正确**

Run: `python -c "from generator import generator, anchor_truncate, get_relevance_label; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add generator.py
git commit -m "feat: add anchor truncation and relevance-weighted prompt"
```

---

## Task 8: 集成测试 - 重新 ingest 并验证

**Step 1: 清空旧数据并重新导入**

Run: `rm -rf chroma_db`
Expected: 目录删除成功

**Step 2: 运行 ingest**

Run: `echo "y" | python ingest.py`
Expected: 导入成功，显示记录数量

**Step 3: 测试检索**

Run: `python -c "
from rag import retrieve
results = retrieve('翻译英文', top_k=3)
for r in results:
    print(f'{r[\"title\"]} (distance: {r[\"distance\"]:.3f})')
"`
Expected: 返回 3 条结果，来自不同 parent

**Step 4: 最终 commit**

```bash
git add -A
git commit -m "feat: complete RAG enhancement - issues 1-5 fixed"
```

---

## 文件改动清单

| 文件 | 改动类型 | 说明 |
|------|----------|------|
| `models.py` | 新增 | PromptRecord 数据模型 |
| `loaders/csv_loader.py` | 修改 | 输出 PromptRecord |
| `loaders/ai_tools_loader.py` | 修改 | 输出 PromptRecord + 语义增强 |
| `loaders/__init__.py` | 修改 | 更新导出 |
| `ingest.py` | 修改 | 使用 PromptRecord |
| `rag.py` | 修改 | 循环补偿检索 + matched_chunk |
| `generator.py` | 修改 | 锚点截断 + 权重感知 |
