# VecPrompts RAG 增强设计

## 概述

解决 5 个核心问题，提升检索精度、上下文完整性和生成质量。

## 实现顺序

5 → 3 → 1 → 2 → 4（基础优先）

---

## Part 1：统一元数据模型（问题 5）

### 新增文件：`models.py`

```python
from dataclasses import dataclass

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
```

### 改动点

- `csv_loader.py` 和 `ai_tools_loader.py` 输出 `PromptRecord` 列表
- `vector_store.py` 存储/读取时统一使用 `PromptRecord` 字段映射
- `rag.py` 和 `generator.py` 直接访问 `record.title`

---

## Part 2：语义增强 — 上下文注入（问题 3）

### 修改 `ai_tools_loader.py`

生成 Child chunk 时注入 Parent 背景：

```python
enhanced_content = f"[来源: {tool_name}] [文件: {file_name}]\n{chunk['content']}"
```

### 示例效果

```
[来源: translation-tool] [文件: prompt.md]
## 变量
{{text}}: 待处理文本
```

- 仅影响 Child chunk
- Parent 记录保持原样

---

## Part 3：循环补偿检索（问题 1）

### 修改 `rag.py`

当去重后结果不足时自动追加检索：

```python
def retrieve(user_query: str, top_k: int | None = None) -> list[dict]:
    if top_k is None:
        top_k = config.TOP_K

    query_embedding = embedder.embed(user_query)

    final_results = []
    parent_ids_fetched = set()
    multiplier = 1
    max_attempts = 3

    while len(final_results) < top_k and multiplier <= max_attempts:
        n_results = top_k * multiplier
        results = vector_store.query(query_embedding, n_results=n_results)

        for doc, meta, distance in zip(...):
            # 去重逻辑 ...

        multiplier += 1

    return final_results[:top_k]
```

### 逻辑

- 第一轮请求 `top_k` 个结果
- 如果去重后不足，第二轮请求 `top_k * 2`
- 最多尝试 3 轮
- 保证每条结果来自不同的 Parent

---

## Part 4：锚点上下文（问题 2）

### 修改 `generator.py`

根据 Child 在 Parent 中的位置动态截断：

```python
def anchor_truncate(full_doc: str, chunk: str, max_len: int) -> str:
    """以匹配的 chunk 为中心截断"""
    chunk_start = full_doc.find(chunk)
    if chunk_start == -1:
        return full_doc[:max_len] + "...(已截断)"

    center = chunk_start + len(chunk) // 2
    half_len = max_len // 2

    start = max(0, center - half_len)
    end = min(len(full_doc), start + max_len)

    result = full_doc[start:end]
    if start > 0:
        result = "..." + result
    if end < len(full_doc):
        result = result + "...(已截断)"

    return result
```

### 配合修改 `rag.py`

返回 Parent 时，同时传递 `matched_chunk` 字段。

---

## Part 5：权重感知 Prompt（问题 4）

### 修改 `generator.py`

利用 `distance` 标注相关度等级：

```python
def get_relevance_label(distance: float) -> str:
    """根据向量距离判断相关度"""
    if distance < 0.3:
        return "⭐ 核心参考"
    elif distance < 0.5:
        return "✓ 辅助参考"
    else:
        return "○ 弱相关灵感"
```

### 更新 SYSTEM_PROMPT

```python
SYSTEM_PROMPT = """...
- 优先模仿 [⭐ 核心参考] 的结构和风格
- [✓ 辅助参考] 可借鉴部分技巧
- [○ 弱相关灵感] 仅作发散思路参考
"""
```

---

## 文件改动清单

| 文件 | 改动类型 |
|------|----------|
| `models.py` | 新增 |
| `loaders/csv_loader.py` | 修改 |
| `loaders/ai_tools_loader.py` | 修改 |
| `vector_store.py` | 修改 |
| `rag.py` | 修改 |
| `generator.py` | 修改 |
| `ingest.py` | 修改 |

---

## 部署步骤

1. 实现代码改动
2. 删除旧的 ChromaDB 数据
3. 重新运行 `ingest.py`
4. 测试检索和生成流程
