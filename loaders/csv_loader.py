"""CSV 数据加载器 - 加载 prompts.csv，支持长记录分块"""
import csv
import sys
from pathlib import Path
from models import PromptRecord
from config import config

# 增大 CSV 字段大小限制
csv.field_size_limit(sys.maxsize)

# 分块参数
CHUNK_THRESHOLD = 2000  # 超过此长度开始分块
CHUNK_SIZE = 1500       # 每个 chunk 的目标长度
CHUNK_OVERLAP = 200     # chunk 之间的重叠长度


def chunk_text(text: str, max_len: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    滑动窗口分块

    Args:
        text: 待分块文本
        max_len: 每个 chunk 的最大长度
        overlap: chunk 之间的重叠长度

    Returns:
        分块后的文本列表
    """
    if len(text) <= max_len:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + max_len

        # 尝试在句子边界处分割
        if end < len(text):
            # 向后查找句子边界 (最多 100 字符)
            boundary = text.rfind('\n', start, end + 100)
            if boundary > start + max_len // 2:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # 移动到下一个位置 (考虑重叠)
        start = end - overlap if end < len(text) else end

    return chunks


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
            act = row.get('act', '')
            prompt_text = row.get('prompt', '')
            content = f"【角色】{act}\n\n{prompt_text}"

            doc_group_id = f"csv_{idx}"
            title = act or "unnamed"
            extra = {
                "type": row.get("type", "unknown"),
                "for_devs": row.get("for_devs", ""),
                "contributor": row.get("contributor", ""),
            }

            # 长记录做分块处理
            if len(content) > CHUNK_THRESHOLD:
                chunks = chunk_text(content)

                # Parent 记录 (完整文档)
                records.append(PromptRecord(
                    id=doc_group_id,
                    content=content,
                    title=title,
                    source_type="csv",
                    source_file="prompts.csv",
                    doc_group_id=doc_group_id,
                    is_fragment=False,
                    extra=extra,
                ))

                # Child chunks
                for chunk_idx, chunk in enumerate(chunks):
                    records.append(PromptRecord(
                        id=f"{doc_group_id}_chunk_{chunk_idx:03d}",
                        content=chunk,              # 检索用
                        anchor_text=chunk,          # 锚点定位用 (CSV 无增强，两者相同)
                        title=title,
                        source_type="csv",
                        source_file="prompts.csv",
                        doc_group_id=doc_group_id,
                        is_fragment=True,
                        parent_id=doc_group_id,
                        extra=extra,
                    ))
            else:
                # 短记录直接存储
                records.append(PromptRecord(
                    id=doc_group_id,
                    content=content,
                    title=title,
                    source_type="csv",
                    source_file="prompts.csv",
                    doc_group_id=doc_group_id,
                    is_fragment=False,
                    extra=extra,
                ))

    return records


if __name__ == "__main__":
    # 测试加载
    records = load_prompts_csv()
    print(f"Loaded {len(records)} records from prompts.csv")
    parents = [r for r in records if not r.is_fragment]
    children = [r for r in records if r.is_fragment]
    print(f"Parents: {len(parents)}, Children: {len(children)}")
    if records:
        print(f"First record: {records[0].title}")
        print(f"First record doc_group_id: {records[0].doc_group_id}")
