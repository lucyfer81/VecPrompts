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

            # 使用完整路径作为 doc_group_id (避免重名文件冲突)
            doc_group_id = f"{tool_name}/{file_path.name}"
            file_stem = file_path.stem.replace(" ", "_").lower()
            parent_id = f"ai_{tool_name.replace(' ', '_')}_{file_stem}"

            # 添加 Parent 记录
            records.append(PromptRecord(
                id=parent_id,
                content=content,
                title=f"{tool_name}/{file_path.name}",
                source_type="ai_tools",
                source_file=doc_group_id,  # 完整路径
                doc_group_id=doc_group_id,
                is_fragment=False,
                extra={"tool_name": tool_name},
            ))

            # 如果文档较长，生成 Child chunks（带语义增强）
            if len(content) > 2000:
                chunks = split_by_sections(content)
                for chunk_idx, chunk in enumerate(chunks):
                    if len(chunk["content"]) < 100:  # 跳过太短的 chunk
                        continue

                    # 原始 chunk 文本 (用于锚点定位)
                    original_content = chunk['content']

                    # 语义增强：注入 Parent 背景信息 (用于检索)
                    enhanced_content = (
                        f"[来源: {tool_name}] [文件: {file_path.name}]\n"
                        f"{original_content}"
                    )

                    records.append(PromptRecord(
                        id=f"{parent_id}_chunk_{chunk_idx:03d}",
                        content=enhanced_content,       # 检索用 (增强后)
                        anchor_text=original_content,   # 锚点定位用 (原始)
                        title=f"{tool_name}/{file_path.name}#{chunk['section']}",
                        source_type="ai_tools",
                        source_file=doc_group_id,       # 完整路径
                        doc_group_id=doc_group_id,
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
    if records:
        print(f"First record: {records[0].title}")
        print(f"First record doc_group_id: {records[0].doc_group_id}")
