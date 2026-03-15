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
