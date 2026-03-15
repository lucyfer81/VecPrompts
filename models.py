"""统一数据模型"""
from dataclasses import dataclass, field


@dataclass
class PromptRecord:
    """统一的提示词记录结构"""
    id: str
    content: str                    # 核心文本内容 (用于 embedding)
    title: str                      # 提示词名称/角色
    source_type: str                # 来源类型: "csv" | "ai_tools"
    source_file: str                # 源文件路径 (用于追溯)
    doc_group_id: str               # 逻辑文档唯一标识 (用于去重)
    is_fragment: bool = False       # 是否为片段
    parent_id: str | None = None    # 如果是片段，指向父记录
    anchor_text: str | None = None  # 原始 chunk 文本 (用于锚点定位)
    section: str | None = None      # 片段所属章节
    extra: dict = field(default_factory=dict)  # 额外元数据

    def to_chroma_metadata(self) -> dict:
        """转换为 ChromaDB metadata 格式"""
        meta = {
            "title": self.title,
            "source_type": self.source_type,
            "source_file": self.source_file,
            "doc_group_id": self.doc_group_id,
            "is_parent": not self.is_fragment,
            "id": self.id,  # 添加 id 用于去重
        }
        if self.parent_id:
            meta["parent_id"] = self.parent_id
        if self.section:
            meta["section"] = self.section
        if self.anchor_text:
            meta["anchor_text"] = self.anchor_text
        meta.update(self.extra)
        return meta
