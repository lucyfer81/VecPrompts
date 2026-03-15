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
