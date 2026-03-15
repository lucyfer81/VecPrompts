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
    """
    锚点上下文截断：Parent 头部信息 + ... + 命中的 Child 及其邻近内容

    策略：
    - 头部保留区：文档前 20%（让 LLM 理解整体背景）
    - 锚点保留区：匹配点及其前后上下文（核心参考）
    """
    chunk_start = full_doc.find(chunk)
    if chunk_start == -1:
        # 未找到 chunk，回退到头部截断
        return full_doc[:max_len] + "...(已截断)"

    # 计算头部保留长度（约 20%）
    header_len = min(max_len // 5, 400)  # 最多 400 字符
    header = full_doc[:header_len]

    # 计算锚点区域长度
    anchor_budget = max_len - len(header) - 20  # 预留省略号空间

    # 以 chunk 为中心，向前后扩展
    chunk_center = chunk_start + len(chunk) // 2
    half_anchor = anchor_budget // 2

    anchor_start = max(header_len, chunk_center - half_anchor)
    anchor_end = min(len(full_doc), anchor_start + anchor_budget)

    # 调整起点以确保不超出预算
    if anchor_end - anchor_start < anchor_budget:
        anchor_start = max(header_len, anchor_end - anchor_budget)

    anchor_section = full_doc[anchor_start:anchor_end]

    # 组装结果：头部 + ... + 锚点区域
    result = header
    if anchor_start > header_len:
        result += "\n...\n"
    result += anchor_section

    if anchor_end < len(full_doc):
        result += "...(已截断)"

    return result


def build_user_prompt(user_query: str, references: list[dict]) -> str:
    """构建用户 prompt，包含检索到的参考"""
    parts = [f"【用户需求】\n{user_query}\n"]

    parts.append("【参考提示词】")
    for idx, ref in enumerate(references, 1):
        title = ref.get("title", "unnamed")
        document = ref.get("document", "")
        distance = ref.get("distance", 0)
        anchor_text = ref.get("anchor_text")  # 原始 chunk 文本

        # 根据距离计算相关度等级
        relevance = get_relevance_label(distance)

        # 截断过长的文档
        max_len = 2000
        if len(document) > max_len:
            if anchor_text:
                # 锚点截断：以原始匹配点为中心
                document = anchor_truncate(document, anchor_text, max_len)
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
