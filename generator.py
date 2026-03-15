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
