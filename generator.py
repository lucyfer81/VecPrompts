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
