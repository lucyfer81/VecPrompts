"""Embedding 服务 - 使用 SiliconFlow API"""
from openai import OpenAI
from config import config


class Embedder:
    """文本向量化服务"""

    def __init__(self):
        self.client = OpenAI(
            api_key=config.SILICONFLOW_API_KEY,
            base_url=config.SILICONFLOW_BASE_URL,
        )
        self.model = config.SILICONFLOW_EMBEDDING_MODEL

    def embed(self, text: str) -> list[float]:
        """将文本转换为向量"""
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量向量化"""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in response.data]


# 单例
embedder = Embedder()
