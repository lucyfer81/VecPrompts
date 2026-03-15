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

    def embed_batch(self, texts: list[str], batch_size: int = 20) -> list[list[float]]:
        """批量向量化，分小批次处理避免 API 限制"""
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # 过滤空文本
            batch = [t if t and t.strip() else " " for t in batch]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])

        return all_embeddings


# 单例
embedder = Embedder()
