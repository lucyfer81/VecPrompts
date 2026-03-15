"""向量存储服务 - ChromaDB 封装"""
import chromadb
from chromadb.config import Settings
from config import config


class VectorStore:
    """向量数据库操作"""

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="prompts",
            metadata={"description": "Prompt collection for RAG"},
        )

    def add(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """添加文档到向量库"""
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict:
        """查询相似文档"""
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    def get(self, ids: list[str]) -> dict:
        """根据 ID 获取文档"""
        return self.collection.get(ids=ids, include=["documents", "metadatas"])

    def count(self) -> int:
        """返回文档数量"""
        return self.collection.count()

    def delete_all(self) -> None:
        """清空集合"""
        self.client.delete_collection("prompts")
        self.collection = self.client.get_or_create_collection(
            name="prompts",
            metadata={"description": "Prompt collection for RAG"},
        )


# 单例
vector_store = VectorStore()
