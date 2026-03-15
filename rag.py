"""RAG 检索服务 - 整合 embedding, 向量检索和 parent 解析"""
from embedder import embedder
from vector_store import vector_store
from config import config


def retrieve(user_query: str, top_k: int | None = None) -> list[dict]:
    """
    检索相关提示词

    Args:
        user_query: 用户需求
        top_k: 返回数量，默认使用配置值

    Returns:
        list of dict: 检索结果，包含 document 和 metadata
    """
    if top_k is None:
        top_k = config.TOP_K

    # 1. 生成查询向量
    query_embedding = embedder.embed(user_query)

    # 2. 向量检索
    results = vector_store.query(
        query_embedding=query_embedding,
        n_results=top_k,
    )

    # 3. 处理结果 - 如果是 child，获取 parent
    final_results = []
    parent_ids_fetched = set()

    for idx, (doc, meta, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ):
        # 如果是 child chunk，获取完整的 parent 文档
        if not meta.get("is_parent", True) and "parent_id" in meta:
            parent_id = meta["parent_id"]

            # 避免重复获取同一个 parent
            if parent_id in parent_ids_fetched:
                continue

            parent_ids_fetched.add(parent_id)

            # 获取 parent 文档
            parent_result = vector_store.get([parent_id])
            if parent_result["documents"]:
                final_results.append({
                    "document": parent_result["documents"][0],
                    "source": meta.get("source"),
                    "name": meta.get("tool_name"),
                    "distance": distance,
                })
        else:
            final_results.append({
                "document": doc,
                "source": meta.get("source"),
                "name": meta.get("name", meta.get("tool_name")),
                "distance": distance,
            })

    return final_results
