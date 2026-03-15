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
        list of dict: 检索结果，包含 document, title, source, distance, matched_chunk
    """
    if top_k is None:
        top_k = config.TOP_K

    query_embedding = embedder.embed(user_query)

    final_results = []
    parent_ids_fetched = set()
    max_attempts = 3

    # 一次性查询足够多的结果
    n_results = top_k * max_attempts
    results = vector_store.query(
        query_embedding=query_embedding,
        n_results=n_results,
    )

    # 处理结果
    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        if len(final_results) >= top_k:
            break

        if not meta.get("is_parent", True) and "parent_id" in meta:
            parent_id = meta["parent_id"]
            if parent_id in parent_ids_fetched:
                continue
            parent_ids_fetched.add(parent_id)

            parent_result = vector_store.get([parent_id])
            if parent_result["documents"]:
                final_results.append({
                    "document": parent_result["documents"][0],
                    "title": meta.get("title", "unnamed"),
                    "source": meta.get("source_type"),
                    "distance": distance,
                    "matched_chunk": doc,
                })
        else:
            final_results.append({
                "document": doc,
                "title": meta.get("title", "unnamed"),
                "source": meta.get("source_type"),
                "distance": distance,
                "matched_chunk": None,
            })

    return final_results[:top_k]
