"""RAG 检索服务 - 分源检索，用 doc_group_id 去重"""
from embedder import embedder
from vector_store import vector_store
from config import config


def _retrieve_by_source(
    query_embedding: list[float],
    source_type: str,
    k: int,
) -> list[dict]:
    """
    按来源类型检索

    Args:
        query_embedding: 查询向量
        source_type: 来源类型 "csv" 或 "ai_tools"
        k: 返回数量

    Returns:
        检索结果列表
    """
    seen_groups = set()
    results = []

    # 查询足够多的候选
    raw = vector_store.query(
        query_embedding=query_embedding,
        n_results=k * 3,
        where={"source_type": source_type},
    )

    if not raw["documents"] or not raw["documents"][0]:
        return results

    for doc, meta, distance in zip(
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
    ):
        if len(results) >= k:
            break

        group_id = meta.get("doc_group_id", "")
        if group_id in seen_groups:
            continue
        seen_groups.add(group_id)

        # 判断是否为 child chunk
        is_child = not meta.get("is_parent", True) and "parent_id" in meta

        if is_child:
            # Child chunk: 获取 parent 文档
            parent_id = meta["parent_id"]
            parent_result = vector_store.get([parent_id])

            if parent_result["documents"]:
                results.append({
                    "document": parent_result["documents"][0],
                    "title": meta.get("title", "unnamed"),
                    "source": meta.get("source_type"),
                    "source_file": meta.get("source_file", ""),
                    "doc_group_id": group_id,
                    "distance": distance,
                    "anchor_text": meta.get("anchor_text"),
                })
        else:
            # Parent 或独立记录
            results.append({
                "document": doc,
                "title": meta.get("title", "unnamed"),
                "source": meta.get("source_type"),
                "source_file": meta.get("source_file", ""),
                "doc_group_id": group_id,
                "distance": distance,
                "anchor_text": None,
            })

    return results


def retrieve(user_query: str, top_k: int | None = None) -> list[dict]:
    """
    检索相关提示词 (分源检索 + 合并)

    Args:
        user_query: 用户需求
        top_k: 返回数量，默认使用配置值

    Returns:
        list of dict: 检索结果，包含 document, title, source, distance, anchor_text
    """
    if top_k is None:
        top_k = config.TOP_K

    query_embedding = embedder.embed(user_query)

    # 分源检索：每类数据源各取一半
    csv_k = (top_k + 1) // 2
    ai_k = (top_k + 1) // 2

    csv_results = _retrieve_by_source(query_embedding, "csv", csv_k)
    ai_results = _retrieve_by_source(query_embedding, "ai_tools", ai_k)

    # 合并并按距离排序
    merged = sorted(csv_results + ai_results, key=lambda x: x["distance"])

    # 最终去重 (防止两源有相同的 doc_group_id，虽然不太可能)
    seen = set()
    final = []
    for r in merged:
        if r["doc_group_id"] not in seen:
            seen.add(r["doc_group_id"])
            final.append(r)

    return final[:top_k]
