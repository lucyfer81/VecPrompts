"""数据导入脚本 - 将提示词导入向量库"""
from embedder import embedder
from vector_store import vector_store
from loaders import load_prompts_csv, load_ai_tools


def ingest_batch(records: list[dict], batch_size: int = 100) -> None:
    """批量导入记录到向量库"""
    total = len(records)
    imported = 0

    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]

        # 生成 embeddings
        documents = [r["document"] for r in batch]
        embeddings = embedder.embed_batch(documents)

        # 添加到向量库
        vector_store.add(
            ids=[r["id"] for r in batch],
            documents=documents,
            metadatas=[r["metadata"] for r in batch],
            embeddings=embeddings,
        )

        imported += len(batch)
        print(f"Progress: {imported}/{total} ({imported * 100 // total}%)")


def main():
    print("=" * 50)
    print("VecPrompts - 数据导入")
    print("=" * 50)

    # 检查现有数据
    current_count = vector_store.count()
    if current_count > 0:
        confirm = input(f"向量库已有 {current_count} 条记录，是否清空并重新导入？(y/N): ")
        if confirm.lower() == "y":
            vector_store.delete_all()
            print("已清空向量库")
        else:
            print("取消导入")
            return

    # 导入 prompts.csv
    print("\n[1/2] 导入 prompts.csv...")
    csv_records = load_prompts_csv()
    print(f"加载 {len(csv_records)} 条记录")
    ingest_batch(csv_records)

    # 导入 AI 工具提示词
    print("\n[2/2] 导入 AI 工具提示词...")
    ai_records = load_ai_tools()
    print(f"加载 {len(ai_records)} 条记录（含 parent 和 child chunks）")
    ingest_batch(ai_records)

    # 完成
    final_count = vector_store.count()
    print("\n" + "=" * 50)
    print(f"导入完成！共 {final_count} 条记录")
    print("=" * 50)


if __name__ == "__main__":
    main()
