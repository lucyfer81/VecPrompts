"""数据导入脚本 - 将提示词导入向量库"""
import time
from embedder import embedder
from vector_store import vector_store
from loaders import load_prompts_csv, load_ai_tools
from models import PromptRecord


def ingest_batch(records: list[PromptRecord], batch_size: int = 20) -> None:
    """批量导入 PromptRecord 到向量库"""
    total = len(records)
    imported = 0

    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]

        # 重试机制
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # 生成 embeddings
                documents = [r.content for r in batch]
                embeddings = embedder.embed_batch(documents)

                # 添加到向量库
                vector_store.add(
                    ids=[r.id for r in batch],
                    documents=documents,
                    metadatas=[r.to_chroma_metadata() for r in batch],
                    embeddings=embeddings,
                )
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"\n批次 {i//batch_size + 1} 失败，重试 {attempt + 2}/{max_retries}...")
                    time.sleep(2)
                else:
                    print(f"\n跳过批次 {i//batch_size + 1}: {e}")
                    # 逐条处理失败的批次
                    for record in batch:
                        try:
                            emb = embedder.embed(record.content)
                            vector_store.add(
                                ids=[record.id],
                                documents=[record.content],
                                metadatas=[record.to_chroma_metadata()],
                                embeddings=[emb],
                            )
                        except Exception as e2:
                            print(f"  跳过记录 {record.id}: {str(e2)[:50]}")
                    break

        imported += len(batch)
        print(f"\rProgress: {imported}/{total} ({imported * 100 // total}%)", end="", flush=True)

    print()  # 换行


def main():
    print("=" * 50)
    print("VecPrompts - 数据导入")
    print("=" * 50)

    # 检查现有数据
    current_count = vector_store.count()
    if current_count > 0:
        print(f"向量库已有 {current_count} 条记录")
        confirm = input("是否清空并重新导入？(y/N): ")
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
    parents = [r for r in ai_records if not r.is_fragment]
    children = [r for r in ai_records if r.is_fragment]
    print(f"加载 {len(ai_records)} 条记录（Parents: {len(parents)}, Children: {len(children)}）")
    ingest_batch(ai_records)

    # 完成
    final_count = vector_store.count()
    print("\n" + "=" * 50)
    print(f"导入完成！共 {final_count} 条记录")
    print("=" * 50)


if __name__ == "__main__":
    main()
