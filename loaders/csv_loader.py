"""CSV 数据加载器 - 加载 prompts.csv"""
import csv
import sys
from pathlib import Path
from config import config

# 增大 CSV 字段大小限制
csv.field_size_limit(sys.maxsize)


def load_prompts_csv() -> list[dict]:
    """
    加载 prompts.csv 文件

    Returns:
        list of dict: 每条记录包含 id, document, metadata
    """
    csv_path = Path(config.PROMPTS_CSV_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(f"prompts.csv not found: {csv_path}")

    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            # 组合 act + prompt 作为完整文档
            document = f"【角色】{row.get('act', '')}\n\n{row.get('prompt', '')}"

            records.append({
                "id": f"csv_{idx:06d}",
                "document": document,
                "metadata": {
                    "source": "prompts_csv",
                    "name": row.get("act", ""),
                    "type": row.get("type", "unknown"),
                    "for_devs": row.get("for_devs", ""),
                    "contributor": row.get("contributor", ""),
                },
            })

    return records


if __name__ == "__main__":
    # 测试加载
    records = load_prompts_csv()
    print(f"Loaded {len(records)} records from prompts.csv")
    if records:
        print(f"First record: {records[0]['metadata']['name']}")
