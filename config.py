"""配置加载模块"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """应用配置"""

    # SiliconFlow
    SILICONFLOW_BASE_URL: str = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    SILICONFLOW_API_KEY: str = os.getenv("SILICONFLOW_API_KEY", "")
    SILICONFLOW_MODEL: str = os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen2.5-72B-Instruct")
    SILICONFLOW_EMBEDDING_MODEL: str = os.getenv(
        "SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5"
    )

    # ChromaDB
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    # 数据源路径
    PROMPTS_CSV_PATH: str = os.path.expanduser(
        os.getenv("PROMPTS_CSV_PATH", "~/code-universe/prompts.chat/prompts.csv")
    )
    AI_TOOLS_PATH: str = os.path.expanduser(
        os.getenv("AI_TOOLS_PATH", "~/code-universe/system-prompts-and-models-of-ai-tools")
    )

    # RAG 参数
    TOP_K: int = 5

    @classmethod
    def validate(cls) -> None:
        """验证必要配置"""
        if not cls.SILICONFLOW_API_KEY:
            raise ValueError("SILICONFLOW_API_KEY is required in .env")


config = Config()
