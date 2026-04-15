from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True, slots=True)
class Settings:
    project_name: str = "PDF Atlas RAG"
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "4"))
    min_similarity_score: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.35"))
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "25"))
    data_dir: Path = BASE_DIR / "data"
    index_dir: Path = BASE_DIR / "data" / "indexes"
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    static_dir: Path = BASE_DIR / "app" / "static"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


settings = Settings()
