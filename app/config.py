from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/ragqa"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fallback_model: str = "llama-3.1-8b-instant"
    hf_api_key: str = ""
    hf_embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    chunk_tokens: int = 600
    chunk_overlap: float = 0.13
    top_n_semantic: int = 20
    top_n_lexical: int = 20
    top_k: int = 5
    rrf_k: int = 60
    min_evidence_score: float = 0.008
    data_dir: str = "./data/pdfs"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
