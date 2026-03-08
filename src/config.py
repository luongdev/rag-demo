from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql+asyncpg://rag_user:rag_pass@localhost:5432/codebase_rag"
    database_url_sync: str = "postgresql://rag_user:rag_pass@localhost:5432/codebase_rag"

    # Ollama LLM
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:32b"

    # Embedding
    embedding_model_id: str = "jinaai/jina-embeddings-v2-base-code"
    embedding_device: str = "mps"
    embedding_batch_size: int = 16

    # Chunking
    default_chunk_max_tokens: int = 512
    default_chunk_overlap_tokens: int = 50

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
