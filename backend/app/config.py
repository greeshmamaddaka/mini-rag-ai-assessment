from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "minirag_documents"
    groq_api_key: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "llama-3.3-70b-versatile"
    chunk_size: int = 900
    chunk_overlap: int = 120
    top_k: int = 8
    rerank_top_n: int = 4
    min_relevance_score: float = 0.12
    frontend_origin: str = "http://localhost:5173"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
