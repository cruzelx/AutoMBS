from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/autombs"
    redis_url: str = "redis://localhost:6379"
    chroma_path: str = "./data/chroma"
    mbs_xml_path: str = "./data/mbs_schedule.xml"
    confidence_threshold: float = 0.85
    worker_concurrency: int = 3
    cache_ttl_days: int = 30
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
