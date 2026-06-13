from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    API_PORT: int = 8725
    API_HOST: str = "0.0.0.0"

    BASE_DIR: Path = Path(__file__).resolve().parent
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    CHUNK_DIR: Path = BASE_DIR / "chunks"
    DB_PATH: Path = BASE_DIR / "audio_service.db"

    MAX_FILE_DURATION: int = 600
    CHUNK_DURATION: int = 30
    SAMPLE_RATE: int = 22050

    SIMILARITY_TOP_K: int = 10
    MIN_AUDIO_QUALITY: float = 0.3

    class Config:
        env_file = ".env"


settings = Settings()

settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.CHUNK_DIR.mkdir(parents=True, exist_ok=True)
