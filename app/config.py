import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base directory of the backend
BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    OPENROUTER_API_KEY: str = ""
    
    ANALYST_MODEL: str = "google/gemma-4-31b-it:free"
    CREATIVE_MODEL: str = "meta-llama/llama-3.3-70b-instruct:free"
    SKEPTIC_MODEL: str = "openai/gpt-oss-120b:free"
    AGGREGATOR_MODEL: str = "google/gemma-4-31b-it:free"
    
    # Defaults to local sqlite
    COUNCIL_DATABASE_URL: str = "sqlite+aiosqlite:///./council.db"
    
    PORT: int = 8000
    HOST: str = "127.0.0.1"

    # Load from .env file in the backend directory
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
