"""Configuration and workspace paths."""
from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
ONTOLOGY_PATH = ROOT / "ontology" / "domain.ttl"
INPUT_DIR = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    aws_region: str = "us-east-1"
    bedrock_region: str = ""
    bedrock_model_id: str = "us.amazon.nova-2-lite-v1:0"
    bedrock_api_key: str = ""
    bedrock_max_tokens: int = 4096
    bedrock_temperature: float = 0.0
    llm_max_retries: int = 3
    llm_provider: str = "bedrock"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:latest"
    min_extraction_confidence: float = 0.35
    extraction_chunk_chars: int = 12000
    extraction_chunk_overlap: int = 400
    shacl_quality_tier: str = "standard"  # basic | standard | strict

    @property
    def region(self) -> str:
        return self.bedrock_region or self.aws_region


def get_settings() -> Settings:
    return Settings()
