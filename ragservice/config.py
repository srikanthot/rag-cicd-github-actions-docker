"""Settings, read from environment variables (and an optional .env file).

``RAG_PROVIDER`` picks the backend:

* ``local``  - BM25 over the bundled corpus and an extractive answerer. No cloud
  account needed; this is what CI, the Docker smoke test and the eval gate use.
* ``azure``  - Azure AI Search (hybrid keyword + vector) and Azure OpenAI.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"

AZURE_REQUIRED = (
    "azure_openai_endpoint",
    "azure_openai_api_key",
    "azure_openai_chat_deployment",
    "azure_openai_embedding_deployment",
    "azure_search_endpoint",
    "azure_search_api_key",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    rag_provider: Literal["local", "azure"] = "local"

    # retrieval and grounding
    top_k: int = Field(default=4, ge=1, le=20)
    score_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum relevance of the best chunk (0-1) before an answer is generated.",
    )
    strict_grounding: bool = True

    # local provider
    corpus_path: Path = DEFAULT_CORPUS

    # Azure OpenAI
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    # Azure AI Search
    azure_search_endpoint: str | None = None
    azure_search_api_key: str | None = None
    azure_search_index_name: str = "technical-manuals"
    azure_search_semantic_config: str | None = None

    # Azure Blob Storage (optional: signed links to the cited PDF page)
    azure_storage_connection_string: str | None = None
    azure_storage_container_name: str = "manuals"
    sas_expiry_minutes: int = Field(default=60, ge=5, le=1440)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    git_sha: str = "dev"

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v

    @field_validator("azure_openai_endpoint", "azure_search_endpoint")
    @classmethod
    def _https(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if not v.startswith("https://"):
            raise ValueError("endpoint must start with https://")
        return v.rstrip("/")

    @model_validator(mode="after")
    def _azure_complete(self) -> Settings:
        if self.rag_provider == "azure":
            missing = [name.upper() for name in AZURE_REQUIRED if not getattr(self, name)]
            if missing:
                raise ValueError(f"RAG_PROVIDER=azure needs: {', '.join(missing)}")
        return self

    def public_summary(self) -> dict:
        """Configuration that is safe to return from /health (no keys)."""
        summary = {
            "provider": self.rag_provider,
            "top_k": self.top_k,
            "score_threshold": self.score_threshold,
            "strict_grounding": self.strict_grounding,
        }
        if self.rag_provider == "azure":
            summary.update(
                search_index=self.azure_search_index_name,
                chat_deployment=self.azure_openai_chat_deployment,
            )
        return summary


@lru_cache
def get_settings() -> Settings:
    return Settings()
