import pytest
from pydantic import ValidationError

from ragservice.config import Settings


def test_local_is_default_and_needs_no_secrets(monkeypatch):
    monkeypatch.delenv("RAG_PROVIDER", raising=False)
    s = Settings(_env_file=None)
    assert s.rag_provider == "local"
    assert s.public_summary()["provider"] == "local"


def test_azure_lists_every_missing_setting():
    with pytest.raises(ValidationError) as err:
        Settings(_env_file=None, rag_provider="azure", azure_openai_endpoint="https://x.openai.azure.com")
    msg = str(err.value)
    assert "AZURE_SEARCH_ENDPOINT" in msg and "AZURE_OPENAI_API_KEY" in msg
    assert "AZURE_OPENAI_ENDPOINT" not in msg


def test_endpoint_must_be_https():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, azure_search_endpoint="http://search.example")


def azure_settings(**kw) -> Settings:
    base = dict(
        rag_provider="azure",
        azure_openai_endpoint="https://x.openai.azure.com/",
        azure_openai_api_key="k",
        azure_openai_chat_deployment="chat",
        azure_openai_embedding_deployment="embed",
        azure_search_endpoint="https://s.search.windows.net",
        azure_search_api_key="k",
    )
    base.update(kw)
    return Settings(_env_file=None, **base)


def test_public_summary_never_contains_keys():
    s = azure_settings(azure_openai_api_key="secret-key-1", azure_search_api_key="secret-key-2")
    text = str(s.public_summary())
    assert "secret-key" not in text
    assert s.azure_openai_endpoint == "https://x.openai.azure.com"


def test_log_level_is_case_insensitive():
    assert Settings(_env_file=None, log_level="debug").log_level == "DEBUG"
