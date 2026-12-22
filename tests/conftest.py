import pytest
from fastapi.testclient import TestClient

from ragservice.api import create_app
from ragservice.config import Settings
from ragservice.providers.local import ExtractiveGenerator, LocalIndex
from ragservice.rag import RAGService


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(_env_file=None, rag_provider="local")


@pytest.fixture(scope="session")
def index(settings) -> LocalIndex:
    return LocalIndex.from_jsonl(settings.corpus_path)


@pytest.fixture(scope="session")
def service(settings, index) -> RAGService:
    return RAGService(settings, index, ExtractiveGenerator(index))


@pytest.fixture()
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c
