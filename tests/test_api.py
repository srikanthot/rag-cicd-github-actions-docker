def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["config"]["provider"] == "local"
    assert "x-request-id" in r.headers


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_request_id_is_echoed(client):
    assert client.get("/health", headers={"x-request-id": "abc123"}).headers["x-request-id"] == "abc123"


def test_chat_answer(client):
    r = client.post("/api/chat", json={"question": "What torque for the low-voltage spade terminal bolts?"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] and "55 ft-lb" in body["answer"] and body["citations"]


def test_chat_refusal(client):
    body = client.post("/api/chat", json={"question": "What is the capital of France?"}).json()
    assert body["grounded"] is False and body["citations"] == []


def test_chat_validation(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/api/chat", json={"question": "fuse", "top_k": 50}).status_code == 422


def test_not_ready_returns_503(settings):
    from fastapi.testclient import TestClient

    from ragservice.api import create_app
    from ragservice.rag import RAGService

    class Down:
        def search(self, q, k):
            return []

        def ready(self):
            return False, "search unreachable"

    svc = RAGService(settings, Down(), generator=None)
    with TestClient(create_app(settings, service=svc)) as c:
        r = c.get("/ready")
    assert r.status_code == 503 and r.json()["detail"] == "search unreachable"


def test_unhandled_error_returns_500_with_request_id(settings):
    from fastapi.testclient import TestClient

    from ragservice.api import create_app
    from ragservice.rag import RAGService

    class Boom:
        def search(self, q, k):
            raise RuntimeError("index down")

        def ready(self):
            return True, ""

    svc = RAGService(settings, Boom(), generator=None)
    with TestClient(create_app(settings, service=svc), raise_server_exceptions=False) as c:
        r = c.post("/api/chat", json={"question": "fuse"})
    assert r.status_code == 500 and r.json()["request_id"] == r.headers["x-request-id"]
