from fastapi.testclient import TestClient
from app.main import app, ollama_service

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "total_requests" in response.json()

def test_ask_validation():
    response = client.post(
        "/ask",
        json={"question": "Hi"}
    )
    assert response.status_code == 422

def test_ask_with_mocked_ollama(monkeypatch):

    async def mock_models():
        return [{"name": "llama3.2:3b"}]

    async def mock_generate(question, model, max_tokens):
        return {
            "model": model,
            "response": "Mocked AI response",
            "latency_ms": 100.0,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "tokens_per_second": 20.0
        }

    monkeypatch.setattr(
        ollama_service,
        "list_models",
        mock_models
    )

    monkeypatch.setattr(
        ollama_service,
        "generate",
        mock_generate
    )

    response = client.post(
        "/ask",
        json={
            "question": "Explain enterprise AI architecture",
            "model": "llama3.2:3b"
        }
    )

    assert response.status_code == 200
    assert response.json()["response"] == "Mocked AI response"


def test_ask_rejects_empty_ollama_response(monkeypatch):

    async def mock_models():
        return [{"name": "qwen3.5:4b"}]

    async def mock_generate(question, model, max_tokens):
        return {
            "model": model,
            "response": "",
            "latency_ms": 100.0,
            "prompt_tokens": 10,
            "completion_tokens": 48,
            "tokens_per_second": 0.17
        }

    monkeypatch.setattr(
        ollama_service,
        "list_models",
        mock_models
    )

    monkeypatch.setattr(
        ollama_service,
        "generate",
        mock_generate
    )

    failed_before = app_metrics = client.get("/metrics").json()["failed_requests"]

    response = client.post(
        "/ask",
        json={
            "question": "Explain retrieval augmented generation",
            "model": "qwen3.5:4b",
            "max_tokens": 48
        }
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an empty response."

    metrics_after = client.get("/metrics").json()

    assert metrics_after["failed_requests"] == failed_before + 1
