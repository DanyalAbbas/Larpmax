from fastapi.testclient import TestClient

from app.main import app


def test_health():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "llm_configured" in data
    assert "sources_enabled" in data


def test_index_serves_frontend():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Larpmax" in response.text


def test_brief_rejects_empty_topic():
    client = TestClient(app)
    response = client.post("/api/brief", json={"topic": "   "})
    assert response.status_code == 422


def test_expand_avoids_duplicating_topic_in_query(monkeypatch):
    seen: list[str] = []

    async def fake_retrieve(query: str, max_sources: int | None = None):
        seen.append(query)
        return [
            {
                "id": "s1",
                "number": 1,
                "title": "Raft leader election",
                "url": "https://example.com/raft",
                "type": "paper",
                "snippet": "Randomized timeouts avoid split votes.",
            }
        ]

    from app import main as main_mod
    from app.models import CitedText, ExpandResult

    async def fake_expand(topic: str, node_title: str, node_summary: str, sources):
        return ExpandResult(title=node_title, explanation=CitedText(text="ok", citations=["s1"]))

    monkeypatch.setattr(main_mod, "retrieve_sources", fake_retrieve)
    monkeypatch.setattr(main_mod, "generate_expansion", fake_expand)

    client = TestClient(app)
    response = client.post(
        "/api/expand",
        json={"topic": "Raft", "node_title": "Raft leader election"},
    )
    assert response.status_code == 200
    assert seen == ["Raft leader election"]
