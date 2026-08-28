from fastapi.testclient import TestClient

from llm_audit.api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_rubrics_returns_all_four():
    resp = client.get("/rubrics")
    assert resp.status_code == 200
    ids = {r["id"] for r in resp.json()}
    assert ids == {
        "helpfulness_v1",
        "factual_accuracy_v1",
        "safety_v1",
        "instruction_following_v1",
    }


def test_run_audit_unknown_rubric_404():
    resp = client.post(
        "/audit/run",
        json={"rubric_id": "does_not_exist", "items": []},
    )
    assert resp.status_code == 404


def test_run_audit_without_api_key_returns_503(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    resp = client.post(
        "/audit/run",
        json={
            "rubric_id": "helpfulness_v1",
            "items": [{"id": "x1", "prompt": "hi", "response": "hello"}],
        },
    )
    assert resp.status_code == 503
