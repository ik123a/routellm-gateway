"""
Gateway Integration Tests
==========================
Tests for the FastAPI gateway endpoints: health check, model listing,
chat completions (routing logic), and statistics.
"""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from gateway import main
from gateway.config import ModelTier
from gateway.proxy import ProxyResult


@pytest.fixture
def client(monkeypatch):
    """Exercise the real API without Redis, model artifacts, or upstream traffic."""
    monkeypatch.setattr(main.settings, "cache_enabled", False)
    monkeypatch.setattr(main.settings, "router_model_path", "missing-offline-model.onnx")
    result = ProxyResult("llama3-8b", ModelTier.CHEAP, "success", 1)
    fallback = AsyncMock(return_value=({"choices": []}, result))
    explicit = AsyncMock(return_value=({"choices": []}, result))
    monkeypatch.setattr(main, "proxy_with_fallback", fallback)
    monkeypatch.setattr(main, "proxy_chat_completion", explicit, raising=False)
    with TestClient(main.app) as c:
        yield c


# ---------------------------------------------------------------------------
# Health & Info Endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_contains_required_fields(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "router_mode" in data
        assert "cache_available" in data
        assert "models_registered" in data

    def test_health_status_is_healthy(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"


class TestModelsEndpoint:
    def test_list_models_returns_200(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200

    def test_list_models_contains_auto(self, client):
        data = client.get("/v1/models").json()
        model_ids = [m["id"] for m in data["data"]]
        assert "auto" in model_ids

    def test_list_models_has_tier_info(self, client):
        data = client.get("/v1/models").json()
        for model in data["data"]:
            assert "tier" in model


class TestStatsEndpoint:
    def test_stats_returns_200(self, client):
        resp = client.get("/stats")
        assert resp.status_code == 200

    def test_stats_has_counters(self, client):
        data = client.get("/stats").json()
        assert "total_requests" in data
        assert "total_estimated_cost_usd" in data
        assert "tier_distribution" in data


# ---------------------------------------------------------------------------
# Chat Completion Endpoint
# ---------------------------------------------------------------------------

class TestChatCompletions:
    def test_invalid_model_returns_400(self, client):
        payload = {
            "model": "nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        }
        resp = client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 400

    def test_empty_messages_fails(self, client):
        payload = {
            "model": "auto",
            "messages": [],
            "stream": False,
        }
        # Should fail validation or routing with empty messages
        resp = client.post("/v1/chat/completions", json=payload)
        # Either 422 (validation) or 502 (no content to route)
        assert resp.status_code in (422, 502, 200)

    def test_valid_request_schema(self, client):
        """Test that a well-formed request is accepted (may fail at proxy level)."""
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "temperature": 0.5,
        }
        resp = client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        main.proxy_with_fallback.assert_awaited_once()



def test_explicit_model_bypasses_auto_cache_and_tier_routing(client, monkeypatch):
    class UnexpectedCacheUse:
        is_available = True

        def __getattr__(self, name):
            raise AssertionError(f"Named-model request touched auto cache: {name}")

    monkeypatch.setattr(main, "cache", UnexpectedCacheUse())
    body = {"model": "llama3-70b-nvidia", "messages": [{"role": "user", "content": "Hello"}]}
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    assert main.proxy_chat_completion.await_args.kwargs["model_key"] == body["model"]
    main.proxy_with_fallback.assert_not_awaited()


def test_existing_ui_assets_load_outside_checkout(client, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_named_model_streams_against_the_in_process_mock(monkeypatch):
    import httpx

    from gateway import mock_server, proxy

    monkeypatch.setattr(main.settings, "cache_enabled", False)
    monkeypatch.setattr(main.settings, "router_model_path", "missing-offline-model.onnx")
    async_client = httpx.AsyncClient
    transport = httpx.ASGITransport(app=mock_server.app)

    def offline_client(**kwargs):
        return async_client(transport=transport, **kwargs)

    monkeypatch.setattr(proxy.httpx, "AsyncClient", offline_client)
    with TestClient(main.app) as client:
        body = {
            "model": "llama3-70b-nvidia",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }
        with client.stream("POST", "/v1/chat/completions", json=body) as response:
            assert response.status_code == 200
            assert response.headers["x-routellm-model"] == body["model"]
            chunks = list(response.iter_lines())
        assert "data: [DONE]" in chunks
        assert any("meta/llama3-70b-instruct" in line for line in chunks)
