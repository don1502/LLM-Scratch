"""
Tests for the Flask API in server.py.

The real GPT-2 model is never loaded: ``server.generate`` is replaced
with a stub and the module-level model state is patched per test.
"""

import pytest

import server


class GenerateSpy:
    def __init__(self, result="  generated text  ", exc=None):
        self.result = result
        self.exc = exc
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.result


@pytest.fixture
def client():
    server.app.config["TESTING"] = True
    with server.app.test_client() as c:
        yield c


@pytest.fixture
def loaded(monkeypatch):
    """Pretend the model is loaded and capture calls to generate()."""
    spy = GenerateSpy()
    monkeypatch.setattr(server, "model_loaded", True)
    monkeypatch.setattr(server, "model_error", None)
    monkeypatch.setattr(server, "model", object())
    monkeypatch.setattr(server, "tokenizer", object())
    monkeypatch.setattr(server, "generate", spy)
    return spy


@pytest.fixture
def not_loaded(monkeypatch):
    monkeypatch.setattr(server, "model_loaded", False)
    monkeypatch.setattr(server, "model_error", None)


class TestHealth:
    def test_ok_when_model_loaded(self, client, loaded):
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.get_json() == {
            "status": "ok",
            "model": "GPT-2 124M",
            "message": "Model loaded and ready for inference",
        }

    def test_503_while_loading(self, client, not_loaded):
        res = client.get("/api/health")
        assert res.status_code == 503
        body = res.get_json()
        assert body["status"] == "error"
        assert body["model"] is None
        assert body["message"] == "Model not loaded yet"

    def test_503_reports_load_error(self, client, not_loaded, monkeypatch):
        monkeypatch.setattr(server, "model_error", "checkpoint missing")
        res = client.get("/api/health")
        assert res.status_code == 503
        assert res.get_json()["message"] == "checkpoint missing"

    def test_post_not_allowed(self, client):
        assert client.post("/api/health").status_code == 405


class TestChatValidation:
    def test_503_when_model_not_loaded(self, client, not_loaded):
        res = client.post("/api/chat", json={"message": "hi"})
        assert res.status_code == 503
        assert res.get_json()["error"] == "Model not loaded"

    def test_400_when_message_missing(self, client, loaded):
        res = client.post("/api/chat", json={"max_tokens": 10})
        assert res.status_code == 400
        assert "message" in res.get_json()["message"]
        assert loaded.calls == []

    @pytest.mark.parametrize("msg", ["", "   ", "\n\t"])
    def test_400_when_message_blank(self, client, loaded, msg):
        res = client.post("/api/chat", json={"message": msg})
        assert res.status_code == 400
        assert res.get_json()["message"] == "Message cannot be empty"
        assert loaded.calls == []

    def test_get_not_allowed(self, client):
        assert client.get("/api/chat").status_code == 405

    @pytest.mark.xfail(
        strict=True,
        reason="Known bug: a non-string 'message' raises AttributeError outside the try block (500)",
    )
    def test_400_when_message_not_a_string(self, client, loaded):
        res = client.post("/api/chat", json={"message": 123})
        assert res.status_code == 400


class TestChatGeneration:
    def test_success_returns_stripped_response(self, client, loaded):
        res = client.post("/api/chat", json={"message": "  Hello JARVIS  "})
        assert res.status_code == 200
        body = res.get_json()
        assert body["response"] == "generated text"
        assert isinstance(body["time_seconds"], (int, float))

    def test_passes_prompt_and_defaults(self, client, loaded):
        client.post("/api/chat", json={"message": "  Hello  "})
        (call,) = loaded.calls
        assert call["prompt"] == "Hello"
        assert call["max_new_tokens"] == 100
        assert call["temperature"] == 0.7
        assert call["top_k"] == 50
        assert call["model"] is server.model
        assert call["tokenizer"] is server.tokenizer
        assert call["device"] in {"cpu", "cuda"}

    @pytest.mark.parametrize(
        "payload, field, expected",
        [
            ({"max_tokens": 10_000}, "max_new_tokens", 500),
            ({"max_tokens": 42}, "max_new_tokens", 42),
            ({"temperature": 5.0}, "temperature", 2.0),
            ({"temperature": -1.0}, "temperature", 0.0),
            ({"temperature": 1.2}, "temperature", 1.2),
            ({"top_k": 1_000}, "top_k", 100),
            ({"top_k": -3}, "top_k", 0),
            ({"top_k": 7}, "top_k", 7),
        ],
    )
    def test_parameters_are_clamped(self, client, loaded, payload, field, expected):
        res = client.post("/api/chat", json={"message": "hi", **payload})
        assert res.status_code == 200
        assert loaded.calls[0][field] == expected

    def test_500_when_generation_fails(self, client, loaded):
        loaded.exc = RuntimeError("CUDA out of memory")
        res = client.post("/api/chat", json={"message": "hi"})
        assert res.status_code == 500
        assert res.get_json() == {
            "error": "Generation failed",
            "message": "CUDA out of memory",
        }


class TestInitModel:
    def test_success_sets_state(self, monkeypatch):
        sentinel_model, sentinel_tok = object(), object()
        monkeypatch.setattr(server, "load_model", lambda **kw: (sentinel_model, sentinel_tok))
        monkeypatch.setattr(server, "model_loaded", False)
        monkeypatch.setattr(server, "model", None)
        monkeypatch.setattr(server, "tokenizer", None)
        server.init_model()
        assert server.model_loaded is True
        assert server.model is sentinel_model
        assert server.tokenizer is sentinel_tok

    def test_failure_records_error(self, monkeypatch, capsys):
        def boom(**kwargs):
            raise FileNotFoundError("No TensorFlow checkpoint found")

        monkeypatch.setattr(server, "load_model", boom)
        monkeypatch.setattr(server, "model_loaded", True)
        monkeypatch.setattr(server, "model_error", None)
        server.init_model()
        assert server.model_loaded is False
        assert server.model_error == "No TensorFlow checkpoint found"
