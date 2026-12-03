from __future__ import annotations

import json
import math
import re

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bielik_one_llama_cpp.api import create_app
from bielik_one_llama_cpp.backend import BackendBusyError, ContextLimitError
from bielik_one_llama_cpp.config import EngineConfig
from bielik_one_llama_cpp.decision import DecisionEngine
from bielik_one_llama_cpp.llama_server_backend import LlamaServerBackend

_SPECIAL_WORDS = ["<s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "yes", "no"]
_TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<think>|</think>|<s>|yes|no|[\s\S]")


def _fake_tokenize(text: str, *, add_special: bool = False) -> list[int]:
    vocab = {w: i + 1 for i, w in enumerate(_SPECIAL_WORDS)}
    tokens = [1] if add_special else []
    for part in _TOKEN_RE.findall(text):
        if part in vocab:
            tokens.append(vocab[part])
        else:
            for b in part.encode("utf-8"):
                tokens.append(1000 + b)
    return tokens


def _make_mock_llama_server(seen_completions: list[dict] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/props":
            return httpx.Response(200, json={
                "model_alias": "bielik-one",
                "default_generation_settings": {"n_ctx": 32768},
                "total_slots": 4,
            })
        if path == "/v1/models":
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"id": "bielik-one", "object": "model", "owned_by": "llamacpp"}],
            })
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/tokenize":
            body = json.loads(request.content)
            toks = _fake_tokenize(body["content"], add_special=bool(body.get("add_special", False)))
            if body.get("with_pieces"):
                inv = {i + 1: w for i, w in enumerate(_SPECIAL_WORDS)}
                return httpx.Response(200, json={
                    "tokens": [{"id": t, "piece": inv.get(t, "?")} for t in toks]
                })
            return httpx.Response(200, json={"tokens": toks})
        if path == "/completion":
            body = json.loads(request.content)
            if seen_completions is not None:
                seen_completions.append(body)
            # Assign deterministic relative probabilities based on logit_bias token IDs.
            biases = body.get("logit_bias") or []
            raw_logits = {}
            for tid, _bias in biases:
                if tid == 1000 + ord("A"):
                    raw_logits[tid] = 3.0
                elif tid == 1000 + ord("B"):
                    raw_logits[tid] = 1.0
                elif tid == 6:  # yes
                    raw_logits[tid] = 2.0
                elif tid == 7:  # no
                    raw_logits[tid] = -1.0
                else:
                    raw_logits[tid] = 0.0
            max_z = max(raw_logits.values())
            exps = {tid: math.exp(z - max_z) for tid, z in raw_logits.items()}
            total = sum(exps.values())
            top_probs = [
                {"id": tid, "token": str(tid), "prob": val / total}
                for tid, val in sorted(exps.items(), key=lambda kv: -kv[1])
            ]
            return httpx.Response(200, json={
                "content": "",
                "completion_probabilities": [{"id": top_probs[0]["id"], "top_probs": top_probs}],
            })
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            if body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=b'data: {"choices":[{"delta":{"content":"Hej"}}]}\n\ndata: [DONE]\n\n',
                )
            return httpx.Response(200, json={
                "id": "chat-ls",
                "object": "chat.completion",
                "model": body.get("model", "bielik-one"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Z llama-server"}}],
            })
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def _make_async_mock_llama_server():
    sync_transport = _make_mock_llama_server()

    class _Stream(httpx.AsyncByteStream):
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def __aiter__(self):
            yield self._data

    async def async_handler(request: httpx.Request) -> httpx.Response:
        resp = sync_transport.handle_request(request)
        body_bytes = resp.read()
        return httpx.Response(
            status_code=resp.status_code,
            headers=[(k, v) for k, v in resp.headers.raw if k.lower() != b"content-length"],
            stream=_Stream(body_bytes),
        )

    return httpx.MockTransport(async_handler)


def test_llama_server_backend_tokenizes_scores_and_preserves_logit_ratios():
    seen: list[dict] = []
    client = httpx.Client(transport=_make_mock_llama_server(seen))
    backend = LlamaServerBackend(
        EngineConfig(backend_url="http://127.0.0.1:8080", backend_workers=4),
        client=client,
    )
    try:
        assert backend.mode == "native"
        assert backend.model_alias == "bielik-one"
        assert backend.bos_token == "<s>"
        assert backend.max_ctx == 32768

        engine = DecisionEngine(backend, calibration=False)
        res = engine.decide({
            "model": "bielik-one",
            "state": "Klient nie zapłacił faktury w terminie.",
            "read_twice": False,
            "questions": {
                "status": {
                    "type": "choice",
                    "instructions": "Status?",
                    "criteria": {"overdue": "Po terminie", "paid": "Opłacona"},
                },
                "late": {
                    "type": "noul",
                    "instructions": "Czy spóźniona?",
                    "criteria": {"false": "Nie", "true": "Tak"},
                },
            },
        })
        assert res["answers"]["status"]["choice"] == "overdue"
        expected_p_a = math.exp(3.0) / (math.exp(3.0) + math.exp(1.0))
        assert res["answers"]["status"]["probabilities"]["overdue"] == pytest.approx(expected_p_a, rel=1e-5)
        assert res["answers"]["late"]["noul"] == pytest.approx(1.0 / (1.0 + math.exp(-3.0)), rel=1e-5)

        assert len(seen) == 2
        assert all(req["post_sampling_probs"] is True for req in seen)
        assert all(req["samplers"] == ["temperature"] for req in seen)
        assert all(req["cache_prompt"] is True for req in seen)
        assert all(req["mirostat"] == 0 for req in seen)
        assert all(req["dynatemp_range"] == 0.0 for req in seen)
        assert all(req["n_predict"] == 1 for req in seen)
    finally:
        backend.close()
        client.close()


def test_llama_server_backend_enforces_context_limit():
    client = httpx.Client(transport=_make_mock_llama_server())
    backend = LlamaServerBackend(
        EngineConfig(backend_url="http://127.0.0.1:8080"),
        client=client,
    )
    try:
        with pytest.raises(ContextLimitError):
            backend.score_tokens([1] * 32768, [6, 7])
    finally:
        backend.close()
        client.close()


def test_llama_server_app_health_models_chat_and_systemone():
    client = httpx.Client(transport=_make_mock_llama_server())
    backend = LlamaServerBackend(
        EngineConfig(backend_url="http://127.0.0.1:8080"),
        client=client,
    )
    try:
        engine = DecisionEngine(backend, calibration=False)
        app = create_app(
            engine,
            model_id=backend.model_alias,
            backend=backend,
            proxy_transport=_make_async_mock_llama_server(),
        )
        with TestClient(app) as test_client:
            health = test_client.get("/v1/systemone/health")
            assert health.status_code == 200
            assert health.json()["engine"] == "llama-server"

            models = test_client.get("/v1/models")
            assert models.status_code == 200
            assert models.json()["data"][0]["id"] == "bielik-one"

            resp = test_client.post("/v1/systemone", json={
                "model": "bielik-one",
                "state": "test",
                "read_twice": False,
                "questions": {"q": {"type": "noul", "instructions": "Czy?"}},
            })
            assert resp.status_code == 200
            assert resp.json()["answers"]["q"]["noul"] > 0.9

            chat = test_client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "Hej"}],
            })
            assert chat.status_code == 200
            assert chat.json()["choices"][0]["message"]["content"] == "Z llama-server"
            assert chat.json()["model"] == "bielik-one"

            stream_chat = test_client.post("/v1/chat/completions", json={
                "model": "bielik-one",
                "messages": [{"role": "user", "content": "Hej"}],
                "stream": True,
            })
            assert stream_chat.status_code == 200
            assert "Hej" in stream_chat.text
    finally:
        backend.close()
        client.close()


def test_llama_server_startup_is_lazy_and_maps_503_and_n_ctx():
    tokenize_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tokenize_calls
        path = request.url.path
        if path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 32768}})
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "custom-gguf"}]})
        if path == "/tokenize":
            tokenize_calls += 1
            body = json.loads(request.content)
            toks = _fake_tokenize(body["content"], add_special=bool(body.get("add_special", False)))
            if body.get("with_pieces"):
                # Simulate llama-server returning empty piece for special BOS token.
                return httpx.Response(200, json={"tokens": [{"id": 1, "piece": ""}]})
            return httpx.Response(200, json={"tokens": toks})
        if path == "/detokenize":
            return httpx.Response(200, json={"content": "<s>"})
        if path == "/completion":
            return httpx.Response(503, json={"error": "server busy"})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = LlamaServerBackend(
        EngineConfig(backend_url="http://127.0.0.1:8080", n_ctx=8192),
        client=client,
    )
    try:
        assert backend.bos_token == "<s>"
        assert backend.max_ctx == 8192
        engine = DecisionEngine(backend, calibration=False, model_id="my-served-name")
        assert "custom-gguf" in engine.aliases
        assert tokenize_calls < 200  # Did not eagerly scan a..z and AA..ZZ at startup.
        with pytest.raises(BackendBusyError):
            backend.score_tokens([1, 2, 3], [6, 7])
    finally:
        backend.close()
        client.close()


def test_llama_server_sends_backend_api_key_maps_backend_model_and_enforces_frontend_api_key():
    seen_auth_paths: list[tuple[str, str | None]] = []
    seen_upstream_chat_models: list[str] = []
    sync_transport = _make_mock_llama_server()

    def auth_sync_handler(request: httpx.Request) -> httpx.Response:
        seen_auth_paths.append((request.url.path, request.headers.get("authorization")))
        if request.headers.get("authorization") != "Bearer test-secret-key":
            return httpx.Response(401, json={"error": "unauthorized"})
        if request.url.path == "/v1/chat/completions":
            seen_upstream_chat_models.append(json.loads(request.content).get("model"))
        return sync_transport.handle_request(request)

    class _Stream(httpx.AsyncByteStream):
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def __aiter__(self):
            yield self._data

    async def auth_async_handler(request: httpx.Request) -> httpx.Response:
        resp = auth_sync_handler(request)
        body_bytes = resp.read()
        return httpx.Response(
            status_code=resp.status_code,
            headers=[(k, v) for k, v in resp.headers.raw if k.lower() != b"content-length"],
            stream=_Stream(body_bytes),
        )

    client = httpx.Client(transport=httpx.MockTransport(auth_sync_handler))
    config = EngineConfig(
        backend_url="http://127.0.0.1:8080",
        backend_api_key="test-secret-key",
        backend_model_name="upstream-bielik",
    )
    assert "test-secret-key" not in repr(config)

    backend = LlamaServerBackend(config, client=client)
    try:
        assert backend.model_alias == "upstream-bielik"
        assert backend.configured_backend_model_name == "upstream-bielik"
        engine = DecisionEngine(backend, calibration=False, model_id="bielik-one")
        app = create_app(
            engine,
            model_id="bielik-one",
            backend=backend,
            api_key="frontend-key",
            proxy_transport=httpx.MockTransport(auth_async_handler),
        )
        with TestClient(app) as test_client:
            # Public liveness endpoint works without frontend API key.
            assert test_client.get("/health").status_code == 200

            # /v1/* rejects missing or wrong frontend API key.
            assert test_client.get("/v1/models").status_code == 401
            assert test_client.post(
                "/v1/systemone",
                json={"state": "s", "questions": {"q": {"type": "noul"}}},
                headers={"Authorization": "Bearer wrong-key"},
            ).status_code == 401
            assert test_client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hej"}]},
            ).status_code == 401

            auth = {"Authorization": "Bearer frontend-key"}
            health = test_client.get("/v1/systemone/health", headers=auth)
            assert health.status_code == 200
            assert health.json()["model"] == "bielik-one"

            models = test_client.get("/v1/models", headers=auth)
            assert models.status_code == 200
            assert models.json()["data"][0]["id"] == "bielik-one"

            dec = test_client.post("/v1/systemone", headers=auth, json={
                "state": "Stan testowy",
                "read_twice": False,
                "questions": {"q": {"type": "noul", "instructions": "Czy?"}},
            })
            assert dec.status_code == 200
            assert dec.json()["model"] == "bielik-one"

            chat = test_client.post("/v1/chat/completions", headers=auth, json={
                "model": "bielik-one",
                "messages": [{"role": "user", "content": "Hej"}],
            })
            assert chat.status_code == 200
            assert chat.json()["model"] == "bielik-one"

        assert seen_upstream_chat_models == ["upstream-bielik"]
        checked_paths = {p for p, _ in seen_auth_paths}
        assert {"/props", "/v1/models", "/tokenize", "/health", "/completion", "/v1/chat/completions"} <= checked_paths
        assert all(header == "Bearer test-secret-key" for _, header in seen_auth_paths)
    finally:
        backend.close()
        client.close()
