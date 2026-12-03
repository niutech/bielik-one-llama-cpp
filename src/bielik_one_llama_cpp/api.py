from __future__ import annotations

import json
import logging
import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from . import __version__
from .backend import BackendBusyError, BackendError, BackendTimeoutError, ContextLimitError
from .config import DEFAULT_SERVED_MODEL_NAME
from .decision import DecisionEngine, InvalidDecisionRequest

MAX_BODY_BYTES = 16 * 1024 * 1024
_LOG = logging.getLogger(__name__)


def _openai_error(
    status: int,
    message: str,
    *,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    if status >= 500:
        err_type = "server_error"
    elif status == 401:
        err_type = "authentication_error"
    else:
        err_type = "invalid_request_error"
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": param,
                "code": status,
            }
        },
        headers=headers,
    )


async def _read_limited_body(request: Request) -> bytes | None:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _prepare_openai_body(raw: bytes, *, model_id: str) -> tuple[dict[str, Any], bytes] | JSONResponse:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _openai_error(400, "Request body must be valid UTF-8 JSON")
    if not isinstance(payload, dict):
        return _openai_error(400, "Request body must be a JSON object")

    model = payload.get("model")
    if model is None:
        payload["model"] = model_id
    elif not isinstance(model, str):
        return _openai_error(400, "model must be a string", param="model")
    else:
        cleaned = model.strip()
        if not cleaned:
            payload["model"] = model_id
        elif cleaned == "decision" and model_id != "decision":
            return _openai_error(
                400,
                f"model 'decision' answers typed decisions at /v1/systemone only; use model {model_id!r} for text generation",
                param="model",
            )
        else:
            payload["model"] = cleaned

    if payload.get("prompt_logprobs") is not None or (
        payload.get("echo")
        and (payload.get("logprobs") is not None or payload.get("top_logprobs") is not None)
    ):
        return _openai_error(400, "prompt logprobs are not supported by this server", param="prompt_logprobs")

    return payload, json.dumps(payload).encode("utf-8")


def create_app(
    engine: DecisionEngine,
    *,
    model_id: str | None = None,
    backend: Any | None = None,
    api_key: str | None = None,
    proxy_transport: Any | None = None,
    max_concurrent_requests: int = 32,
) -> FastAPI:
    active_backend = backend if backend is not None else engine.backend
    served_model = model_id or engine.model_id or DEFAULT_SERVED_MODEL_NAME
    expected_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
    backend_url = getattr(active_backend, "backend_url", None)
    backend_api_key = getattr(active_backend, "backend_api_key", None)
    configured_backend_model = getattr(active_backend, "configured_backend_model_name", None)
    discovered_backend_model = getattr(active_backend, "model_alias", None)
    engine_name = getattr(active_backend, "engine_name", "llama-cpp-python")
    mode = "native" if engine.is_native else "legacy"
    calibration_name = Path(engine.calibration_path).name if engine.calibration_path else None

    in_flight = 0
    slot_lock = threading.Lock()

    def _try_acquire_slot() -> bool:
        nonlocal in_flight
        with slot_lock:
            if max_concurrent_requests > 0 and in_flight >= max_concurrent_requests:
                return False
            in_flight += 1
            return True

    def _release_slot() -> None:
        nonlocal in_flight
        with slot_lock:
            in_flight -= 1

    @asynccontextmanager
    async def _acquire_slot() -> AsyncIterator[None]:
        if not _try_acquire_slot():
            raise BackendBusyError("server concurrency limit reached; retry later")
        try:
            yield
        finally:
            _release_slot()

    proxy_client: httpx.AsyncClient | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal proxy_client
        if backend_url:
            proxy_headers: dict[str, str] = {}
            if isinstance(backend_api_key, str) and backend_api_key.strip():
                proxy_headers["Authorization"] = f"Bearer {backend_api_key.strip()}"
            client_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(180.0, connect=10.0, read=3600.0),
                "trust_env": False,
                "headers": proxy_headers,
            }
            if proxy_transport is not None:
                client_kwargs["transport"] = proxy_transport
            proxy_client = httpx.AsyncClient(**client_kwargs)
        try:
            yield
        finally:
            if proxy_client is not None:
                await proxy_client.aclose()
                proxy_client = None

    app = FastAPI(
        title="Bielik-One llama.cpp unified chat & decision API",
        version=__version__,
        description=(
            "Unified OpenAI-compatible chat/completions and typed SystemOne decisions "
            "for Bielik-11B-v3.2-Instruct without duplicate model memory."
        ),
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.backend = active_backend
    app.state.model_id = served_model

    if expected_api_key is not None:

        @app.middleware("http")
        async def api_key_auth_middleware(request: Request, call_next):
            if request.url.path in {"/health", "/ping"}:
                return await call_next(request)
            auth_header = request.headers.get("authorization")
            provided_key: str | None = None
            if auth_header is not None:
                scheme, _, token = auth_header.strip().partition(" ")
                if scheme.lower() == "bearer" and token.strip():
                    provided_key = token.strip()
            else:
                x_api_key = request.headers.get("x-api-key")
                if x_api_key and x_api_key.strip():
                    provided_key = x_api_key.strip()
            if provided_key is None or not secrets.compare_digest(provided_key, expected_api_key):
                if request.url.path.startswith("/v1/systemone"):
                    return JSONResponse(
                        status_code=401,
                        content={"error": "Invalid or missing API key", "code": "UNAUTHORIZED"},
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                return _openai_error(
                    401,
                    "Invalid or missing API key",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)

    @app.exception_handler(InvalidDecisionRequest)
    async def invalid_request_handler(_: Request, exc: InvalidDecisionRequest) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": str(exc), "code": "INVALID_REQUEST"})

    @app.exception_handler(ContextLimitError)
    async def context_error_handler(_: Request, exc: ContextLimitError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": str(exc), "code": "CONTEXT_LIMIT"})

    @app.exception_handler(BackendBusyError)
    async def backend_busy_handler(_: Request, exc: BackendBusyError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error": str(exc), "code": "BACKEND_UNAVAILABLE"},
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(BackendTimeoutError)
    async def backend_timeout_handler(_: Request, exc: BackendTimeoutError) -> JSONResponse:
        return JSONResponse(status_code=504, content={"error": str(exc), "code": "TIMEOUT"})

    @app.exception_handler(BackendError)
    async def backend_error_handler(_: Request, exc: BackendError) -> JSONResponse:
        _LOG.error("Backend error: %s", exc)
        return JSONResponse(status_code=502, content={"error": "backend inference failed", "code": "BACKEND_ERROR"})

    async def _check_backend_ready() -> JSONResponse | None:
        if backend_url and proxy_client is not None:
            try:
                resp = await proxy_client.get(f"{backend_url}/health")
                resp.raise_for_status()
            except httpx.HTTPError:
                return JSONResponse(
                    status_code=503,
                    content={
                        "status": "backend_unavailable",
                        "error": "llama-server backend is not answering",
                        "code": "BACKEND_UNAVAILABLE",
                    },
                )
        return None

    @app.get("/health")
    @app.get("/ping")
    async def health() -> Response:
        unavailable = await _check_backend_ready()
        if unavailable is not None:
            return unavailable
        return JSONResponse(
            content={
                "status": "ok",
                "engine": engine_name,
                "mode": mode,
                "model": app.state.model_id,
                "calibrated": engine.calibration_enabled,
                "calibration": calibration_name,
            }
        )

    @app.get("/v1/systemone/health")
    async def systemone_health() -> Response:
        unavailable = await _check_backend_ready()
        if unavailable is not None:
            return unavailable
        return JSONResponse(
            content={
                "status": "ok",
                "engine": engine_name,
                "mode": mode,
                "model": app.state.model_id,
                "calibrated": engine.calibration_enabled,
                "calibration": calibration_name,
            }
        )

    @app.get("/v1/models")
    async def models() -> Response:
        if backend_url and proxy_client is not None:
            try:
                resp = await proxy_client.get(f"{backend_url}/v1/models")
                if resp.is_success:
                    try:
                        data = resp.json()
                        if isinstance(data, dict) and isinstance(data.get("data"), list):
                            existing = [item for item in data["data"] if isinstance(item, dict)]
                            matching = next((item for item in existing if item.get("id") == app.state.model_id), None)
                            others = [item for item in data["data"] if not (isinstance(item, dict) and item.get("id") == app.state.model_id)]
                            primary = matching or {"id": app.state.model_id, "object": "model", "owned_by": "speakleash"}
                            data["data"] = [primary, *others]
                            return JSONResponse(content=data, status_code=resp.status_code)
                    except ValueError:
                        pass
                    return Response(
                        content=resp.content,
                        status_code=resp.status_code,
                        media_type="application/json",
                    )
            except httpx.HTTPError:
                return JSONResponse(
                    status_code=502,
                    content={"error": "llama-server unavailable", "code": "BACKEND_UNAVAILABLE"},
                )
        return JSONResponse(
            content={
                "object": "list",
                "data": [{"id": app.state.model_id, "object": "model", "owned_by": "speakleash"}],
            }
        )

    @app.post("/v1/systemone")
    async def systemone(request: Request) -> JSONResponse:
        body = await _read_limited_body(request)
        if body is None:
            return JSONResponse(
                status_code=413,
                content={"error": "request body too large", "code": "PAYLOAD_TOO_LARGE"},
            )
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise InvalidDecisionRequest("body must be valid UTF-8 JSON") from exc
        async with _acquire_slot():
            result = await run_in_threadpool(engine.decide, payload)
        return JSONResponse(content=result)

    async def _handle_openai_generation(request: Request, method_name: str) -> Response:
        body = await _read_limited_body(request)
        if body is None:
            return _openai_error(413, "request body too large")
        prepared = _prepare_openai_body(body, model_id=app.state.model_id)
        if isinstance(prepared, JSONResponse):
            return prepared
        payload, encoded_body = prepared

        if not _try_acquire_slot():
            return _openai_error(503, "server concurrency limit reached; retry later")
        slot_handed_off = False
        try:
            if backend_url and proxy_client is not None:
                is_stream = bool(payload.get("stream"))
                target_backend_model = configured_backend_model or (
                    discovered_backend_model if payload["model"] == app.state.model_id else None
                )
                rewrote_model = (
                    isinstance(target_backend_model, str)
                    and bool(target_backend_model)
                    and target_backend_model != payload["model"]
                )
                if rewrote_model:
                    upstream_payload = dict(payload)
                    upstream_payload["model"] = target_backend_model
                    upstream_body = json.dumps(upstream_payload).encode("utf-8")
                else:
                    upstream_body = encoded_body
                try:
                    proxied = await proxy_client.send(
                        proxy_client.build_request(
                            "POST",
                            f"{backend_url}{request.url.path}",
                            content=upstream_body,
                            headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
                        ),
                        stream=is_stream,
                    )
                except httpx.TimeoutException:
                    return _openai_error(504, "llama-server did not answer in time")
                except httpx.HTTPError:
                    return _openai_error(502, "llama-server unavailable")
                if not is_stream:
                    if rewrote_model and proxied.is_success:
                        try:
                            resp_data = proxied.json()
                            if isinstance(resp_data, dict) and "model" in resp_data:
                                resp_data["model"] = payload["model"]
                                return JSONResponse(content=resp_data, status_code=proxied.status_code)
                        except ValueError:
                            pass
                    return Response(
                        content=proxied.content,
                        status_code=proxied.status_code,
                        media_type=proxied.headers.get("content-type", "application/json"),
                    )

                async def _proxy_stream() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in proxied.aiter_bytes():
                            yield chunk
                    finally:
                        await proxied.aclose()
                        _release_slot()

                slot_handed_off = True
                return StreamingResponse(
                    _proxy_stream(),
                    status_code=proxied.status_code,
                    media_type=proxied.headers.get("content-type", "application/json"),
                )

            handler = getattr(active_backend, method_name, None)
            if not callable(handler):
                return _openai_error(501, "Text generation is not supported by this backend")

            if payload.get("stream"):
                sentinel = object()
                try:
                    stream_iter = await run_in_threadpool(handler, payload)
                    first_chunk = await run_in_threadpool(next, stream_iter, sentinel)
                except BackendBusyError as exc:
                    return _openai_error(503, str(exc))
                except BackendTimeoutError as exc:
                    return _openai_error(504, str(exc))
                except BackendError as exc:
                    _LOG.error("Streaming backend error: %s", exc)
                    return _openai_error(502, "backend generation failed")
                except (TypeError, ValueError) as exc:
                    return _openai_error(400, str(exc))

                def _sse_bytes():
                    try:
                        if first_chunk is not sentinel:
                            yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                            for chunk in stream_iter:
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                    finally:
                        close_fn = getattr(stream_iter, "close", None)
                        if callable(close_fn):
                            close_fn()
                        _release_slot()

                slot_handed_off = True
                return StreamingResponse(
                    iterate_in_threadpool(_sse_bytes()),
                    media_type="text/event-stream",
                )

            try:
                result = await run_in_threadpool(handler, payload)
            except BackendBusyError as exc:
                return _openai_error(503, str(exc))
            except BackendTimeoutError as exc:
                return _openai_error(504, str(exc))
            except BackendError as exc:
                _LOG.error("Backend generation error: %s", exc)
                return _openai_error(502, "backend generation failed")
            except (TypeError, ValueError) as exc:
                return _openai_error(400, str(exc))
            return JSONResponse(content=result)
        finally:
            if not slot_handed_off:
                _release_slot()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _handle_openai_generation(request, "create_chat_completion")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _handle_openai_generation(request, "create_completion")

    return app
