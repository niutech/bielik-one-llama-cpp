from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np

from .backend import BackendBusyError, BackendError, BackendTimeoutError, ContextLimitError
from .config import EngineConfig
from .native_tokens import NativeTokenVocabulary, TokenVocabularyError

_LOG = logging.getLogger(__name__)


class LlamaServerBackend:
    """Backend backed by an external `llama-server` process (zero duplicate weight memory).

    Typed decisions (`/v1/systemone`) tokenize via `POST /tokenize` and read exact
    relative token logits via `POST /completion` with `logit_bias` + `post_sampling_probs`
    + `samplers=["temperature"]`, while `/v1/chat/completions` and `/v1/completions`
    are proxied directly to the same `llama-server` instance.
    """

    engine_name = "llama-server"

    def __init__(
        self,
        config: EngineConfig,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        config.validate()
        if not config.backend_url:
            raise ValueError("LlamaServerBackend requires config.backend_url")
        if config.mode == "legacy":
            raise BackendError("External llama-server mode supports native Bielik 3.2 only")
        self.config = config
        self.backend_url = config.backend_url.rstrip("/")
        api_key = config.backend_api_key.strip() if isinstance(config.backend_api_key, str) else ""
        self.backend_api_key: str | None = api_key or None
        self._auth_headers: dict[str, str] = (
            {"Authorization": f"Bearer {self.backend_api_key}"} if self.backend_api_key else {}
        )
        self.decision_prefix = config.decision_prefix
        self.empty_think = config.decision_prefix == "empty-think"
        self._owns_client = client is None
        pool_connections = max(config.backend_workers * 2, 16)
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(config.backend_timeout, connect=10.0),
            trust_env=False,
            headers=self._auth_headers,
            limits=httpx.Limits(
                max_connections=pool_connections,
                max_keepalive_connections=pool_connections,
            ),
        )
        self._pool = ThreadPoolExecutor(
            max_workers=config.backend_workers,
            thread_name_prefix="llama-server-read",
        )
        self.served_models: list[dict[str, Any]] = []
        raw_backend_model = config.backend_model_name if config.backend_model_name is not None else config.served_model_name
        custom_backend_model = raw_backend_model.strip() if isinstance(raw_backend_model, str) else ""
        self.configured_backend_model_name: str | None = (
            config.backend_model_name.strip()
            if isinstance(config.backend_model_name, str) and config.backend_model_name.strip()
            else None
        )
        self.model_alias: str | None = custom_backend_model or None
        self._props_bos_token: str | None = None
        self._max_ctx: int = config.n_ctx
        self.decision_token_ids: tuple[int, ...] | None = None
        self.native_vocab: NativeTokenVocabulary | None = None
        try:
            self._probe_server()
            self.bos_token = self._resolve_bos_token()
            self.native_vocab = NativeTokenVocabulary(
                self.tokenize,
                encode_batch_fn=self.tokenize_batch,
                empty_think=self.empty_think,
            )
        except TokenVocabularyError as exc:
            self.close()
            raise BackendError(str(exc)) from exc
        except Exception:
            self.close()
            raise
        self.mode = "native"

    def _probe_server(self) -> None:
        try:
            props_resp = self._client.get(f"{self.backend_url}/props", headers=self._auth_headers)
            props_resp.raise_for_status()
            props = props_resp.json()
            gen = props.get("default_generation_settings") or {}
            ctx = gen.get("n_ctx") or props.get("n_ctx")
            if isinstance(ctx, int) and ctx >= 256:
                self._max_ctx = min(self._max_ctx, ctx)
            props_bos = props.get("bos_token")
            if isinstance(props_bos, str) and props_bos:
                self._props_bos_token = props_bos
            if not self.model_alias:
                alias = props.get("model_alias")
                if isinstance(alias, str) and alias.strip():
                    self.model_alias = alias.strip()
        except httpx.TimeoutException as exc:
            self.close()
            raise BackendTimeoutError("llama-server /props timed out") from exc
        except (httpx.HTTPError, ValueError) as exc:
            self.close()
            raise BackendError(f"Failed to connect to llama-server at {self.backend_url}: {exc}") from exc

        try:
            models_resp = self._client.get(f"{self.backend_url}/v1/models", headers=self._auth_headers)
            if models_resp.is_success:
                data = models_resp.json().get("data")
                if isinstance(data, list):
                    self.served_models = data
                    if not self.model_alias and data and isinstance(data[0], dict):
                        model_id = data[0].get("id")
                        if isinstance(model_id, str) and model_id:
                            self.model_alias = model_id
        except (httpx.HTTPError, ValueError):
            pass

    def _resolve_bos_token(self) -> str:
        try:
            resp = self._client.post(
                f"{self.backend_url}/tokenize",
                headers=self._auth_headers,
                json={"content": "", "add_special": True, "with_pieces": True},
            )
            resp.raise_for_status()
            tokens = resp.json().get("tokens") or []
            if tokens:
                first = tokens[0]
                if isinstance(first, dict):
                    piece = first.get("piece")
                    if isinstance(piece, str) and piece:
                        return piece
                bos_id = int(first["id"] if isinstance(first, dict) else first)
                detok = self._client.post(
                    f"{self.backend_url}/detokenize",
                    headers=self._auth_headers,
                    json={"tokens": [bos_id]},
                )
                if detok.is_success:
                    content = detok.json().get("content")
                    if isinstance(content, str) and content:
                        return content
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        if self._props_bos_token and len(self.tokenize(self._props_bos_token)) == 1:
            return self._props_bos_token
        if len(self.tokenize("<s>")) == 1:
            return "<s>"
        return ""

    @property
    def max_ctx(self) -> int:
        return self._max_ctx

    @property
    def decision_capacity(self) -> int:
        assert self.native_vocab is not None
        return self.native_vocab.capacity

    def tokenize(self, text: str) -> list[int]:
        try:
            resp = self._client.post(
                f"{self.backend_url}/tokenize",
                headers=self._auth_headers,
                json={"content": text, "add_special": False, "parse_special": True},
            )
            resp.raise_for_status()
            tokens = resp.json()["tokens"]
            return [int(t["id"] if isinstance(t, dict) else t) for t in tokens]
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError("llama-server /tokenize timed out") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (429, 503):
                raise BackendBusyError("llama-server is busy; retry later") from exc
            _LOG.error("llama-server /tokenize returned HTTP %s: %s", exc.response.status_code, exc)
            raise BackendError("llama-server /tokenize request failed") from exc
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            _LOG.error("llama-server /tokenize failed: %s", exc)
            raise BackendError("llama-server /tokenize request failed") from exc

    def tokenize_batch(self, texts: Sequence[str]) -> list[list[int]]:
        if len(texts) <= 1:
            return [self.tokenize(text) for text in texts]
        futures = [self._pool.submit(self.tokenize, text) for text in texts]
        try:
            return [future.result() for future in futures]
        except Exception:
            for future in futures:
                future.cancel()
            raise

    def score_tokens(
        self,
        prompt_tokens: Sequence[int],
        option_token_ids: Sequence[int],
    ) -> np.ndarray:
        if not prompt_tokens:
            raise BackendError("decision prompt tokens cannot be empty")
        if not option_token_ids:
            raise ValueError("At least one option token ID is required")
        if len(prompt_tokens) + 1 > self._max_ctx:
            raise ContextLimitError(
                f"Prompt has {len(prompt_tokens)} tokens; llama-server context is {self._max_ctx}."
            )

        wanted = [int(tid) for tid in option_token_ids]
        payload = {
            "prompt": [int(t) for t in prompt_tokens],
            "n_predict": 1,
            "temperature": 1.0,
            "mirostat": 0,
            "dynatemp_range": 0.0,
            "samplers": ["temperature"],
            "n_probs": len(wanted),
            "post_sampling_probs": True,
            "cache_prompt": True,
            "logit_bias": [[tid, 250.0] for tid in wanted],
        }
        try:
            resp = self._client.post(
                f"{self.backend_url}/completion",
                headers=self._auth_headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError("llama-server /completion timed out") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (429, 503):
                raise BackendBusyError("llama-server is busy; retry later") from exc
            if status == 400:
                detail = exc.response.text.lower()
                if "context" in detail or "n_ctx" in detail:
                    raise ContextLimitError(
                        f"Prompt has {len(prompt_tokens)} tokens; llama-server context limit exceeded."
                    ) from exc
            _LOG.error("llama-server /completion returned HTTP %s: %s", status, exc)
            raise BackendError("llama-server /completion request failed") from exc
        except (httpx.HTTPError, ValueError) as exc:
            _LOG.error("llama-server /completion failed: %s", exc)
            raise BackendError("llama-server /completion request failed") from exc

        probs_list = data.get("completion_probabilities")
        if not isinstance(probs_list, list) or not probs_list:
            raise BackendError("llama-server did not return completion_probabilities")
        entry = probs_list[0]
        if not isinstance(entry, dict):
            raise BackendError("Invalid completion_probabilities entry from llama-server")

        logprobs_by_id: dict[int, float] = {}
        if isinstance(entry.get("top_probs"), list):
            for item in entry["top_probs"]:
                tid = int(item["id"])
                prob = float(item["prob"])
                if prob > 0.0 and math.isfinite(prob):
                    logprobs_by_id[tid] = math.log(prob)
        elif isinstance(entry.get("top_logprobs"), list):
            for item in entry["top_logprobs"]:
                tid = int(item["id"])
                lp = float(item["logprob"])
                if math.isfinite(lp):
                    logprobs_by_id[tid] = lp
        else:
            raise BackendError("llama-server response missing top_probs/top_logprobs")

        if not any(tid in logprobs_by_id for tid in wanted):
            raise BackendError("llama-server did not return probabilities for any requested decision token")

        floor_logprob = math.log(1e-38)
        result = np.asarray(
            [logprobs_by_id.get(tid, floor_logprob) for tid in wanted],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(result)):
            raise BackendError("llama-server returned non-finite decision logits")
        return result

    def score_tokens_batch(
        self,
        tasks: Sequence[tuple[Sequence[int], Sequence[int]]],
    ) -> list[np.ndarray]:
        if len(tasks) <= 1:
            return [self.score_tokens(prompt_tokens, option_ids) for prompt_tokens, option_ids in tasks]
        futures = [self._pool.submit(self.score_tokens, p, ids) for p, ids in tasks]
        try:
            return [future.result() for future in futures]
        except Exception:
            for future in futures:
                future.cancel()
            raise

    def check_capabilities(self) -> dict[str, Any]:
        assert self.native_vocab is not None
        pool = self.native_vocab.label_pool()
        return {
            "status": "ok",
            "backend": self.engine_name,
            "backend_url": self.backend_url,
            "mode": "native",
            "decision_prefix": self.decision_prefix,
            "bos_token": self.bos_token,
            "max_ctx": self._max_ctx,
            "backend_model_name": self.model_alias,
            "model_alias": self.model_alias,
            "choice_capacity": len(pool),
            "native_label_pool_count": len(pool),
            "semantic_tokens": dict(self.native_vocab.semantic_tokens),
            "decision_vocabulary_validated": True,
        }

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._owns_client:
            self._client.close()
