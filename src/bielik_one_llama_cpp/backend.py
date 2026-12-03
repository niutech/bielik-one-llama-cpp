from __future__ import annotations

import inspect
import re
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from .config import DECISION_TOKEN_BASE_ID, DECISION_TOKEN_COUNT, EngineConfig
from .native_tokens import NativeTokenVocabulary, TokenVocabularyError


class BackendError(RuntimeError):
    pass


class ContextLimitError(BackendError):
    pass


class BackendBusyError(BackendError):
    pass


class BackendTimeoutError(BackendError):
    pass


_ALLOWED_CHAT_PARAMS: frozenset[str] = frozenset({
    "messages",
    "model",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "stream",
    "stop",
    "seed",
    "max_tokens",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "tfs_z",
    "mirostat_mode",
    "mirostat_tau",
    "mirostat_eta",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "response_format",
    "tools",
    "tool_choice",
    "user",
})

_ALLOWED_COMPLETION_PARAMS: frozenset[str] = frozenset({
    "prompt",
    "suffix",
    "model",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "stream",
    "stop",
    "seed",
    "max_tokens",
    "echo",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "tfs_z",
    "mirostat_mode",
    "mirostat_tau",
    "mirostat_eta",
    "logit_bias",
    "logprobs",
    "user",
})


def _longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


class LlamaCppBackend:
    """In-process backend sharing one loaded llama-cpp-python Llama instance across
    both `/v1/systemone` typed decisions and `/v1/chat/completions` generation.
    """

    engine_name = "llama-cpp-python"

    def __init__(self, config: EngineConfig):
        config.validate()
        if not config.model_path:
            raise ValueError("LlamaCppBackend requires config.model_path")
        try:
            import llama_cpp
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover - exercised only on runtime host
            raise RuntimeError(
                "llama-cpp-python is missing. Install with 'bielik-one-llama-cpp[local]' "
                "(or build llama-cpp-python matching your CPU/GPU), or use --backend-url "
                "with an external llama-server."
            ) from exc

        self.config = config
        self._llama_cpp = llama_cpp
        if not callable(getattr(llama_cpp, "llama_get_logits_ith", None)):
            raise RuntimeError(
                "This llama-cpp-python build does not expose llama_get_logits_ith; "
                "install version 0.3.16 or newer."
            )
        # Non-reentrant Lock (not RLock) so streaming generators iterated across
        # AnyIO worker threads can always release the lock safely.
        self._lock = threading.Lock()
        llama_kwargs: dict[str, Any] = {
            "model_path": config.model_path,
            "n_ctx": config.n_ctx,
            "n_gpu_layers": config.n_gpu_layers,
            "n_threads": config.n_threads,
            "n_batch": config.n_batch,
            "n_ubatch": config.n_ubatch,
            "use_mmap": config.use_mmap,
            "use_mlock": config.use_mlock,
            "vocab_only": config.vocab_only,
            "logits_all": False,
            "verbose": config.verbose,
        }
        if config.chat_format:
            llama_kwargs["chat_format"] = config.chat_format
        self.llm = Llama(**llama_kwargs)
        self._cached_tokens: tuple[int, ...] | None = None
        self.decision_prefix = config.decision_prefix
        self.empty_think = config.decision_prefix == "empty-think"
        self.bos_token = self._resolve_bos_token()
        self.decision_token_ids: tuple[int, ...] | None = None
        self.decision_token_id_range_matches_hf: bool = False
        self.native_vocab: NativeTokenVocabulary | None = None
        self.mode = self._init_mode(config.mode)

    def _acquire_lock(self) -> None:
        if not self._lock.acquire(timeout=self.config.backend_timeout):
            raise BackendBusyError("llama-cpp-python backend is busy; retry later")

    def _clear_kv_cache(self) -> None:
        self._cached_tokens = None
        try:
            self.llm.reset()
        except Exception:
            pass
        context = getattr(self.llm, "_ctx", None)
        if context is None:
            return
        for method_name, args in (
            ("kv_cache_clear", ()),
            ("kv_cache_seq_rm", (-1, 0, -1)),
            ("memory_seq_rm", (-1, 0, -1)),
        ):
            fn = getattr(context, method_name, None)
            if callable(fn):
                try:
                    fn(*args)
                except Exception:
                    pass
                break

    def _resolve_bos_token(self) -> str:
        token_bos = getattr(self.llm, "token_bos", None)
        if callable(token_bos):
            try:
                bos_id = int(token_bos())
                if bos_id >= 0:
                    piece = self.llm.detokenize([bos_id], special=True)
                    decoded = (
                        piece.decode("utf-8", errors="ignore")
                        if isinstance(piece, (bytes, bytearray))
                        else str(piece)
                    )
                    if decoded:
                        return decoded
            except Exception:
                pass
        encoded = self.tokenize("<s>")
        if len(encoded) == 1:
            return "<s>"
        return ""

    def _init_mode(self, requested_mode: str) -> str:
        if requested_mode == "legacy":
            self.decision_token_ids = self._resolve_legacy_decision_tokens()
            return "legacy"

        if requested_mode == "auto":
            # Detect legacy Bielik-One GGUF checkpoints by probing <|systemone_decision_0000|>.
            probe0 = self.tokenize("<|systemone_decision_0000|>")
            if len(probe0) == 1 and self.llm.detokenize(probe0, special=True) == b"<|systemone_decision_0000|>":
                self.decision_token_ids = self._resolve_legacy_decision_tokens()
                return "legacy"

        try:
            self.native_vocab = NativeTokenVocabulary(
                self.tokenize,
                empty_think=self.empty_think,
            )
        except TokenVocabularyError as exc:
            raise BackendError(str(exc)) from exc
        return "native"

    def _resolve_legacy_decision_tokens(self) -> tuple[int, ...]:
        tokens: dict[int, int] = {}
        for token_id in range(self.llm.n_vocab()):
            piece = self.llm.detokenize([token_id], special=True)
            match = re.fullmatch(rb"<\|systemone_decision_(\d{4})\|>", piece)
            if match is None:
                continue
            index = int(match.group(1))
            if index in tokens:
                raise BackendError("Decision-token vocabulary is not one-to-one in this GGUF file")
            tokens[index] = token_id

        if len(tokens) < 2:
            raise BackendError(
                "GGUF must expose at least two native decision tokens starting at "
                "'<|systemone_decision_0000|>'. Use a GGUF converted from the exact "
                "merged HF repository, including its added tokens."
            )

        ids: list[int] = []
        for index in range(max(tokens) + 1):
            marker = f"<|systemone_decision_{index:04d}|>".encode("utf-8")
            if index not in tokens:
                raise BackendError(f"GGUF decision-token vocabulary has a gap at {marker.decode()!r}")
            encoded = self.llm.tokenize(marker, add_bos=False, special=True)
            if encoded != [tokens[index]]:
                raise BackendError(
                    f"GGUF tokenizer does not expose native decision token {marker.decode()!r} as one token. "
                    "Use a GGUF converted from the exact merged HF repository, including its added tokens."
                )
            ids.append(int(encoded[0]))

        if len(set(ids)) != len(ids):
            raise BackendError("Decision-token vocabulary is not one-to-one in this GGUF file")
        expected = list(range(DECISION_TOKEN_BASE_ID, DECISION_TOKEN_BASE_ID + DECISION_TOKEN_COUNT))
        self.decision_token_id_range_matches_hf = ids == expected
        return tuple(ids)

    @property
    def max_ctx(self) -> int:
        return self.config.n_ctx

    @property
    def decision_capacity(self) -> int:
        if self.mode == "native":
            assert self.native_vocab is not None
            return self.native_vocab.capacity
        assert self.decision_token_ids is not None
        return len(self.decision_token_ids)

    def tokenize(self, text: str) -> list[int]:
        return list(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def _rewind_to_prefix(self, prefix_length: int) -> bool:
        """Drop the previous question suffix while retaining prefix KV tensors."""
        context = getattr(self.llm, "_ctx", None)
        remove_suffix = getattr(context, "kv_cache_seq_rm", None) or getattr(context, "memory_seq_rm", None)
        if not callable(remove_suffix) or not hasattr(self.llm, "n_tokens"):
            return False
        try:
            removed = remove_suffix(-1, prefix_length, -1)
            if removed is False:
                return False
            self.llm.n_tokens = prefix_length
            return True
        except Exception:
            return False

    def score_tokens(
        self,
        prompt_tokens: Sequence[int],
        option_token_ids: Sequence[int],
    ) -> np.ndarray:
        if not prompt_tokens:
            raise BackendError("decision prompt tokens cannot be empty")
        if not option_token_ids:
            raise ValueError("At least one option token ID is required")
        # Native Bielik 3.2 requires room for one answer token inside n_ctx.
        required = len(prompt_tokens) + (1 if self.mode == "native" else 0)
        if required > self.config.n_ctx:
            raise ContextLimitError(
                f"Prompt has {len(prompt_tokens)} tokens; configured context is {self.config.n_ctx}."
            )

        self._acquire_lock()
        try:
            try:
                cached = self._cached_tokens or ()
                common = _longest_common_prefix(cached, prompt_tokens)
                # Ensure at least one token is evaluated so llama_get_logits_ith(-1) is populated.
                common = min(common, len(prompt_tokens) - 1)
                if common > 0 and self._rewind_to_prefix(common):
                    self.llm.eval(list(prompt_tokens[common:]))
                else:
                    self.llm.reset()
                    self.llm.eval(list(prompt_tokens))
                self._cached_tokens = tuple(prompt_tokens)

                logits_ptr = self._llama_cpp.llama_get_logits_ith(self.llm.ctx, -1)
                if logits_ptr is None or not bool(logits_ptr):
                    raise BackendError("llama.cpp did not return logits for the final prompt token")
                n_vocab = int(self.llm.n_vocab())
                token_ids = [int(tid) for tid in option_token_ids]
                if max(token_ids) >= n_vocab or min(token_ids) < 0:
                    raise BackendError(
                        f"GGUF output vocabulary ({n_vocab}) does not contain decision token id {max(token_ids)}"
                    )
                result = np.fromiter(
                    (logits_ptr[tid] for tid in token_ids),
                    dtype=np.float64,
                    count=len(token_ids),
                )
            except Exception:
                self._clear_kv_cache()
                raise
        finally:
            self._lock.release()

        if result.shape != (len(option_token_ids),) or not np.all(np.isfinite(result)):
            raise BackendError("Backend returned invalid decision logits")
        return result

    def score_tokens_batch(
        self,
        tasks: Sequence[tuple[Sequence[int], Sequence[int]]],
    ) -> list[np.ndarray]:
        return [self.score_tokens(prompt_tokens, option_ids) for prompt_tokens, option_ids in tasks]

    def score_options(
        self,
        prompt: str,
        option_indices: Sequence[int],
        *,
        shared_prefix: str | None = None,
    ) -> np.ndarray:
        """Legacy Bielik-One v3.1 scoring entry point preserved for compatibility."""
        if self.decision_token_ids is None:
            raise BackendError("score_options by index requires legacy decision tokens")
        if not option_indices:
            raise ValueError("At least one option index is required")
        if min(option_indices) < 0 or max(option_indices) >= len(self.decision_token_ids):
            raise ValueError("Option index exceeds the Bielik-One decision vocabulary")
        prompt_tokens = self.tokenize(prompt)
        if shared_prefix is not None and len(prompt_tokens) <= len(self.tokenize(shared_prefix)):
            # Preserve strict check against empty suffix.
            if len(prompt_tokens) == len(self.tokenize(shared_prefix)):
                raise BackendError("decision prompt suffix is empty")
        token_ids = [self.decision_token_ids[i] for i in option_indices]
        return self.score_tokens(prompt_tokens, token_ids)

    def _filter_kwargs(
        self,
        fn: Any,
        payload: dict[str, Any],
        *,
        allowed_keys: frozenset[str],
    ) -> dict[str, Any]:
        filtered = {k: v for k, v in payload.items() if k in allowed_keys}
        sig = inspect.signature(fn)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            fn_params = set(sig.parameters.keys())
            filtered = {k: v for k, v in filtered.items() if k in fn_params}
        if "max_tokens" in filtered and filtered["max_tokens"] is not None:
            max_tokens = filtered["max_tokens"]
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
                raise ValueError("max_tokens must be a positive integer")
            filtered["max_tokens"] = min(max_tokens, self.config.n_ctx)
        return filtered

    def create_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any] | Iterator[dict[str, Any]]:
        if self.config.vocab_only:
            raise BackendError("Model was loaded with vocab_only=True")
        kwargs = self._filter_kwargs(
            self.llm.create_chat_completion,
            payload,
            allowed_keys=_ALLOWED_CHAT_PARAMS,
        )
        stream = bool(kwargs.get("stream", False))
        if not stream:
            self._acquire_lock()
            try:
                self._clear_kv_cache()
                return self.llm.create_chat_completion(**kwargs)
            finally:
                self._clear_kv_cache()
                self._lock.release()

        def _stream_gen() -> Iterator[dict[str, Any]]:
            self._acquire_lock()
            try:
                self._clear_kv_cache()
                yield from self.llm.create_chat_completion(**kwargs)
            finally:
                self._clear_kv_cache()
                self._lock.release()

        return _stream_gen()

    def create_completion(self, payload: dict[str, Any]) -> dict[str, Any] | Iterator[dict[str, Any]]:
        if self.config.vocab_only:
            raise BackendError("Model was loaded with vocab_only=True")
        kwargs = self._filter_kwargs(
            self.llm.create_completion,
            payload,
            allowed_keys=_ALLOWED_COMPLETION_PARAMS,
        )
        stream = bool(kwargs.get("stream", False))
        if not stream:
            self._acquire_lock()
            try:
                self._clear_kv_cache()
                return self.llm.create_completion(**kwargs)
            finally:
                self._clear_kv_cache()
                self._lock.release()

        def _stream_gen() -> Iterator[dict[str, Any]]:
            self._acquire_lock()
            try:
                self._clear_kv_cache()
                yield from self.llm.create_completion(**kwargs)
            finally:
                self._clear_kv_cache()
                self._lock.release()

        return _stream_gen()

    def check_capabilities(self) -> dict[str, Any]:
        if self.mode == "native":
            assert self.native_vocab is not None
            pool = self.native_vocab.label_pool()
            return {
                "status": "ok",
                "backend": self.engine_name,
                "mode": "native",
                "decision_prefix": self.decision_prefix,
                "bos_token": self.bos_token,
                "choice_capacity": len(pool),
                "native_label_pool_count": len(pool),
                "semantic_tokens": dict(self.native_vocab.semantic_tokens),
                "decision_vocabulary_validated": True,
            }
        assert self.decision_token_ids is not None
        return {
            "status": "ok",
            "backend": self.engine_name,
            "mode": "legacy",
            "decision_tokens": len(self.decision_token_ids),
            "decision_vocabulary_validated": True,
            "token_ids_consecutive": list(self.decision_token_ids) == list(range(
                self.decision_token_ids[0],
                self.decision_token_ids[0] + len(self.decision_token_ids),
            )),
            "legacy_11b_token_id_range_matches": self.decision_token_id_range_matches_hf,
            "hf_token_id_range_matches": self.decision_token_id_range_matches_hf,
            "first_token_id": self.decision_token_ids[0],
            "last_token_id": self.decision_token_ids[-1],
        }

    def close(self) -> None:
        close_fn = getattr(self.llm, "close", None)
        if callable(close_fn):
            close_fn()
