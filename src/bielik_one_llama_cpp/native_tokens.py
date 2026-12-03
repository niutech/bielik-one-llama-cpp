from __future__ import annotations

import string
import threading
from collections.abc import Callable, Sequence

from .config import NATIVE_MAX_OPTIONS


class TokenVocabularyError(RuntimeError):
    """Raised when the model tokenizer does not expose expected native decision tokens."""


class NativeTokenVocabulary:
    """Resolves and validates native Bielik 3.2 answer token IDs without extra heads."""

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]],
        *,
        encode_batch_fn: Callable[[Sequence[str]], list[list[int]]] | None = None,
        empty_think: bool = True,
        max_labels: int = NATIVE_MAX_OPTIONS,
    ) -> None:
        self._encode = encode_fn
        self._encode_batch = encode_batch_fn
        self.empty_think = empty_think
        self.max_labels = max_labels
        self.plain_suffix = "<|im_start|>assistant\n"
        self.suffix = self.plain_suffix + ("<think></think>" if empty_think else "")
        self._plain_suffix_ids = list(encode_fn(self.plain_suffix))
        self._suffix_ids = (
            list(encode_fn(self.suffix)) if self.empty_think else list(self._plain_suffix_ids)
        )
        self._nl_ids = list(encode_fn("\n"))
        self._label_tokens: dict[str, int] = {}
        self._label_pool: list[str] | None = None
        self._pool_lock = threading.Lock()
        self.semantic_tokens: dict[str, int] = {}
        self._validate_core()

    def _encode_many(self, texts: Sequence[str]) -> list[list[int]]:
        if not texts:
            return []
        if self._encode_batch is not None:
            return [list(toks) for toks in self._encode_batch(texts)]
        return [list(self._encode(text)) for text in texts]

    def _probe_symbols(
        self,
        symbols: Sequence[str],
        *,
        context_tail: str,
    ) -> dict[str, int | None]:
        """Validate candidate symbols as single tokens after newline, inline, and assistant suffix."""
        if not symbols:
            return {}
        nl_len = len(self._nl_ids)
        alone_encoded = self._encode_many(["\n" + sym for sym in symbols])
        candidates: list[tuple[str, int]] = []
        results: dict[str, int | None] = {sym: None for sym in symbols}
        for sym, alone in zip(symbols, alone_encoded, strict=True):
            if len(alone) == nl_len + 1:
                candidates.append((sym, int(alone[-1])))
        if not candidates:
            return results

        inline_encoded = self._encode_many(["\n" + sym + context_tail for sym, _ in candidates])
        suffix_candidates: list[tuple[str, int]] = []
        for (sym, token_id), inline in zip(candidates, inline_encoded, strict=True):
            if len(inline) > nl_len and inline[nl_len] == token_id:
                suffix_candidates.append((sym, token_id))
        if not suffix_candidates:
            return results

        suffix_encoded = self._encode_many([self.suffix + sym for sym, _ in suffix_candidates])
        plain_fallback: list[tuple[str, int]] = []
        for (sym, token_id), encoded in zip(suffix_candidates, suffix_encoded, strict=True):
            if encoded == self._suffix_ids + [token_id]:
                results[sym] = token_id
            elif self.empty_think:
                plain_fallback.append((sym, token_id))

        # SentencePiece in llama.cpp treats </think> as a special token and inserts a dummy
        # space prefix before the following character during string tokenization, even though
        # Bielik 3.2 predicts the bare token (same as after <|im_start|>assistant\n) at runtime.
        if plain_fallback:
            plain_encoded = self._encode_many([self.plain_suffix + sym for sym, _ in plain_fallback])
            for (sym, token_id), encoded in zip(plain_fallback, plain_encoded, strict=True):
                if encoded == self._plain_suffix_ids + [token_id]:
                    results[sym] = token_id
        return results

    def _validate_core(self) -> None:
        # Validate A..Z (first 26 choice labels) eagerly.
        upper_results = self._probe_symbols(list(string.ascii_uppercase), context_tail=". x: y")
        for letter in string.ascii_uppercase:
            token_id = upper_results[letter]
            if token_id is None:
                raise TokenVocabularyError(
                    f"Tokenizer does not expose bare letter {letter!r} as a single answer token"
                )
            self._label_tokens[letter] = token_id

        # Validate semantic answer tokens: no, yes, and digits 0..9.
        semantic_symbols = ("no", "yes", *(str(i) for i in range(10)))
        semantic_results = self._probe_symbols(semantic_symbols, context_tail=": x")
        semantic: dict[str, int] = {}
        for symbol in semantic_symbols:
            token_id = semantic_results[symbol]
            if token_id is None:
                raise TokenVocabularyError(
                    f"Tokenizer does not expose semantic symbol {symbol!r} as a single answer token"
                )
            semantic[symbol] = token_id

        if len(set(semantic.values())) != 12:
            raise TokenVocabularyError("Semantic answer tokens (no, yes, 0-9) are not unique")
        self.semantic_tokens = semantic

    def label_pool(self) -> list[str]:
        """Discover up to max_labels single-token symbols in upstream order: A..Z, a..z, AA..ZZ."""
        if self._label_pool is not None:
            return list(self._label_pool)

        with self._pool_lock:
            if self._label_pool is not None:
                return list(self._label_pool)

            pool: list[str] = list(string.ascii_uppercase)
            seen_ids: set[int] = {self._label_tokens[c] for c in pool}

            if len(pool) < self.max_labels:
                lower_results = self._probe_symbols(list(string.ascii_lowercase), context_tail=". x: y")
                for c in string.ascii_lowercase:
                    token_id = lower_results[c]
                    if token_id is not None and token_id not in seen_ids:
                        self._label_tokens[c] = token_id
                        seen_ids.add(token_id)
                        pool.append(c)
                        if len(pool) >= self.max_labels:
                            break

            if len(pool) < self.max_labels:
                all_pairs = [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
                for start in range(0, len(all_pairs), 64):
                    chunk = all_pairs[start : start + 64]
                    pair_results = self._probe_symbols(chunk, context_tail=". x: y")
                    for pair in chunk:
                        token_id = pair_results[pair]
                        if token_id is not None and token_id not in seen_ids:
                            self._label_tokens[pair] = token_id
                            seen_ids.add(token_id)
                            pool.append(pair)
                            if len(pool) >= self.max_labels:
                                break
                    if len(pool) >= self.max_labels:
                        break

            self._label_pool = pool
            return list(pool)

    @property
    def capacity(self) -> int:
        return min(self.max_labels, len(self.label_pool()))

    def label_names(self, count: int) -> list[str]:
        if count < 1 or count > self.max_labels:
            raise ValueError(f"Native label readout supports 1..{self.max_labels} options")
        if count <= 26:
            return [chr(65 + i) for i in range(count)]
        pool = self.label_pool()
        if len(pool) < count:
            raise ValueError(f"Tokenizer exposes {len(pool)} single-token labels; requested {count}")
        return pool[:count]

    def choice_token_ids(self, count: int) -> list[int]:
        return [self._label_tokens[label] for label in self.label_names(count)]

    def semantic_token_ids(self, keys: Sequence[str]) -> list[int]:
        return [self.semantic_tokens[key] for key in keys]
