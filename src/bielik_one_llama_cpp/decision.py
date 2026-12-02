from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np

from .backend import ContextLimitError
from .calibration import at_temperature, load_temperatures, sigmoid, softmax
from .config import (
    DECISION_TOKEN_COUNT,
    DEFAULT_READ_TWICE_MAX_INPUT_TOKENS,
    DEFAULT_SERVED_MODEL_NAME,
    NATIVE_MAX_OPTIONS,
)
from .model_profiles import resolve_auto_calibration
from .prompts import (
    PER_OPTION_DECISION,
    as_text,
    render_decision_prompt_parts,
    render_native_prompt,
    span_text,
)


class LogitBackend(Protocol):
    def score_options(
        self,
        prompt: str,
        option_indices: Sequence[int],
        *,
        shared_prefix: str | None = None,
    ) -> np.ndarray: ...


class InvalidDecisionRequest(ValueError):
    pass


@dataclass(slots=True)
class DecisionOptions:
    max_questions: int = 64
    max_options: int = DECISION_TOKEN_COUNT
    max_state_chars: int = 400_000
    max_question_chars: int = 400_000
    max_decision_reads: int = 1024
    max_per_option_prompt_chars: int = 2_000_000
    max_total_prompt_chars: int = 8_000_000
    max_permutations: int = 16


def _reject_lone_surrogates(value: Any, path: str = "value") -> None:
    stack: list[tuple[Any, str]] = [(value, path)]
    while stack:
        item, where = stack.pop()
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError as exc:
                safe_where = where.encode("utf-8", "backslashreplace").decode("utf-8")
                raise InvalidDecisionRequest(f"{safe_where} contains invalid Unicode") from exc
        elif isinstance(item, Mapping):
            for key, child in item.items():
                stack.append((key, where))
                stack.append((child, f"{where}.{key}"))
        elif isinstance(item, (list, tuple)):
            for idx, child in enumerate(item):
                stack.append((child, f"{where}[{idx}]"))


def _option_orders_upstream(option_count: int, requested: int, seed: int) -> list[tuple[int, ...]]:
    """Deterministic option ordering matching speakleash/bielik-one:
    k=1 -> identity, k=2 -> [identity, reversed], k>2 -> identity + shuffled unique orders.
    """
    identity = tuple(range(option_count))
    if requested <= 1 or option_count < 2:
        return [identity]
    if requested == 2:
        return [identity, tuple(reversed(identity))]

    possible = 1
    for factor in range(2, option_count + 1):
        possible *= factor
        if possible >= requested:
            break
    target = min(requested, possible)

    if possible <= target:
        others = [perm for perm in itertools.permutations(identity) if perm != identity]
        return [identity, *others[: target - 1]]

    rng = random.Random(seed)
    seen = {identity}
    orders = [identity]
    while len(orders) < target:
        candidate = list(identity)
        rng.shuffle(candidate)
        item = tuple(candidate)
        if item not in seen:
            seen.add(item)
            orders.append(item)
    return orders


class DecisionEngine:
    def __init__(
        self,
        backend: Any,
        *,
        calibration: bool = True,
        calibration_path: str | None = None,
        limits: DecisionOptions | None = None,
        model_id: str | None = None,
        aliases: Sequence[str] | None = None,
    ) -> None:
        self.backend = backend
        self.is_native = (
            getattr(backend, "mode", None) == "native"
            or getattr(backend, "native_vocab", None) is not None
        )
        backend_model_path = getattr(getattr(backend, "config", None), "model_path", None)
        mode_hint = "native" if self.is_native else "auto"

        if calibration and calibration_path is None and backend_model_path:
            selection = resolve_auto_calibration(
                backend_model_path,
                mode=mode_hint,
                decision_prefix=getattr(backend, "decision_prefix", None),
            )
            calibration = selection.enabled
            calibration_path = selection.path
        elif calibration and calibration_path is None and self.is_native:
            # Native mode never falls back to hardcoded legacy v3.1 temperatures.
            calibration = False

        self.calibration_enabled = calibration
        self.calibration_path = calibration_path
        self.temperatures = (
            load_temperatures(calibration_path, strict=self.is_native and calibration_path is not None)
            if calibration
            else {"choice": 1.0, "binary": 1.0, "score": 1.0, "labels": 1.0}
        )

        default_limits = limits or DecisionOptions(
            max_options=NATIVE_MAX_OPTIONS if self.is_native else DECISION_TOKEN_COUNT
        )
        self.limits = default_limits
        if self.is_native:
            # Keep native label_pool() lazy at startup; exact capacity > 26 is checked on demand.
            self.limits = replace(
                self.limits,
                max_options=min(self.limits.max_options, NATIVE_MAX_OPTIONS),
            )
        else:
            decision_token_ids = getattr(backend, "decision_token_ids", None)
            if decision_token_ids is not None:
                self.limits = replace(
                    self.limits,
                    max_options=min(self.limits.max_options, len(decision_token_ids)),
                )

        default_model = (
            model_id
            or getattr(backend, "model_alias", None)
            or (DEFAULT_SERVED_MODEL_NAME if self.is_native else "decision")
        )
        self.model_id = default_model
        if aliases is not None:
            self.aliases = set(aliases)
        else:
            discovered: set[str] = {default_model, "decision", DEFAULT_SERVED_MODEL_NAME, "base"}
            backend_alias = getattr(backend, "model_alias", None)
            if isinstance(backend_alias, str) and backend_alias.strip():
                discovered.add(backend_alias.strip())
            served_models = getattr(backend, "served_models", None)
            if isinstance(served_models, Sequence):
                for entry in served_models:
                    if isinstance(entry, Mapping):
                        entry_id = entry.get("id")
                        if isinstance(entry_id, str) and entry_id.strip():
                            discovered.add(entry_id.strip())
            self.aliases = discovered

    def _temperature(self, question_type: str, override: Any) -> float:
        key = "binary" if question_type == "noul" else question_type
        if override is None:
            return self.temperatures[key]
        if isinstance(override, Mapping):
            if question_type in override:
                value = override[question_type]
            elif key in override:
                value = override[key]
            else:
                value = 1.0
        else:
            value = override
        if isinstance(value, bool):
            raise InvalidDecisionRequest("temperature must be a positive number or a map by type")
        try:
            temperature = float(value)
        except (TypeError, ValueError) as exc:
            raise InvalidDecisionRequest("temperature must be a positive number or a map by type") from exc
        if not math.isfinite(temperature) or temperature <= 0:
            raise InvalidDecisionRequest("temperature values must be finite and greater than zero")
        return temperature

    @staticmethod
    def _items(criteria: Any, *, question_type: str, is_native: bool = False) -> list[tuple[str, Any]]:
        if question_type == "score":
            if not isinstance(criteria, list):
                raise InvalidDecisionRequest("score criteria must be an ordered array")
            for level in criteria:
                if not isinstance(level, (str, Mapping, list)):
                    raise InvalidDecisionRequest("score level must be a string, object, or array")
            return [(str(index), value) for index, value in enumerate(criteria)]
        if question_type == "noul" and criteria is None:
            return [("no", "No"), ("yes", "Yes")] if is_native else [("true", "Yes"), ("false", "No")]
        if not isinstance(criteria, Mapping):
            raise InvalidDecisionRequest(f"{question_type} criteria must be an object")
        items = [(str(key), value) for key, value in criteria.items()]
        if question_type == "noul":
            if not items:
                return [("no", ""), ("yes", "")] if is_native else []
            lowered = [key.lower() for key, _ in items]
            if len(set(lowered)) != len(lowered):
                raise InvalidDecisionRequest("option keys must be unique (case-insensitive)")
            by_key = {key.lower(): (key.lower(), value) for key, value in items}
            if is_native:
                if set(by_key) == {"true", "false"}:
                    return [("no", by_key["false"][1]), ("yes", by_key["true"][1])]
                if set(by_key) == {"no", "yes"}:
                    return [("no", by_key["no"][1]), ("yes", by_key["yes"][1])]
            else:
                if set(by_key) == {"true", "false"}:
                    return [by_key["true"], by_key["false"]]
        return items

    @staticmethod
    def _validate_options(
        options: list[tuple[str, Any]],
        question_type: str,
        max_options: int,
        *,
        is_native: bool = False,
    ) -> None:
        if question_type == "score":
            min_count = 2
            type_max = min(max_options, 10) if is_native else max_options
        elif question_type == "noul":
            min_count, type_max = 2, 2
        elif is_native and question_type == "labels":
            # Native labels expand to independent noul reads, so they are not capped by choice capacity.
            min_count, type_max = 2, 1024
        elif is_native:
            min_count, type_max = 2, max_options
        else:
            min_count, type_max = 1, max_options

        if not min_count <= len(options) <= type_max:
            raise InvalidDecisionRequest(
                f"{question_type} expects between {min_count} and {type_max} options"
            )
        keys = [key for key, _ in options]
        if any(not key.strip() or "\n" in key or "\r" in key for key in keys):
            raise InvalidDecisionRequest("option keys must be non-empty single-line strings")
        if len({key.casefold() for key in keys}) != len(keys):
            raise InvalidDecisionRequest("option keys must be unique (case-insensitive)")
        if question_type == "noul":
            allowed = {"no", "yes"} if is_native else {"true", "false"}
            if {k.lower() for k in keys} != allowed:
                raise InvalidDecisionRequest("noul criteria keys must be exactly 'true' and 'false'")

    @staticmethod
    def _effective_order_count(option_count: int, requested: int) -> int:
        possible = 1
        for factor in range(2, option_count + 1):
            possible *= factor
            if possible >= requested:
                return requested
        return min(requested, possible)

    @classmethod
    def _permutation_orders(
        cls,
        option_count: int,
        requested: int,
        *,
        seed_material: str,
    ) -> list[tuple[int, ...]]:
        """Build reproducible, unique option orders; the original order is first."""
        target = cls._effective_order_count(option_count, requested)
        identity = tuple(range(option_count))
        if target <= 1:
            return [identity]
        seed = int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        seen = {identity}
        orders = [identity]
        max_attempts = max(100, target * 100)
        attempts = 0
        while len(orders) < target and attempts < max_attempts:
            candidate = list(range(option_count))
            rng.shuffle(candidate)
            item = tuple(candidate)
            if item not in seen:
                seen.add(item)
                orders.append(item)
            attempts += 1
        if len(orders) < target:
            for item in itertools.permutations(range(option_count)):
                if item not in seen:
                    seen.add(item)
                    orders.append(item)
                    if len(orders) == target:
                        break
        return orders

    @staticmethod
    def _align_probabilities(
        probabilities: np.ndarray,
        order: Sequence[int],
        option_count: int,
    ) -> np.ndarray:
        aligned = np.empty(option_count, dtype=np.float64)
        for displayed_index, original_index in enumerate(order):
            aligned[original_index] = probabilities[displayed_index]
        return aligned

    @staticmethod
    def _confidence_choice(probabilities: np.ndarray) -> float:
        count = len(probabilities)
        if count <= 1:
            return 1.0
        value = (float(np.max(probabilities)) - 1.0 / count) / (1.0 - 1.0 / count)
        return float(max(0.0, min(1.0, value)))

    @staticmethod
    def _confidence_score(probabilities: np.ndarray) -> float:
        count = len(probabilities)
        if count <= 1:
            return 1.0
        mode = int(np.argmax(probabilities))
        distances = np.abs(np.arange(count, dtype=np.float64) - mode)
        distance = float(np.dot(probabilities, distances))
        midpoint = (count - 1) / 2.0
        uniform_distance = float(np.mean(np.abs(np.arange(count, dtype=np.float64) - midpoint)))
        if uniform_distance <= 0:
            return 1.0
        return float(max(0.0, min(1.0, 1.0 - distance / uniform_distance)))

    def _validate_request_flags(
        self,
        request: Mapping[str, Any],
        limits: DecisionOptions,
    ) -> tuple[int, bool, bool, int | None, int, bool]:
        permutations = request.get("permutations", 1)
        if isinstance(permutations, bool) or not isinstance(permutations, int):
            raise InvalidDecisionRequest("permutations must be an integer between 1 and 16")
        if not 1 <= permutations <= limits.max_permutations:
            raise InvalidDecisionRequest(f"permutations must be between 1 and {limits.max_permutations}")

        read_twice = request.get("read_twice", True if self.is_native else False)
        questions_before_state = request.get("questions_before_state", False)
        prompt_details = request.get("prompt_details", False)
        if not isinstance(read_twice, bool):
            raise InvalidDecisionRequest("read_twice must be a boolean")
        if not isinstance(questions_before_state, bool):
            raise InvalidDecisionRequest("questions_before_state must be a boolean")
        if not isinstance(prompt_details, bool):
            raise InvalidDecisionRequest("prompt_details must be a boolean")

        if "read_twice_max_input_tokens" in request:
            rt_max = request["read_twice_max_input_tokens"]
            if rt_max is not None and (isinstance(rt_max, bool) or not isinstance(rt_max, int) or rt_max < 0):
                raise InvalidDecisionRequest("read_twice_max_input_tokens must be a non-negative integer or null")
        else:
            rt_max = DEFAULT_READ_TWICE_MAX_INPUT_TOKENS

        seed = request.get("seed", 0)
        if seed is None:
            seed = 0
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InvalidDecisionRequest("seed must be an integer or null")

        if request.get("facts", False):
            raise InvalidDecisionRequest("facts preprocessing is not supported in this backend")

        return permutations, read_twice, questions_before_state, rt_max, seed, prompt_details

    # ------------------------------------------------------------------ Native Bielik 3.2 path

    def _native_option_token_ids(
        self,
        question_type: str,
        displayed_options: Sequence[tuple[str, Any]],
    ) -> tuple[list[str] | None, list[int]]:
        vocab = self.backend.native_vocab
        if question_type == "choice":
            labels = vocab.label_names(len(displayed_options))
            return labels, vocab.choice_token_ids(len(displayed_options))
        keys = [key for key, _ in displayed_options]
        return None, vocab.semantic_token_ids(keys)

    def _decide_native(
        self,
        request: Mapping[str, Any],
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        permutations: int,
        read_twice: bool,
        questions_before_state: bool,
        read_twice_max_input_tokens: int | None,
        seed: int,
        prompt_details: bool,
    ) -> dict[str, Any]:
        # Validate and prepare all questions before doing any model work.
        prepared_questions: list[dict[str, Any]] = []
        preview_items: list[dict[str, Any]] = []
        estimated_reads = 0
        repeated_chars = 0
        total_prompt_chars = 0
        state_chars = len(as_text(state))

        for name_raw, question in questions.items():
            name = str(name_raw)
            question_type = str(question.get("type", "")).lower()
            if question_type not in {"choice", "noul", "score", "labels"}:
                raise InvalidDecisionRequest(f"Question {name!r}: unsupported type {question_type!r}")
            if question_type != "labels" and "mode" in question:
                raise InvalidDecisionRequest("mode is accepted only for labels questions")
            if question_type == "labels":
                mode = question.get("mode", "per_option")
                if mode == "head":
                    raise InvalidDecisionRequest(
                        "labels mode 'head' is not supported in native Bielik 3.2 mode; use 'per_option'"
                    )
                if mode != "per_option":
                    raise InvalidDecisionRequest("labels mode must be 'per_option'")
                raw_threshold = question.get("threshold", 0.5)
                if isinstance(raw_threshold, bool):
                    raise InvalidDecisionRequest("labels threshold must be a number between 0 and 1")
                try:
                    threshold = float(raw_threshold)
                except (TypeError, ValueError) as exc:
                    raise InvalidDecisionRequest("labels threshold must be a number between 0 and 1") from exc
                if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                    raise InvalidDecisionRequest("labels threshold must be between 0 and 1")
            else:
                threshold = 0.5

            instructions = question.get("instructions", "")
            if instructions is None:
                instructions = ""
            options = self._items(question.get("criteria"), question_type=question_type, is_native=True)
            effective_max_options = self.limits.max_options
            if question_type == "choice" and len(options) > 26:
                capacity = int(getattr(self.backend, "decision_capacity", NATIVE_MAX_OPTIONS))
                effective_max_options = min(effective_max_options, capacity)
            self._validate_options(options, question_type, effective_max_options, is_native=True)

            if question_type == "labels":
                binary_orders = _option_orders_upstream(2, permutations, seed)
                estimated_reads += len(options) * len(binary_orders)
                listing_chars = sum(len(k) + len(as_text(v)) + 4 for k, v in options)
                question_prompt_chars = len(options) * len(binary_orders) * (
                    state_chars * (2 if read_twice else 1) + len(as_text(instructions)) + listing_chars + 120
                )
                repeated_chars += question_prompt_chars
                total_prompt_chars += question_prompt_chars
                if estimated_reads > self.limits.max_decision_reads:
                    raise InvalidDecisionRequest("request exceeds maximum decision-read budget")
                if repeated_chars > self.limits.max_per_option_prompt_chars:
                    raise InvalidDecisionRequest(
                        f"per-option prompts repeat more than {self.limits.max_per_option_prompt_chars:,} characters"
                    )
                if total_prompt_chars > self.limits.max_total_prompt_chars:
                    raise InvalidDecisionRequest(
                        f"request prompts exceed total character budget ({self.limits.max_total_prompt_chars:,})"
                    )
                listing = "\n".join(f"- {key}: {span_text(key, val)}" for key, val in options)
                sub_items = []
                for key, val in options:
                    desc = span_text(key, val)
                    sub_instr = (
                        f"{as_text(instructions)}\n\nAll options:\n{listing}\n\n"
                        f"Candidate: {key}: {desc}\n{PER_OPTION_DECISION}"
                    )
                    sub_opts = [("no", "no"), ("yes", "yes")]
                    sub_items.append((key, sub_instr, sub_opts, binary_orders))
                prepared_questions.append({
                    "name": name,
                    "type": "labels",
                    "instructions": instructions,
                    "options": options,
                    "threshold": threshold,
                    "sub_items": sub_items,
                })
                preview_items.append({
                    "id": name,
                    "type": "labels",
                    "instructions": as_text(instructions),
                    "options": {k: as_text(v) for k, v in options},
                })
            else:
                orders = _option_orders_upstream(len(options), permutations, seed)
                estimated_reads += len(orders)
                options_chars = sum(len(k) + len(as_text(v)) + 6 for k, v in options)
                total_prompt_chars += len(orders) * (
                    state_chars * (2 if read_twice else 1) + len(as_text(instructions)) + options_chars + 120
                )
                if estimated_reads > self.limits.max_decision_reads:
                    raise InvalidDecisionRequest("request exceeds maximum decision-read budget")
                if total_prompt_chars > self.limits.max_total_prompt_chars:
                    raise InvalidDecisionRequest(
                        f"request prompts exceed total character budget ({self.limits.max_total_prompt_chars:,})"
                    )
                prepared_questions.append({
                    "name": name,
                    "type": question_type,
                    "instructions": instructions,
                    "options": options,
                    "orders": orders,
                })
                preview_items.append({
                    "id": name,
                    "type": question_type,
                    "instructions": as_text(instructions),
                    "options": {k: as_text(v) for k, v in options},
                })

        bos_token = getattr(self.backend, "bos_token", "<s>")
        empty_think = getattr(self.backend, "empty_think", True)
        max_ctx = int(getattr(self.backend, "max_ctx", 32768))
        tokenize_batch_fn = getattr(self.backend, "tokenize_batch", None)

        def _render_reads(
            specs: Sequence[tuple[str, Any, str, Sequence[tuple[str, Any]], Sequence[tuple[str, Any]], tuple[int, ...]]],
            *,
            rt: bool,
        ) -> list[tuple[list[int], list[int]]]:
            rendered_texts: list[str] = []
            option_id_sets: list[list[int]] = []
            for q_id, q_instr, eff_type, displayed_opts, canonical_opts, _order in specs:
                labels, option_token_ids = self._native_option_token_ids(eff_type, displayed_opts)
                rendered_texts.append(
                    render_native_prompt(
                        question_id=q_id,
                        state=state,
                        instructions=q_instr,
                        question_type=eff_type,
                        options=displayed_opts,
                        labels=labels,
                        canonical_options=canonical_opts,
                        questions_preview=preview_items if questions_before_state else None,
                        read_twice=rt,
                        questions_before_state=questions_before_state,
                        bos_token=bos_token,
                        empty_think=empty_think,
                    )
                )
                option_id_sets.append(option_token_ids)
            if callable(tokenize_batch_fn) and len(rendered_texts) > 1:
                token_lists = tokenize_batch_fn(rendered_texts)
            else:
                token_lists = [self.backend.tokenize(text) for text in rendered_texts]
            return list(zip(token_lists, option_id_sets, strict=True))

        # Build standard prompts first and decide read_twice per question across all its reads.
        tasks: list[tuple[list[int], list[int]]] = []
        question_read_records: dict[str, dict[str, Any]] = {}

        for item in prepared_questions:
            name = item["name"]
            q_type = item["type"]
            reads_spec: list[tuple[str, str, Sequence[tuple[str, Any]], Sequence[tuple[str, Any]], tuple[int, ...]]] = []
            if q_type == "labels":
                for _key, sub_instr, sub_opts, bin_orders in item["sub_items"]:
                    for order in bin_orders:
                        displayed = [sub_opts[idx] for idx in order]
                        reads_spec.append((name, sub_instr, "noul", displayed, sub_opts, order))
            else:
                opts = item["options"]
                for order in item["orders"]:
                    displayed = [opts[idx] for idx in order]
                    reads_spec.append((name, item["instructions"], q_type, displayed, opts, order))

            standard_encoded = _render_reads(reads_spec, rt=False)
            for toks, _out_ids in standard_encoded:
                if len(toks) + 1 > max_ctx:
                    raise ContextLimitError(
                        f"Prompt for question {name!r} has {len(toks)} tokens; configured context is {max_ctx}."
                    )

            reason = "disabled"
            selected_encoded = standard_encoded
            if read_twice:
                longest = max(len(toks) for toks, _ in standard_encoded)
                if read_twice_max_input_tokens is not None and longest > read_twice_max_input_tokens:
                    reason = "input_threshold"
                else:
                    repeated_encoded = _render_reads(reads_spec, rt=True)
                    for toks, _out_ids in repeated_encoded:
                        if len(toks) + 1 > max_ctx:
                            raise ContextLimitError(
                                f"context limit exceeded; no truncation (question {name!r}: "
                                f"{len(toks)} tokens + 1 > {max_ctx})"
                            )
                    reason = "applied"
                    selected_encoded = repeated_encoded

            applied = reason == "applied"
            start_idx = len(tasks)
            tasks.extend(selected_encoded)
            per_read_meta = [
                {
                    "read_twice": applied,
                    "reason": reason,
                    "standard_input_tokens": len(std_toks),
                    "input_tokens": len(sel_toks),
                }
                for (std_toks, _), (sel_toks, _) in zip(standard_encoded, selected_encoded, strict=True)
            ]
            question_read_records[name] = {
                "start": start_idx,
                "count": len(selected_encoded),
                "prompt": {
                    "requested_read_twice": read_twice,
                    "variant": "read_twice" if applied else "standard",
                    "reason": reason,
                    "read_twice_max_input_tokens": read_twice_max_input_tokens,
                    "max_context_tokens": max_ctx,
                    "read_twice_reads": len(selected_encoded) if applied else 0,
                    "standard_reads": 0 if applied else len(selected_encoded),
                    **({"reads": per_read_meta} if prompt_details else {}),
                },
            }

        # Group reads sharing the same system/state token prefix (e.g. noul + labels)
        # to maximize KV-cache prefix reuse across both local and llama-server backends.
        if len(tasks) > 1:
            order_indices = sorted(range(len(tasks)), key=lambda i: tasks[i][0])
            ordered_logits = self.backend.score_tokens_batch([tasks[i] for i in order_indices])
            raw_logits_list: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * len(tasks)
            for pos, orig_idx in enumerate(order_indices):
                raw_logits_list[orig_idx] = ordered_logits[pos]
        else:
            raw_logits_list = self.backend.score_tokens_batch(tasks)
        input_tokens_total = sum(len(toks) for toks, _ in tasks)
        override_temperature = request.get("temperature")

        answers: dict[str, Any] = {}
        for item in prepared_questions:
            name = item["name"]
            q_type = item["type"]
            meta = question_read_records[name]
            cursor = meta["start"]

            if q_type == "labels":
                temperature = self._temperature("labels", override_temperature)
                probs_list: list[float] = []
                for _key, _sub_instr, _sub_opts, bin_orders in item["sub_items"]:
                    reads: list[float] = []
                    for order in bin_orders:
                        raw_logits = raw_logits_list[cursor]
                        cursor += 1
                        displayed_probs = softmax(raw_logits)
                        aligned = self._align_probabilities(displayed_probs, order, 2)
                        reads.append(float(aligned[1]))  # index 1 is "yes" in ["no", "yes"]
                    raw_p_yes = float(np.mean(reads))
                    calibrated_p_yes = float(at_temperature([1.0 - raw_p_yes, raw_p_yes], temperature)[1])
                    probs_list.append(calibrated_p_yes)

                probability_map = {
                    key: float(prob) for (key, _), prob in zip(item["options"], probs_list, strict=True)
                }
                threshold = item["threshold"]
                selected = [key for key, prob in probability_map.items() if prob >= threshold]
                exact_set_confidence = 1.0
                for key, prob in probability_map.items():
                    exact_set_confidence *= prob if key in selected else (1.0 - prob)
                answers[name] = {
                    "type": "labels",
                    "selected": selected,
                    "probabilities": probability_map,
                    "confidence": float(exact_set_confidence),
                    "mode": "per_option",
                    "prompt": meta["prompt"],
                }
                continue

            orders = item["orders"]
            options = item["options"]
            temperature = self._temperature(q_type, override_temperature)
            probability_reads: list[np.ndarray] = []
            for order in orders:
                raw_logits = raw_logits_list[cursor]
                cursor += 1
                displayed_probs = softmax(raw_logits)
                probability_reads.append(self._align_probabilities(displayed_probs, order, len(options)))

            mean_probs = np.mean(np.stack(probability_reads), axis=0)
            probabilities = at_temperature(mean_probs, temperature)

            if q_type == "choice":
                probability_map = {
                    key: float(prob) for (key, _), prob in zip(options, probabilities, strict=True)
                }
                selected_index = int(np.argmax(probabilities))
                answers[name] = {
                    "type": "choice",
                    "choice": options[selected_index][0],
                    "probabilities": probability_map,
                    "confidence": self._confidence_choice(probabilities),
                    "prompt": meta["prompt"],
                }
            elif q_type == "noul":
                # Canonical order is [("no", ...), ("yes", ...)].
                p_no = float(probabilities[0])
                p_yes = float(probabilities[1])
                answers[name] = {
                    "type": "noul",
                    "noul": p_yes,
                    "probabilities": {"false": p_no, "true": p_yes},
                    "confidence": abs(2.0 * p_yes - 1.0),
                    "prompt": meta["prompt"],
                }
            elif q_type == "score":
                probability_map = {
                    key: float(prob) for (key, _), prob in zip(options, probabilities, strict=True)
                }
                expected_score = float(np.dot(np.arange(len(probabilities), dtype=np.float64), probabilities))
                answers[name] = {
                    "type": "score",
                    "score": expected_score,
                    "probabilities": probability_map,
                    "legend": {str(i): as_text(description) for i, (_, description) in enumerate(options)},
                    "confidence": self._confidence_score(probabilities),
                    "prompt": meta["prompt"],
                }

        return {
            "model": request.get("model") or self.model_id,
            "answers": answers,
            "usage": {"input_tokens": input_tokens_total, "output_tokens": len(tasks)},
        }

    # ------------------------------------------------------------------ Legacy Bielik-One v3.1 path

    def _read_legacy(
        self,
        state: Any,
        instructions: Any,
        question_type: str,
        options: list[tuple[str, Any]],
        *,
        candidate: tuple[str, Any] | None = None,
        context_options: list[tuple[str, Any]] | None = None,
        read_twice: bool = False,
        questions_before_state: bool = False,
    ) -> np.ndarray:
        prefix, suffix = render_decision_prompt_parts(
            state=state,
            instructions=instructions,
            options=options,
            question_type=question_type,
            candidate=candidate,
            context_options=context_options,
            read_twice=read_twice,
            questions_before_state=questions_before_state,
        )
        indices = list(range(len(options))) if candidate is None else [0, 1]
        return self.backend.score_options(prefix + suffix, indices, shared_prefix=prefix)

    def _answer_legacy(
        self,
        state: Any,
        name: str,
        question: Mapping[str, Any],
        override_temperature: Any,
        *,
        permutations: int,
        read_twice: bool,
        questions_before_state: bool,
    ) -> dict[str, Any]:
        question_type = str(question.get("type", "")).lower()
        if question_type not in {"choice", "noul", "score", "labels"}:
            raise InvalidDecisionRequest(f"Question {name!r}: unsupported type {question_type!r}")
        instructions = question.get("instructions", "")
        options = self._items(question.get("criteria"), question_type=question_type, is_native=False)
        self._validate_options(options, question_type, self.limits.max_options, is_native=False)

        if question_type != "labels" and "mode" in question:
            raise InvalidDecisionRequest("mode is accepted only for labels questions")

        seed_material = f"{name}\0{question_type}\0" + "\0".join(key for key, _ in options)

        if question_type == "labels":
            mode = question.get("mode", "head")
            if mode not in {"head", "per_option"}:
                raise InvalidDecisionRequest("labels mode must be 'head' or 'per_option'")
            if mode == "head":
                orders = self._permutation_orders(len(options), permutations, seed_material=seed_material)
                temperature = self._temperature("labels", override_temperature)
                probability_reads: list[np.ndarray] = []
                for order in orders:
                    displayed_options = [options[index] for index in order]
                    raw = self._read_legacy(
                        state,
                        instructions,
                        "labels",
                        displayed_options,
                        read_twice=read_twice,
                        questions_before_state=questions_before_state,
                    )
                    displayed_probs = sigmoid(raw / temperature)
                    probability_reads.append(self._align_probabilities(displayed_probs, order, len(options)))
                probs = np.mean(np.stack(probability_reads), axis=0)
            else:
                binary_orders = self._permutation_orders(2, permutations, seed_material=seed_material + "\0binary")
                context_orders = self._permutation_orders(
                    len(options), min(permutations, 2), seed_material=seed_material + "\0context"
                )
                temperature = self._temperature("noul", override_temperature)
                probs_list: list[float] = []
                for candidate in options:
                    reads: list[float] = []
                    for order_index, binary_order in enumerate(binary_orders):
                        context_order = context_orders[order_index % len(context_orders)]
                        displayed_binary = [("true", "Yes"), ("false", "No")]
                        displayed_binary = [displayed_binary[index] for index in binary_order]
                        displayed_context = [options[index] for index in context_order]
                        raw = self._read_legacy(
                            state,
                            instructions,
                            "noul",
                            displayed_binary,
                            candidate=candidate,
                            context_options=displayed_context,
                            read_twice=read_twice,
                            questions_before_state=questions_before_state,
                        )
                        displayed_probs = softmax(raw / temperature)
                        aligned = self._align_probabilities(displayed_probs, binary_order, 2)
                        reads.append(float(aligned[0]))
                    probs_list.append(float(np.mean(reads)))
                probs = np.asarray(probs_list, dtype=np.float64)

            raw_threshold = question.get("threshold", 0.5)
            if isinstance(raw_threshold, bool):
                raise InvalidDecisionRequest("labels threshold must be a number between 0 and 1")
            try:
                threshold = float(raw_threshold)
            except (TypeError, ValueError) as exc:
                raise InvalidDecisionRequest("labels threshold must be a number between 0 and 1") from exc
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise InvalidDecisionRequest("labels threshold must be between 0 and 1")
            probability_map = {key: float(prob) for (key, _), prob in zip(options, probs, strict=True)}
            selected = [key for key, prob in probability_map.items() if prob >= threshold]
            exact_set_confidence = 1.0
            for key, prob in probability_map.items():
                exact_set_confidence *= prob if key in selected else (1.0 - prob)
            return {
                "type": "labels",
                "selected": selected,
                "probabilities": probability_map,
                "confidence": float(exact_set_confidence),
                "mode": mode,
            }

        orders = self._permutation_orders(len(options), permutations, seed_material=seed_material)
        temperature = self._temperature(question_type, override_temperature)
        probability_reads = []
        for order in orders:
            displayed_options = [options[index] for index in order]
            raw = self._read_legacy(
                state,
                instructions,
                question_type,
                displayed_options,
                read_twice=read_twice,
                questions_before_state=questions_before_state,
            )
            displayed_probs = softmax(raw / temperature)
            probability_reads.append(self._align_probabilities(displayed_probs, order, len(options)))
        probabilities = np.mean(np.stack(probability_reads), axis=0)
        probability_map = {key: float(prob) for (key, _), prob in zip(options, probabilities, strict=True)}

        if question_type == "choice":
            selected_index = int(np.argmax(probabilities))
            return {
                "type": "choice",
                "choice": options[selected_index][0],
                "probabilities": probability_map,
                "confidence": self._confidence_choice(probabilities),
            }

        if question_type == "noul":
            positive_index = next(i for i, (key, _) in enumerate(options) if key.lower() == "true")
            positive_probability = float(probabilities[positive_index])
            return {
                "type": "noul",
                "noul": positive_probability,
                "probabilities": {
                    "false": float(probabilities[1 - positive_index]),
                    "true": positive_probability,
                },
                "confidence": abs(2.0 * positive_probability - 1.0),
            }

        if question_type == "score":
            expected_score = float(np.dot(np.arange(len(probabilities), dtype=np.float64), probabilities))
            return {
                "type": "score",
                "score": expected_score,
                "probabilities": probability_map,
                "legend": {str(i): str(description) for i, (_, description) in enumerate(options)},
                "confidence": self._confidence_score(probabilities),
            }

        raise AssertionError("unreachable question type")

    def _estimate_legacy_read_budget(
        self,
        questions: Mapping[str, Any],
        *,
        permutations: int,
        state_chars: int,
        read_twice: bool,
    ) -> tuple[int, int]:
        estimated_reads = 0
        repeated_chars = 0
        for name, question in questions.items():
            question_type = str(question.get("type", "")).lower()
            if question_type not in {"choice", "noul", "score", "labels"}:
                continue
            options = self._items(question.get("criteria"), question_type=question_type, is_native=False)
            self._validate_options(options, question_type, self.limits.max_options, is_native=False)
            seed_material = f"{name}\0{question_type}\0" + "\0".join(key for key, _ in options)
            if question_type == "labels" and question.get("mode", "head") == "per_option":
                binary_orders = self._effective_order_count(2, permutations)
                estimated_reads += len(options) * binary_orders
                prompt_chars = (
                    state_chars * (2 if read_twice else 1)
                    + len(as_text(question.get("instructions", "")))
                    + sum(len(as_text(key)) + len(as_text(value)) for key, value in options)
                    + max(
                        (len(as_text(key)) + len(as_text(value)) for key, value in options),
                        default=0,
                    )
                )
                repeated_chars += len(options) * binary_orders * prompt_chars
            else:
                estimated_reads += len(self._permutation_orders(
                    len(options), permutations, seed_material=seed_material
                ))
        return estimated_reads, repeated_chars

    def decide(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            raise InvalidDecisionRequest("request body must be a JSON object")
        if "model" in request and request["model"] is not None:
            req_model = request["model"]
            if not isinstance(req_model, str) or not req_model.strip():
                raise InvalidDecisionRequest("model must be a non-empty string")
            if self.aliases and req_model not in self.aliases:
                raise InvalidDecisionRequest(f"unknown model {req_model!r}; expected one of {sorted(self.aliases)}")
        if "state" not in request:
            raise InvalidDecisionRequest("state is required")
        questions = request.get("questions")
        if not isinstance(questions, Mapping) or not questions:
            raise InvalidDecisionRequest("questions must be a non-empty object")
        if len(questions) > self.limits.max_questions:
            raise InvalidDecisionRequest(f"at most {self.limits.max_questions} questions are allowed")

        (
            permutations,
            read_twice,
            questions_before_state,
            read_twice_max_input_tokens,
            seed,
            prompt_details,
        ) = self._validate_request_flags(request, self.limits)

        state = request["state"]
        if isinstance(state, str):
            if state and not state.strip():
                raise InvalidDecisionRequest("state is whitespace only")
        elif not isinstance(state, (Mapping, list)):
            raise InvalidDecisionRequest("state must be a string, object, or array")
        _reject_lone_surrogates(state, "state")
        state_text = as_text(state)
        if len(state_text) > self.limits.max_state_chars:
            raise InvalidDecisionRequest("state exceeds maximum allowed size")

        question_chars = 0
        for name, question in questions.items():
            if not isinstance(question, Mapping):
                raise InvalidDecisionRequest(f"question {name!r} must be an object")
            _reject_lone_surrogates(name, f"questions.{name}")
            _reject_lone_surrogates(question.get("instructions"), f"questions.{name}.instructions")
            _reject_lone_surrogates(question.get("criteria"), f"questions.{name}.criteria")
            text_parts = [as_text(name), as_text(question.get("instructions", ""))]
            criteria = question.get("criteria", {})
            if isinstance(criteria, Mapping):
                text_parts.extend(as_text(key) + as_text(value) for key, value in criteria.items())
            elif isinstance(criteria, list):
                text_parts.extend(as_text(value) for value in criteria)
            question_chars += sum(len(part) for part in text_parts)
            if question_chars > self.limits.max_question_chars:
                raise InvalidDecisionRequest("questions exceed maximum allowed size")

        if self.is_native:
            return self._decide_native(
                request,
                state,
                questions,
                permutations=permutations,
                read_twice=read_twice,
                questions_before_state=questions_before_state,
                read_twice_max_input_tokens=read_twice_max_input_tokens,
                seed=seed,
                prompt_details=prompt_details,
            )

        estimated_reads, repeated_chars = self._estimate_legacy_read_budget(
            questions, permutations=permutations, state_chars=len(state_text), read_twice=read_twice
        )
        if estimated_reads > self.limits.max_decision_reads:
            raise InvalidDecisionRequest("request exceeds maximum decision-read budget")
        if repeated_chars > self.limits.max_per_option_prompt_chars:
            raise InvalidDecisionRequest(
                f"per-option prompts repeat more than {self.limits.max_per_option_prompt_chars:,} characters"
            )

        temperature = request.get("temperature")
        answers: dict[str, Any] = {}
        for name, question in questions.items():
            answers[str(name)] = self._answer_legacy(
                state,
                str(name),
                question,
                temperature,
                permutations=permutations,
                read_twice=read_twice,
                questions_before_state=questions_before_state,
            )
        return {"model": request.get("model", "decision"), "answers": answers}
