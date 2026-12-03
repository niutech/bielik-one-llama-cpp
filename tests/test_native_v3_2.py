from __future__ import annotations

import ctypes
import json
import math
import re
import sys
import threading
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bielik_one_llama_cpp.api import create_app
from bielik_one_llama_cpp.backend import ContextLimitError, LlamaCppBackend
from bielik_one_llama_cpp.calibration import at_temperature, load_temperatures
from bielik_one_llama_cpp.calibration_fit import calibrate_model
from bielik_one_llama_cpp.cli import _build_parser
from bielik_one_llama_cpp.config import EngineConfig
from bielik_one_llama_cpp.decision import DecisionEngine, InvalidDecisionRequest
from bielik_one_llama_cpp.model_profiles import resolve_auto_calibration
from bielik_one_llama_cpp.prompts import render_native_prompt


_SPECIAL_WORDS = ["<s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "yes", "no"]
_TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<think>|</think>|<s>|yes|no|AA|AB|[\s\S]")


class FakeNativeLlama:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.ctx = object()
        self._ctx = _FakeKVContext(self)
        self.n_tokens = 0
        self.evaluated: list[int] | None = None
        self.reset_calls = 0
        self.chat_calls = []
        self.completion_calls = []
        self._vocab = self._build_vocab()

    @staticmethod
    def _build_vocab() -> dict[bytes, int]:
        vocab: dict[bytes, int] = {}
        next_id = 1
        for word in _SPECIAL_WORDS:
            vocab[word.encode("utf-8")] = next_id
            next_id += 1
        for code in range(256):
            ch = chr(code).encode("utf-8", errors="surrogatepass")
            if ch not in vocab:
                vocab[ch] = 1000 + code
        vocab[b"AA"] = 2000
        vocab[b"AB"] = 2001
        return vocab

    def n_vocab(self) -> int:
        return 2100

    def token_bos(self) -> int:
        return 1  # <s>

    def tokenize(self, text: bytes, add_bos: bool = False, special: bool = True) -> list[int]:
        s = text.decode("utf-8")
        tokens = [1] if add_bos else []
        for part in _TOKEN_RE.findall(s):
            key = part.encode("utf-8")
            if key in self._vocab:
                tokens.append(self._vocab[key])
            else:
                for b in key:
                    tokens.append(1000 + b)
        return tokens

    def detokenize(self, tokens, special: bool = False) -> bytes:
        inv = {v: k for k, v in self._vocab.items()}
        return b"".join(inv.get(t, b"?") for t in tokens)

    def reset(self) -> None:
        self.reset_calls += 1
        self.evaluated = None
        self.n_tokens = 0

    def eval(self, tokens) -> None:
        if self.evaluated is None:
            self.evaluated = []
        self.evaluated.extend(tokens)
        self.n_tokens += len(tokens)

    def create_chat_completion(self, **kwargs):
        self.chat_calls.append(kwargs)
        if kwargs.get("stream"):
            def _gen():
                yield {"id": "chat-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "Cześć"}}]}
                yield {"id": "chat-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "!"}}]}
            return _gen()
        return {
            "id": "chat-1",
            "object": "chat.completion",
            "model": kwargs.get("model", "bielik-one"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Odpowiedź testowa"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }

    def create_completion(self, **kwargs):
        self.completion_calls.append(kwargs)
        return {
            "id": "cmpl-1",
            "object": "text_completion",
            "model": kwargs.get("model", "bielik-one"),
            "choices": [{"index": 0, "text": "Uzupełnienie", "finish_reason": "stop"}],
        }


class _FakeKVContext:
    def __init__(self, owner):
        self.owner = owner
        self.removed = []

    def kv_cache_seq_rm(self, seq_id, start, end):
        self.removed.append((seq_id, start, end))
        if self.owner.evaluated is not None:
            self.owner.evaluated = self.owner.evaluated[:start]
        return True


def _make_native_backend(tmp_path, monkeypatch, *, filename="Bielik-11B-v3.2-Instruct-Q8_0.gguf", n_ctx=4096, decision_prefix="empty-think"):
    model_file = tmp_path / filename
    model_file.write_bytes(b"fake-gguf")
    values = (ctypes.c_float * 2100)()
    # A=1065, B=1066, C=1067, no=7, yes=6, '0'=1048, '1'=1049, '2'=1050
    values[1000 + ord("A")] = 3.0
    values[1000 + ord("B")] = 1.0
    values[1000 + ord("C")] = -1.0
    values[7] = -1.0  # no
    values[6] = 2.0   # yes
    values[1000 + ord("0")] = -2.0
    values[1000 + ord("1")] = 0.5
    values[1000 + ord("2")] = 2.5

    fake_module = types.ModuleType("llama_cpp")
    fake_module.Llama = FakeNativeLlama
    fake_module.llama_get_logits_ith = lambda ctx, idx: values
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)

    backend = LlamaCppBackend(
        EngineConfig(model_path=str(model_file), n_ctx=n_ctx, decision_prefix=decision_prefix)
    )
    return backend, values


def test_native_prompt_contract_and_empty_think():
    prompt = render_native_prompt(
        question_id="q",
        state="Faktura po terminie.",
        instructions="Status?",
        question_type="choice",
        options=[("paid", "Opłacona"), ("overdue", "Po terminie")],
        labels=["A", "B"],
        bos_token="<s>",
        empty_think=True,
    )
    assert prompt.startswith("<s><|im_start|>system\n")
    assert "State:\nFaktura po terminie." in prompt
    assert "A. paid: Opłacona\nB. overdue: Po terminie" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")

    plain = render_native_prompt(
        question_id="q",
        state="x",
        instructions="?",
        question_type="noul",
        options=[("no", "Nie"), ("yes", "Tak")],
        bos_token="<s>",
        empty_think=False,
    )
    assert "no: Nie\nyes: Tak" in plain
    assert plain.endswith("<|im_start|>assistant\n")


def test_native_llama_cpp_backend_auto_detects_v32_and_checks_tokens(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch)
    assert backend.mode == "native"
    report = backend.check_capabilities()
    assert report["status"] == "ok"
    assert report["mode"] == "native"
    assert report["decision_prefix"] == "empty-think"
    assert report["semantic_tokens"]["yes"] == 6
    assert report["semantic_tokens"]["no"] == 7
    assert report["choice_capacity"] >= 52  # A..Z + a..z + AA/AB


def test_native_decision_engine_all_four_types_and_labels_per_option(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch)
    engine = DecisionEngine(backend, calibration=False)
    assert engine.is_native is True

    result = engine.decide({
        "model": "bielik-one",
        "state": "Faktura 12/2026 nie została opłacona po terminie.",
        "read_twice": False,
        "prompt_details": True,
        "questions": {
            "status": {
                "type": "choice",
                "instructions": "Status?",
                "criteria": {"paid": "Opłacona", "overdue": "Po terminie", "other": "Inny"},
            },
            "late": {
                "type": "noul",
                "instructions": "Czy po terminie?",
                "criteria": {"false": "Nie", "true": "Tak"},
            },
            "urgency": {
                "type": "score",
                "instructions": "Pilność?",
                "criteria": ["niska", "średnia", "wysoka"],
            },
            "tags": {
                "type": "labels",
                "instructions": "Działania?",
                "criteria": {"a": "Przypomnienie", "b": "Odsetki", "c": "Windykacja"},
            },
        },
    })

    answers = result["answers"]
    assert answers["status"]["choice"] == "paid"  # A=3.0 > B=1.0 > C=-1.0
    assert answers["late"]["noul"] == pytest.approx(1.0 / (1.0 + math.exp(-3.0)))  # yes=2.0, no=-1.0
    assert answers["urgency"]["score"] > 1.5
    assert answers["tags"]["mode"] == "per_option"
    assert answers["tags"]["selected"] == ["a", "b", "c"]
    assert answers["tags"]["prompt"]["standard_reads"] == 3
    assert len(answers["tags"]["prompt"]["reads"]) == 3
    assert result["usage"]["output_tokens"] == 6
    assert result["usage"]["input_tokens"] > 0


def test_native_labels_use_labels_temperature_and_scalar_contract(tmp_path, monkeypatch):
    backend, values = _make_native_backend(tmp_path, monkeypatch)
    values[7] = 0.0   # no
    values[6] = 30.0  # yes -> 1 - P(yes) < 1e-12, exercising at_temperature clamp contract

    cal_file = tmp_path / "Bielik-11B-v3.2-Instruct-Q8_0.calibration.json"
    cal_file.write_text(json.dumps({
        "temperatures": {"choice": 1.0, "binary": 1.0, "score": 1.0, "labels": 10.0}
    }), encoding="utf-8")

    engine = DecisionEngine(backend, calibration=True)
    assert engine.calibration_enabled is True

    res = engine.decide({
        "state": "s",
        "read_twice": False,
        "questions": {
            "tags": {"type": "labels", "instructions": "Select", "criteria": {"x": "X", "y": "Y"}},
            "bin": {"type": "noul", "instructions": "Yes?", "criteria": {"true": "Yes", "false": "No"}},
        },
    })["answers"]

    # binary uses T=1.0 while labels uses T=10.0 on [1-p, p]
    assert res["bin"]["noul"] > 0.999999
    expected_labels_p = float(at_temperature([1.0 - 1.0, 1.0], 10.0)[1])
    assert res["tags"]["probabilities"]["x"] == pytest.approx(expected_labels_p)


def test_native_read_twice_threshold_and_strict_context_limit(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch, n_ctx=350)
    engine = DecisionEngine(backend, calibration=False)

    # Standard prompt fits (<350), read_twice fits (> standard) when state is short.
    short_res = engine.decide({
        "state": "krótki stan",
        "read_twice": True,
        "questions": {"q": {"type": "noul", "instructions": "ok?"}},
    })
    assert short_res["answers"]["q"]["prompt"]["variant"] == "read_twice"
    assert short_res["answers"]["q"]["prompt"]["reason"] == "applied"

    # When read_twice_max_input_tokens is smaller than standard prompt, falls back to standard.
    thresh_res = engine.decide({
        "state": "krótki stan",
        "read_twice": True,
        "read_twice_max_input_tokens": 10,
        "questions": {"q": {"type": "noul", "instructions": "ok?"}},
    })
    assert thresh_res["answers"]["q"]["prompt"]["variant"] == "standard"
    assert thresh_res["answers"]["q"]["prompt"]["reason"] == "input_threshold"

    # When read_twice=True with null threshold overflows n_ctx, native raises 422 ContextLimitError (no truncation).
    with pytest.raises(ContextLimitError, match="context limit exceeded"):
        engine.decide({
            "state": "bardzo długi stan " * 6,
            "read_twice": True,
            "read_twice_max_input_tokens": None,
            "questions": {"q": {"type": "noul", "instructions": "ok?"}},
        })


def test_unified_app_serves_chat_completions_and_systemone_without_kv_interference(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch)
    engine = DecisionEngine(backend, calibration=False, model_id="bielik-one")
    app = create_app(engine, model_id="bielik-one", backend=backend)

    with TestClient(app) as client:
        health = client.get("/v1/systemone/health")
        assert health.status_code == 200
        assert health.json()["mode"] == "native"
        assert health.json()["engine"] == "llama-cpp-python"

        models = client.get("/v1/models")
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "bielik-one"

        # 1. Decision request populates KV cache prefix
        dec1 = client.post("/v1/systemone", json={
            "model": "bielik-one",
            "state": "Stan testowy",
            "questions": {"q": {"type": "noul", "instructions": "Czy?"}},
        })
        assert dec1.status_code == 200
        assert backend._cached_tokens is not None

        # 2. Chat completion on the SAME loaded Llama instance clears decision KV cache cleanly
        chat = client.post("/v1/chat/completions", json={
            "model": "bielik-one",
            "messages": [{"role": "user", "content": "Cześć"}],
            "temperature": 0.2,
        })
        assert chat.status_code == 200
        assert chat.json()["choices"][0]["message"]["content"] == "Odpowiedź testowa"
        assert backend._cached_tokens is None

        # 3. Streaming chat completion works via SSE
        stream_chat = client.post("/v1/chat/completions", json={
            "model": "bielik-one",
            "messages": [{"role": "user", "content": "Cześć"}],
            "stream": True,
        })
        assert stream_chat.status_code == 200
        assert "Cześć" in stream_chat.text
        assert "data: [DONE]" in stream_chat.text
        assert backend._cached_tokens is None

        # 4. Subsequent decision request still works accurately
        dec2 = client.post("/v1/systemone", json={
            "model": "bielik-one",
            "state": "Stan testowy",
            "questions": {"q": {"type": "noul", "instructions": "Czy?"}},
        })
        assert dec2.status_code == 200
        assert dec2.json()["answers"]["q"]["noul"] == pytest.approx(dec1.json()["answers"]["q"]["noul"])

        # 5. Chat rejects decision-only model alias and prompt_logprobs
        bad_model = client.post("/v1/chat/completions", json={
            "model": "decision",
            "messages": [{"role": "user", "content": "Hi"}],
        })
        assert bad_model.status_code == 400
        bad_lp = client.post("/v1/chat/completions", json={
            "model": "bielik-one",
            "messages": [{"role": "user", "content": "Hi"}],
            "prompt_logprobs": 5,
        })
        assert bad_lp.status_code == 400


def test_v32_bf16_and_q8_calibration_resolution_and_provisional_rejection(tmp_path):
    bf16 = tmp_path / "Bielik-11B-v3.2-Instruct-BF16.gguf"
    q8 = tmp_path / "Bielik-11B-v3.2-Instruct-Q8_0.gguf"
    bf16.write_bytes(b"bf16")
    q8.write_bytes(b"q8")

    # Never apply legacy v3.1 hardcoded temperatures to v3.2 BF16 or Q8_0
    assert not resolve_auto_calibration(bf16).enabled
    assert not resolve_auto_calibration(q8).enabled

    # Directory calibration.json for BF16 auto-loads for BF16 ONLY, not Q8_0
    dir_cal = tmp_path / "calibration.json"
    dir_cal.write_text(json.dumps({
        "temperatures": {"choice": 1.4, "binary": 1.3, "score": 1.5, "labels": 1.2},
        "configuration": {"precision": "bf16"},
    }), encoding="utf-8")

    bf16_sel = resolve_auto_calibration(bf16)
    q8_sel = resolve_auto_calibration(q8)
    assert bf16_sel.enabled and bf16_sel.path == str(dir_cal)
    assert not q8_sel.enabled

    # Q8_0 sidecar auto-loads for Q8_0
    q8_sidecar = tmp_path / "Bielik-11B-v3.2-Instruct-Q8_0.calibration.json"
    q8_sidecar.write_text(json.dumps({
        "temperatures": {"choice": 1.2, "binary": 1.1, "score": 1.3, "labels": 1.15},
    }), encoding="utf-8")
    q8_sel2 = resolve_auto_calibration(q8)
    assert q8_sel2.enabled and q8_sel2.path == str(q8_sidecar)

    # Provisional calibration.json must fail loudly
    provisional = tmp_path / "provisional.json"
    provisional.write_text(json.dumps({
        "complete_validation_collection": False,
        "temperatures": {"choice": 1.2, "binary": 1.1, "score": 1.3, "labels": 1.15},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="provisional"):
        load_temperatures(str(provisional), strict=True)


def test_native_calibrate_model_fits_labels_temperature_not_binary(tmp_path):
    model = tmp_path / "Bielik-11B-v3.2-Instruct-Q8_0.gguf"
    dataset = tmp_path / "val.jsonl"
    row = {
        "state": "state",
        "questions": {
            "tags": {"type": "labels", "criteria": {"x": "X", "y": "Y"}},
        },
        "expected": {"tags": ["x"]},
    }
    dataset.write_text((json.dumps(row) + "\n") * 12, encoding="utf-8")

    class FakeNativeEngine:
        is_native = True
        model_id = "bielik-one"

        def decide(self, _req):
            return {"answers": {"tags": {"probabilities": {"x": 0.9, "y": 0.1}}}}

    result = calibrate_model(
        FakeNativeEngine(),
        model_path=model,
        dataset_path=dataset,
        min_samples_per_type=20,
    )
    assert result["complete_validation_collection"] is False
    assert result["configuration"]["read_twice"] is True
    assert result["fit"]["labels"]["fitted"] is True
    assert result["fit"]["binary"]["fitted"] is False


def test_cli_parses_both_local_gguf_and_external_llama_server():
    parser = _build_parser()
    local_args = parser.parse_args(["serve", "Bielik-11B-v3.2-Instruct-Q8_0.gguf", "--port", "8026"])
    assert local_args.model == "Bielik-11B-v3.2-Instruct-Q8_0.gguf"
    assert local_args.backend_url is None
    assert local_args.decision_prefix == "empty-think"

    remote_args = parser.parse_args([
        "serve",
        "--backend-url", "http://127.0.0.1:8080",
        "--backend-api-key", "secret-123",
        "--backend-model-name", "upstream-bielik",
        "--model-name", "moj-bielik",
        "--api-key", "local-key",
        "--decision-prefix", "plain",
        "--workers", "4",
    ])
    assert remote_args.model is None
    assert remote_args.backend_url == "http://127.0.0.1:8080"
    assert remote_args.backend_api_key == "secret-123"
    assert remote_args.backend_model_name == "upstream-bielik"
    assert remote_args.model_name == "moj-bielik"
    assert remote_args.api_key == "local-key"
    assert remote_args.decision_prefix == "plain"
    assert remote_args.workers == 4

    check_args = parser.parse_args([
        "check",
        "--backend-url", "https://example.test/llama",
        "--backend-api-key", "secret-456",
        "--backend-model-name", "bielik-alias",
    ])
    assert check_args.backend_url == "https://example.test/llama"
    assert check_args.backend_api_key == "secret-456"
    assert check_args.backend_model_name == "bielik-alias"

    cal_args = parser.parse_args([
        "calibrate",
        "--backend-url", "https://example.test/llama",
        "--backend-api-key", "secret-789",
        "--backend-model-name", "bielik-cal-upstream",
        "--model-name", "bielik-cal",
        "--dataset", "val.jsonl",
        "--output", "out.json",
    ])
    assert cal_args.backend_api_key == "secret-789"
    assert cal_args.backend_model_name == "bielik-cal-upstream"
    assert cal_args.model_name == "bielik-cal"


def test_streaming_lock_releases_safely_across_threads(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch)
    gen = backend.create_chat_completion({
        "messages": [{"role": "user", "content": "Hej"}],
        "stream": True,
    })
    first = next(gen)
    assert first["choices"][0]["delta"]["content"] == "Cześć"

    errors: list[BaseException] = []

    def _finish_on_other_thread() -> None:
        try:
            rest = list(gen)
            assert len(rest) == 1
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    worker = threading.Thread(target=_finish_on_other_thread)
    worker.start()
    worker.join(timeout=5.0)
    assert not errors
    assert not backend._lock.locked()


def test_v32_bf16_ignores_legacy_v31_directory_calibration(tmp_path):
    bf16 = tmp_path / "Bielik-11B-v3.2-Instruct-BF16.gguf"
    bf16.write_bytes(b"bf16")
    legacy_cal = tmp_path / "calibration.json"
    legacy_cal.write_text(json.dumps({
        "schema_version": 1,
        "formula": {"labels": "sigmoid(logits / T), per option"},
        "temperatures": {"choice": 2.1, "binary": 1.9, "score": 2.7, "labels": 1.0},
        "valid_for": {"precision": "bfloat16"},
    }), encoding="utf-8")

    assert not resolve_auto_calibration(bf16, mode="native").enabled


def test_native_noul_yes_no_order_and_case_normalization(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch)
    engine = DecisionEngine(backend, calibration=False)

    res_yes_first = engine.decide({
        "state": "s",
        "read_twice": False,
        "questions": {
            "q": {"type": "noul", "instructions": "?", "criteria": {"yes": "Tak", "no": "Nie"}},
            "q_caps": {"type": "noul", "instructions": "?", "criteria": {"Yes": "Tak", "No": "Nie"}},
        },
    })["answers"]
    expected_p_yes = 1.0 / (1.0 + math.exp(-3.0))
    assert res_yes_first["q"]["noul"] == pytest.approx(expected_p_yes)
    assert res_yes_first["q_caps"]["noul"] == pytest.approx(expected_p_yes)

    with pytest.raises(InvalidDecisionRequest, match="unique"):
        engine.decide({
            "state": "s",
            "questions": {"q": {"type": "noul", "criteria": {"true": "A", "TRUE": "B"}}},
        })


def test_native_rejects_labels_head_mode_and_bool_threshold(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch)
    engine = DecisionEngine(backend, calibration=False)

    with pytest.raises(InvalidDecisionRequest, match="not supported in native"):
        engine.decide({
            "state": "s",
            "questions": {"t": {"type": "labels", "mode": "head", "criteria": {"a": "A", "b": "B"}}},
        })

    with pytest.raises(InvalidDecisionRequest, match="threshold"):
        engine.decide({
            "state": "s",
            "questions": {"t": {"type": "labels", "threshold": True, "criteria": {"a": "A", "b": "B"}}},
        })


def test_local_chat_filters_disallowed_llama_kwargs_and_validates_max_tokens(tmp_path, monkeypatch):
    backend, _ = _make_native_backend(tmp_path, monkeypatch, n_ctx=512)
    backend.create_chat_completion({
        "messages": [{"role": "user", "content": "Hi"}],
        "grammar": "evil",
        "max_tokens": 99999,
    })
    last_call = backend.llm.chat_calls[-1]
    assert "grammar" not in last_call
    assert last_call["max_tokens"] == 512


def test_native_vocab_handles_llama_cpp_dummy_space_after_think():
    from bielik_one_llama_cpp.native_tokens import NativeTokenVocabulary

    base_tokens = {"<s>": 1, "<|im_start|>": 32000, "assistant": 13892, "\n": 13, "<think>": 32007, "</think>": 32008}
    bare_ids = {sym: 1000 + i for i, sym in enumerate(["no", "yes", *(str(d) for d in range(10)), *"ABCDEFGHIJKLMNOPQRSTUVWXYZ"])}

    def sp_encode(text: str) -> list[int]:
        if text == "\n":
            return [28705, base_tokens["\n"]]
        if text.startswith("\n"):
            rest = text[1:]
            head = [28705, base_tokens["\n"]]
            for sym, tid in bare_ids.items():
                if rest == sym or rest.startswith(sym + ".") or rest.startswith(sym + ":"):
                    return head + [tid]
            return head + [9999]
        if text == "<|im_start|>assistant\n":
            return [32000, 13892, 13]
        if text == "<|im_start|>assistant\n<think></think>":
            return [32000, 13892, 13, 32007, 32008]
        if text.startswith("<|im_start|>assistant\n<think></think>"):
            # Simulate llama.cpp SentencePiece inserting dummy space / space-prefixed token after </think>.
            return [32000, 13892, 13, 32007, 32008, 28705, bare_ids.get(text.split("</think>", 1)[1], 9999)]
        if text.startswith("<|im_start|>assistant\n"):
            sym = text[len("<|im_start|>assistant\n"):]
            return [32000, 13892, 13, bare_ids[sym]]
        return [9999]

    vocab = NativeTokenVocabulary(sp_encode, empty_think=True)
    assert vocab.choice_token_ids(1) == [bare_ids["A"]]
    assert vocab.semantic_tokens["yes"] == bare_ids["yes"]
    assert vocab.semantic_tokens["0"] == bare_ids["0"]
