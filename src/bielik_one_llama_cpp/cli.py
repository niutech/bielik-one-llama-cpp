from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from .api import create_app
from .backend import LlamaCppBackend
from .calibration_fit import calibrate_model
from .config import (
    DEFAULT_CONTEXT,
    DEFAULT_DECISION_PREFIX,
    DEFAULT_PORT,
    DEFAULT_SERVED_MODEL_NAME,
    EngineConfig,
)
from .decision import DecisionEngine
from .llama_server_backend import LlamaServerBackend
from .model_profiles import detect_model_profile, resolve_auto_calibration

_LOG = logging.getLogger("bielik_one_llama_cpp")


def _add_runtime_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_n_ctx: int | None = DEFAULT_CONTEXT,
    default_gpu_layers: int = -1,
) -> None:
    parser.add_argument(
        "--backend-url",
        default=None,
        help="URL of an external llama-server instance (e.g. http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--backend-api-key",
        dest="backend_api_key",
        default=None,
        help="optional Bearer API key for an external llama-server instance",
    )
    parser.add_argument(
        "--backend-model-name",
        dest="backend_model_name",
        default=None,
        help="optional upstream model name expected by an external llama-server instance",
    )
    parser.add_argument(
        "--model-name",
        dest="model_name",
        default=None,
        help=f"optional public model name exposed by bielik-one-llama-cpp (default: {DEFAULT_SERVED_MODEL_NAME!r})",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "native", "legacy"],
        default="auto",
        help="decision protocol mode (default: auto; native for Bielik 3.2, legacy for v3.1)",
    )
    parser.add_argument(
        "--decision-prefix",
        choices=["empty-think", "plain"],
        default=DEFAULT_DECISION_PREFIX,
        help="native Bielik 3.2 assistant suffix before answer token (default: empty-think)",
    )
    parser.add_argument("--chat-format", default=None, help="optional llama-cpp-python chat_format override")
    parser.add_argument("--workers", type=int, default=8, help="concurrent reads for llama-server (default: 8)")
    parser.add_argument("--backend-timeout", type=float, default=180.0, help="HTTP timeout for llama-server (s)")
    parser.add_argument("--n-ctx", type=int, default=default_n_ctx)
    parser.add_argument("--n-gpu-layers", type=int, default=default_gpu_layers)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--n-batch", type=int, default=2048)
    parser.add_argument("--n-ubatch", type=int, default=512)
    parser.add_argument("--verbose", action="store_true")


def _make_backend(args: argparse.Namespace, *, vocab_only: bool = False) -> Any:
    if not args.model and not args.backend_url:
        raise SystemExit("Specify either a GGUF model path or --backend-url http://127.0.0.1:8080")
    n_ctx = args.n_ctx if args.n_ctx is not None else (DEFAULT_CONTEXT if args.backend_url else 4096)
    config = EngineConfig(
        model_path=args.model,
        backend_url=args.backend_url,
        backend_api_key=getattr(args, "backend_api_key", None),
        backend_model_name=getattr(args, "backend_model_name", None),
        n_ctx=n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_threads=args.n_threads,
        n_batch=args.n_batch,
        n_ubatch=args.n_ubatch,
        vocab_only=vocab_only,
        verbose=args.verbose,
        mode=args.mode,
        decision_prefix=args.decision_prefix,
        chat_format=args.chat_format,
        served_model_name=getattr(args, "model_name", None),
        backend_workers=args.workers,
        backend_timeout=args.backend_timeout,
    )
    if config.backend_url:
        return LlamaServerBackend(config)
    return LlamaCppBackend(config)


def _resolve_calibration(
    args: argparse.Namespace,
    *,
    mode: str,
) -> tuple[bool, str | None, str]:
    if args.calibration == "none":
        return False, None, "disabled by --no-calibration"
    if args.calibration == "auto":
        if args.model:
            selection = resolve_auto_calibration(
                args.model,
                mode=mode,
                decision_prefix=args.decision_prefix,
            )
            return selection.enabled, selection.path, selection.source
        return False, None, "no local GGUF path for auto calibration; using raw probabilities"
    calibration_path = args.calibration
    if not Path(calibration_path).is_file():
        raise SystemExit(f"Calibration file not found: {calibration_path}")
    return True, calibration_path, "explicit calibration file"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bielik-one-llama-cpp",
        description="Unified Bielik-11B-v3.2-Instruct chat & typed decision server using llama.cpp",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="start unified /v1/chat/completions + /v1/systemone HTTP API")
    serve.add_argument("model", nargs="?", default=None, help="path to GGUF file (optional with --backend-url)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument(
        "--api-key",
        dest="api_key",
        default=None,
        help="optional Bearer API key required from clients calling this server",
    )
    _add_runtime_arguments(serve)
    calibration = serve.add_mutually_exclusive_group()
    calibration.add_argument(
        "--calibration",
        default="auto",
        metavar="PATH|auto",
        help=(
            "calibration JSON; 'auto' (default) loads <stem>.calibration.json or matching directory "
            "calibration.json; native mode falls back to raw T=1 when absent"
        ),
    )
    calibration.add_argument(
        "--no-calibration",
        dest="calibration",
        action="store_const",
        const="none",
        help="use raw probabilities even when a matching calibration file exists",
    )

    check = subparsers.add_parser("check", help="verify native Bielik 3.2 answer tokens or legacy decision tokens")
    check.add_argument("model", nargs="?", default=None, help="path to GGUF file (optional with --backend-url)")
    _add_runtime_arguments(check, default_n_ctx=None, default_gpu_layers=0)

    calibrate = subparsers.add_parser(
        "calibrate",
        help="fit model-specific temperatures on a labelled JSONL validation set",
    )
    calibrate.add_argument("model", nargs="?", default=None, help="path to GGUF file (optional with --backend-url)")
    calibrate.add_argument("--dataset", required=True, help="labelled validation data in JSONL format")
    calibrate.add_argument(
        "--output",
        default=None,
        help="output JSON (default: <model-stem>.calibration.json next to the GGUF)",
    )
    calibrate.add_argument(
        "--min-samples-per-type",
        type=int,
        default=20,
        help="minimum labelled examples required to fit each temperature (default: 20)",
    )
    _add_runtime_arguments(calibrate)

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.command == "serve":
        backend = _make_backend(args)
        try:
            use_calibration, calibration_path, calibration_source = _resolve_calibration(
                args, mode=backend.mode
            )
            if args.model:
                _LOG.info("Model profile: %s", detect_model_profile(args.model).as_dict())
            _LOG.info("Backend: %s (mode=%s)", backend.engine_name, backend.mode)
            _LOG.info("Calibration: %s", calibration_source)

            custom_model_name = (
                args.model_name.strip() if isinstance(args.model_name, str) and args.model_name.strip() else None
            )
            served_name = custom_model_name or (
                DEFAULT_SERVED_MODEL_NAME
                if backend.mode == "native"
                else (Path(args.model).name if args.model else DEFAULT_SERVED_MODEL_NAME)
            )
            engine = DecisionEngine(
                backend,
                calibration=use_calibration,
                calibration_path=calibration_path,
                model_id=served_name,
            )
            try:
                import uvicorn
            except ImportError as exc:  # pragma: no cover - exercised on runtime host
                raise SystemExit("Install project dependencies first: pip install -e .") from exc
            app = create_app(
                engine,
                model_id=served_name,
                backend=backend,
                api_key=args.api_key,
            )
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        finally:
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                close_fn()
        return

    if args.command == "check":
        backend = _make_backend(args, vocab_only=True)
        try:
            report = backend.check_capabilities()
            if args.model:
                report["model_profile"] = detect_model_profile(args.model).as_dict()
            print(json.dumps(report, indent=2))
        finally:
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                close_fn()
        return

    if args.command == "calibrate":
        if args.min_samples_per_type < 2:
            raise SystemExit("--min-samples-per-type must be at least 2")
        if not args.model and not args.output:
            raise SystemExit("--output is required when calibrating via --backend-url without a GGUF path")
        backend = _make_backend(args)
        try:
            custom_model_name = (
                args.model_name.strip() if isinstance(args.model_name, str) and args.model_name.strip() else None
            )
            served_name = custom_model_name or (
                DEFAULT_SERVED_MODEL_NAME
                if backend.mode == "native"
                else (Path(args.model).name if args.model else DEFAULT_SERVED_MODEL_NAME)
            )
            engine = DecisionEngine(backend, calibration=False, model_id=served_name)
            result = calibrate_model(
                engine,
                model_path=args.model,
                dataset_path=args.dataset,
                output_path=args.output,
                min_samples_per_type=args.min_samples_per_type,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                close_fn()
        return

    raise SystemExit(2)


if __name__ == "__main__":  # pragma: no cover
    main()
