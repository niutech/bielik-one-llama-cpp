from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_MODEL_ID = "speakleash/Bielik-11B-v3.2-Instruct"
DEFAULT_SERVED_MODEL_NAME = "bielik-one"
DEFAULT_PORT = 8026
DEFAULT_CONTEXT = 32768
DEFAULT_READ_TWICE_MAX_INPUT_TOKENS = 4096
DEFAULT_DECISION_PREFIX = "empty-think"
NATIVE_MAX_OPTIONS = 255
DECISION_TOKEN_COUNT = 651  # Legacy Bielik-One 11B v3.1 vocabulary size.
DECISION_TOKEN_BASE_ID = 32000  # Legacy HF config vocab_size=32651; standard tokenizer base=32000.


@dataclass(slots=True)
class EngineConfig:
    model_path: str | None = None
    backend_url: str | None = None
    backend_api_key: str | None = field(default=None, repr=False)
    backend_model_name: str | None = None
    n_ctx: int = DEFAULT_CONTEXT
    n_gpu_layers: int = -1
    n_threads: int | None = None
    n_batch: int = 2048
    n_ubatch: int = 512
    use_mmap: bool = True
    use_mlock: bool = False
    vocab_only: bool = False
    verbose: bool = False
    mode: str = "auto"
    decision_prefix: str = DEFAULT_DECISION_PREFIX
    chat_format: str | None = None
    served_model_name: str | None = None
    backend_workers: int = 8
    backend_timeout: float = 180.0
    calibration_path: str | None = None
    use_calibration: bool = True

    def validate(self) -> None:
        if not self.model_path and not self.backend_url:
            raise ValueError("Either model_path (GGUF file) or backend_url (llama-server URL) is required")
        if self.model_path is not None:
            path = Path(self.model_path)
            if not path.exists() or not path.is_file():
                raise FileNotFoundError(f"GGUF model file not found: {path}")
            if path.suffix.lower() != ".gguf":
                raise ValueError(
                    "llama.cpp requires a GGUF file. Convert the HF safetensors model first; see README.md."
                )
        if self.backend_url is not None:
            url = self.backend_url.strip()
            if not (url.startswith("http://") or url.startswith("https://")):
                raise ValueError("backend_url must start with http:// or https://")
        if self.mode not in {"auto", "native", "legacy"}:
            raise ValueError("mode must be 'auto', 'native', or 'legacy'")
        if self.decision_prefix not in {"empty-think", "plain"}:
            raise ValueError("decision_prefix must be 'empty-think' or 'plain'")
        if self.n_ctx < 256:
            raise ValueError("n_ctx must be at least 256")
        if self.n_batch < 1 or self.n_ubatch < 1:
            raise ValueError("n_batch and n_ubatch must be positive")
        if not 1 <= self.backend_workers <= 256:
            raise ValueError("backend_workers must be between 1 and 256")
        if not math.isfinite(self.backend_timeout) or self.backend_timeout <= 0:
            raise ValueError("backend_timeout must be finite and positive")
