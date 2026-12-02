from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Best-effort model identity inferred from the local GGUF filename.

    Calibration is deliberately conservative: an unknown or renamed file is
    never assumed to have a hardcoded calibration profile, and legacy v3.1
    temperatures are never applied to Bielik v3.2.
    """

    family: str = "unknown"
    quantization: str = "unknown"
    version: str = "unknown"

    @property
    def has_official_calibration(self) -> bool:
        # Only legacy Bielik-One 11B v3.1 BF16 ships with embedded reference
        # temperatures; Bielik 11B v3.2 uses model-side calibration.json.
        return self.version == "3.1" and self.family == "11B" and self.quantization == "BF16"

    def as_dict(self) -> dict[str, str]:
        return {"family": self.family, "quantization": self.quantization, "version": self.version}


_QUANTIZATION_PATTERNS = (
    ("Q4_K_M", re.compile(r"(?:^|[-_.])Q4_K_M(?:[-_.]|$)", re.IGNORECASE)),
    ("Q8_0", re.compile(r"(?:^|[-_.])Q8_0(?:[-_.]|$)", re.IGNORECASE)),
    ("BF16", re.compile(r"(?:^|[-_.])BF16(?:[-_.]|$)", re.IGNORECASE)),
    ("F16", re.compile(r"(?:^|[-_.])F16(?:[-_.]|$)", re.IGNORECASE)),
)

_VERSION_PATTERNS = (
    ("3.2", re.compile(r"(?:^|[-_.])v?3\.2(?:[-_.]|$)", re.IGNORECASE)),
    ("3.1", re.compile(r"(?:^|[-_.])v?3\.1(?:[-_.]|$)", re.IGNORECASE)),
    ("3.0", re.compile(r"(?:^|[-_.])v?3\.0(?:[-_.]|$)", re.IGNORECASE)),
    ("r1", re.compile(r"(?:^|[-_.])r1(?:[-_.]|$)", re.IGNORECASE)),
)


def detect_model_profile(model_path: str | Path) -> ModelProfile:
    """Infer model family (4B/11B), version (3.2/3.1), and GGUF quantization from filename."""
    name = Path(model_path).name.upper()
    family = "unknown"
    if re.search(r"(?:^|[-_.])11B(?:[-_.]|$)", name):
        family = "11B"
    elif re.search(r"(?:^|[-_.])4B(?:[-_.]|$)", name):
        family = "4B"

    version = "unknown"
    for label, pattern in _VERSION_PATTERNS:
        if pattern.search(name):
            version = label
            break

    quantization = "unknown"
    for label, pattern in _QUANTIZATION_PATTERNS:
        if pattern.search(name):
            quantization = label
            break
    return ModelProfile(family=family, quantization=quantization, version=version)


@dataclass(frozen=True, slots=True)
class CalibrationSelection:
    enabled: bool
    path: str | None
    source: str
    profile: ModelProfile


def _calibration_file_compatible(
    calibration_file: Path,
    profile: ModelProfile,
    *,
    mode: str,
    decision_prefix: str | None = None,
) -> bool:
    """Check whether a directory-level calibration.json matches precision, version, and prefix."""
    try:
        data = json.loads(calibration_file.read_text(encoding="utf-8"))
    except Exception:
        return True  # Let the calibration loader surface invalid JSON loudly.
    if not isinstance(data, dict):
        return True

    is_v32_or_native = mode == "native" or profile.version == "3.2"
    if is_v32_or_native:
        # Legacy Bielik-One v3.1 calibration.json uses schema_version 1 and sigmoid labels.
        if data.get("schema_version") == 1:
            return False
        formula = data.get("formula")
        if isinstance(formula, dict) and "sigmoid" in str(formula.get("labels", "")).lower():
            return False

    cal_profile = data.get("model_profile")
    if isinstance(cal_profile, dict):
        cal_version = str(cal_profile.get("version", "")).strip()
        if cal_version and cal_version != "unknown" and profile.version != "unknown" and cal_version != profile.version:
            return False
        cal_family = str(cal_profile.get("family", "")).strip()
        if cal_family and cal_family != "unknown" and profile.family != "unknown" and cal_family != profile.family:
            return False

    config = data.get("configuration") or data.get("valid_for") or {}
    if not isinstance(config, dict):
        return True

    cal_prefix = str(config.get("decision_prefix", "")).strip()
    if decision_prefix and cal_prefix and cal_prefix != decision_prefix:
        return False

    precision = str(config.get("precision", "")).strip().lower()
    if not precision:
        return False
    aliases = {
        "bf16": "BF16",
        "bfloat16": "BF16",
        "q8_0": "Q8_0",
        "q4_k_m": "Q4_K_M",
        "f16": "F16",
        "float16": "F16",
    }
    return aliases.get(precision, precision.upper()) == profile.quantization


def resolve_auto_calibration(
    model_path: str | Path,
    *,
    mode: str = "auto",
    decision_prefix: str | None = None,
) -> CalibrationSelection:
    """Select a matching calibration file for the GGUF model.

    Resolution order:
    1. ``<model-stem>.calibration.json`` sidecar next to the GGUF (any model/quantization).
    2. ``calibration.json`` in the GGUF directory when its precision matches the GGUF
       (e.g. upstream ``speakleash/Bielik-11B-v3.2-Instruct/calibration.json`` for BF16).
    3. Embedded legacy v3.1 11B BF16 temperatures only for legacy v3.1 11B BF16.
    4. Otherwise raw probabilities (T=1.0).
    """
    path = Path(model_path)
    profile = detect_model_profile(path)

    sidecar = path.with_suffix(".calibration.json")
    if sidecar.is_file():
        return CalibrationSelection(
            enabled=True,
            path=str(sidecar),
            source="model sidecar",
            profile=profile,
        )

    dir_calibration = path.parent / "calibration.json"
    if (
        dir_calibration.is_file()
        and profile.quantization != "unknown"
        and _calibration_file_compatible(
            dir_calibration, profile, mode=mode, decision_prefix=decision_prefix
        )
    ):
        return CalibrationSelection(
            enabled=True,
            path=str(dir_calibration),
            source="model directory calibration.json",
            profile=profile,
        )

    if mode != "native" and profile.has_official_calibration:
        return CalibrationSelection(
            enabled=True,
            path=None,
            source="official 11B BF16 temperatures",
            profile=profile,
        )

    return CalibrationSelection(
        enabled=False,
        path=None,
        source="no matching calibration; using raw probabilities",
        profile=profile,
    )
