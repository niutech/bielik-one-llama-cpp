from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Legacy calibration.json values published with Bielik-One-11B-v3.1-r1.
# Never applied to Bielik-11B-v3.2-Instruct or quantized GGUF.
DEFAULT_TEMPERATURES = {
    "choice": 2.106722071909671,
    "binary": 1.8986842419010377,
    "score": 2.732080513508791,
    "labels": 1.0,
}

TEMPERATURE_KEYS = ("choice", "binary", "score", "labels")


def load_temperatures(path: str | None = None, *, strict: bool = False) -> dict[str, float]:
    if path is None:
        return dict(DEFAULT_TEMPERATURES)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("calibration.json must be a JSON object")
    if raw.get("complete_validation_collection") is False:
        raise ValueError("Calibration is provisional: validation collection is incomplete")

    if strict:
        temperatures = raw.get("temperatures")
        if not isinstance(temperatures, dict) or set(temperatures) != set(TEMPERATURE_KEYS):
            raise ValueError(
                "calibration.json must give temperatures for choice, binary, score, and labels"
            )
    else:
        temperatures = raw.get("temperatures", raw)
        if not isinstance(temperatures, dict):
            raise ValueError("calibration temperatures must be a JSON object")

    # An explicit file is a model-specific profile. Missing types in non-strict
    # sidecars must stay uncalibrated (T=1), never inherit legacy 11B BF16 values.
    result = {key: 1.0 for key in TEMPERATURE_KEYS}
    for key in result:
        if key in temperatures:
            raw_value = temperatures[key]
            if isinstance(raw_value, bool):
                raise ValueError(f"Invalid calibration temperature for {key}: {raw_value}")
            value = float(raw_value)
            if value <= 0 or not math.isfinite(value):
                raise ValueError(f"Invalid calibration temperature for {key}: {value}")
            result[key] = value
    return result


def softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("softmax expects a non-empty 1D array")
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    total = exp_values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Could not normalize decision logits")
    return exp_values / total


def at_temperature(probs: Sequence[float] | np.ndarray, temperature: float) -> np.ndarray:
    """Scale a probability distribution with temperature, matching bielik-one's at_temperature.

    Clamps probabilities at 1e-12 before taking logs so saturated scalar P(yes) values
    preserve the upstream native labels calibration contract.
    """
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    arr = np.asarray(probs, dtype=np.float64)
    if abs(temperature - 1.0) < 1e-8:
        return arr
    logp = np.log(np.clip(arr, 1e-12, None))
    scaled = (logp - np.max(logp)) / temperature
    return softmax(scaled)


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    # Numerically stable sigmoid.
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out
