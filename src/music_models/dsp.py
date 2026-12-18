"""An explicit descriptor baseline, not a learned musical representation."""

import hashlib
import json
import math

SPECIFICATION = {
    "model_id": "dsp-descriptors",
    "model_version": "1.0.0",
    "input_schema": "audio-analysis/1.1",
    "aggregation": "fixed_transforms_then_l2_normalize",
    "coordinates": [
        ["audio_summary.tempo", "divide", 200.0, "positive"],
        ["audio_summary.loudness", "divide", 60.0, "finite"],
        ["statistics.spectral.centroid_hz.mean", "log1p", 11025.0, "frequency"],
        ["statistics.spectral.bandwidth_hz.mean", "log1p", 11025.0, "frequency"],
        ["statistics.spectral.rolloff_85_hz.mean", "log1p", 11025.0, "frequency"],
        ["statistics.spectral.flatness.mean", "sqrt", 1.0, "ratio"],
        ["statistics.spectral.zero_crossing_rate.mean", "divide", 1.0, "ratio"],
        ["statistics.dynamics.crest_factor_db", "divide", 40.0, "nonnegative"],
        ["statistics.dynamics.rms_range_db_p95_p05", "divide", 60.0, "nonnegative"],
        ["statistics.rhythm.onsets_per_second", "log1p", 20.0, "nonnegative"],
        ["statistics.rhythm.beat_interval_cv", "divide", 1.0, "nonnegative"],
        ["statistics.tonal.chroma_entropy_normalized", "divide", 1.0, "ratio"],
    ],
}
SPECIFICATION_SHA256 = hashlib.sha256(
    json.dumps(SPECIFICATION, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
SPACE_ID = f"dsp-descriptors:1.0.0:{SPECIFICATION_SHA256}"


class EmbeddingUnavailable(ValueError):
    """Required measured descriptors are unavailable or invalid."""

    def __init__(self, fields):
        self.fields = tuple(fields)
        super().__init__("Embedding unavailable: " + ", ".join(self.fields))


def _field(analysis, path):
    value = analysis
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _valid(value, constraint):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        finite = math.isfinite(value)
    except OverflowError:
        return False
    if not finite:
        return False
    if constraint == "positive":
        return value > 0
    if constraint == "frequency":
        return 0 <= value <= 11025
    if constraint == "ratio":
        return 0 <= value <= 1
    if constraint == "nonnegative":
        return value >= 0
    return True


def dsp_embedding(analysis):
    """Convert audio-analysis 1.1 measurements to a namespaced 12-D baseline.

    Every required descriptor must be present and valid. Missing values are not
    imputed. Fixed scales are documented hypotheses, not fitted model parameters.
    """
    if not isinstance(analysis, dict) or analysis.get("schema_version") != "1.1.0":
        raise ValueError("Expected an audio-analysis schema 1.1.0 result")
    coordinates, unavailable = [], []
    for path, transform, scale, constraint in SPECIFICATION["coordinates"]:
        value = _field(analysis, path)
        if not _valid(value, constraint):
            unavailable.append(path)
            continue
        if transform == "log1p":
            coordinates.append(math.log1p(value) / math.log1p(scale))
        elif transform == "sqrt":
            coordinates.append(math.sqrt(value))
        else:
            coordinates.append(value / scale)
    if unavailable:
        raise EmbeddingUnavailable(unavailable)
    norm = math.hypot(*coordinates)
    if not math.isfinite(norm) or norm == 0:
        raise EmbeddingUnavailable(["nonzero finite vector"])
    return {
        "space_id": SPACE_ID,
        "model_id": "dsp-descriptors",
        "model_version": "1.0.0",
        "preprocessing_version": SPECIFICATION_SHA256,
        "dimensions": len(coordinates),
        "values": [value / norm for value in coordinates],
        "normalization": "l2",
        "learned": False,
        "license": "AGPL-3.0-or-later",
    }
