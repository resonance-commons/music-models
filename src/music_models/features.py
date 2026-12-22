"""Versioned extraction of open audio-analysis measurements; no weights or audio IO."""

import hashlib
import json
import math
import statistics

from .dsp import _field, _valid

FAMILIES = ("rhythm", "dynamics", "timbre", "harmony", "structure")
STATS = ("mean", "std", "p05", "p50", "p95")
FEATURES = []


def _add(name, family, block, transform="identity", floor=0.05, constraint="finite"):
    FEATURES.append(
        {
            "name": name,
            "family": family,
            "block": block,
            "transform": transform,
            "scale_floor": floor,
            "constraint": constraint,
        }
    )


def _distribution(name, family, block, transform, floor, constraint):
    for stat in STATS:
        _add(
            name + "." + stat,
            family,
            block,
            transform,
            floor,
            "nonnegative" if stat == "std" else constraint,
        )


_add("audio_summary.tempo", "rhythm", "pulse", "log2", 0.1, "positive")
_add("statistics.rhythm.onsets_per_second", "rhythm", "pulse", "log1p", 0.1, "nonnegative")
_distribution(
    "statistics.rhythm.beat_interval_seconds", "rhythm", "pulse", "log1p", 0.02, "nonnegative"
)
_add("statistics.rhythm.beat_interval_cv", "rhythm", "pulse", "log1p", 0.02, "nonnegative")
_distribution("derived.beat_interval_changes", "rhythm", "timing", "log1p", 0.01, "nonnegative")
_add("audio_summary.loudness", "dynamics", "levels", floor=3)
_add("statistics.dynamics.crest_factor_db", "dynamics", "levels", floor=3, constraint="nonnegative")
_add(
    "statistics.dynamics.rms_range_db_p95_p05",
    "dynamics",
    "levels",
    floor=3,
    constraint="nonnegative",
)
_distribution("statistics.dynamics.rms_level_dbfs", "dynamics", "levels", "identity", 3, "finite")
_add("statistics.dynamics.active_rms_window_fraction", "dynamics", "levels", constraint="ratio")
for name in ("loudness_start", "loudness_max", "loudness_end", "attack_db", "release_db"):
    _distribution("derived.segment_" + name, "dynamics", "envelope", "identity", 3, "finite")
_distribution("derived.segment_peak_fraction", "dynamics", "envelope", "identity", 0.05, "ratio")
for name in ("centroid_hz", "bandwidth_hz", "rolloff_85_hz", "flatness", "zero_crossing_rate"):
    frequency = name.endswith("hz")
    _distribution(
        "statistics.spectral." + name,
        "timbre",
        "spectrum",
        "log1p" if frequency else "sqrt",
        0.05,
        "frequency" if frequency else "ratio",
    )
_add("statistics.spectral.active_frame_fraction", "timbre", "spectrum", constraint="ratio")
for band in range(7):
    _distribution(
        f"statistics.spectral.contrast_db.{band}",
        "timbre",
        "contrast",
        "identity",
        3,
        "nonnegative",
    )
for stat in ("mean", "std"):
    for coefficient in range(12):
        _add(
            f"statistics.spectral.mfcc_1_to_12.{stat}.{coefficient}",
            "timbre",
            "mfcc",
            floor=3,
            constraint="nonnegative" if stat == "std" else "finite",
        )
_add("statistics.tonal.chroma_entropy_normalized", "harmony", "pitch_profile", constraint="ratio")
_add("audio_summary.duration", "structure", "form", "log1p", 0.1, "positive")
for name in ("segments", "sections"):
    _add(f"derived.{name}_per_minute", "structure", "form", "log1p", 0.1, "nonnegative")
    _distribution(f"derived.{name}_duration_fraction", "structure", "form", "log1p", 0.01, "ratio")
_distribution("derived.timbre_change", "structure", "timbre_evolution", "log1p", 0.1, "nonnegative")
_distribution("derived.pitch_change", "structure", "pitch_evolution", "identity", 0.05, "ratio")
_distribution(
    "derived.section_loudness", "structure", "loudness_evolution", "identity", 3, "finite"
)
for quarter in range(4):
    _add(f"derived.loudness_quarter_contrast.{quarter}", "structure", "loudness_evolution", floor=3)
    for coefficient in range(12):
        _add(
            f"derived.timbre_quarter_contrast.{quarter}.{coefficient}",
            "structure",
            "timbre_evolution",
            floor=3,
        )
for name in ("fade_in_fraction", "fade_out_fraction"):
    _add("derived." + name, "structure", "fades", constraint="ratio")

SPECIALS = {
    "chroma": {
        "family": "harmony",
        "block": "pitch_profile",
        "dimensions": 12,
        "encoding": "sqrt_probability; unit Hellinger representation",
    },
    "key": {
        "family": "harmony",
        "block": "key_mode",
        "dimensions": 4,
        "encoding": "chromatic and fifths circles, equally weighted",
    },
    "mode": {
        "family": "harmony",
        "block": "key_mode",
        "dimensions": 2,
        "encoding": "minor/major one-hot; not an ordinal number",
    },
}
SPECIFICATION = {
    "model_id": "rich-dsp",
    "model_version": "2.0.0",
    "input_schema": "audio-analysis/1.1.0",
    "features": FEATURES,
    "specials": SPECIALS,
    "families": list(FAMILIES),
    "normalization": "training median/IQR with physical floors; atan angular kernels",
    "aggregation": "equal component energy within blocks; equal blocks within families; explicit family weights; final L2",
    "missing": "unobserved kernel is a zero pair, distinct from every observed value; no measured value is imputed",
    "minimum_weighted_coverage": 0.5,
    "structure": "valid intervals; distributions over available measurements; duration-weighted quarter contrasts; adjacent timbre/pitch changes",
    "excluded": {
        "perceptual": "Existing optional neural weights have non-commercial restrictions; scores/embeddings/tags are not consumed",
        "diagnostics": "Raw confidence/strength and sample counts are not calibrated musical distances",
        "metadata": "No genre, title, provider, popularity, seasonal theme or lyrics are inferred or used",
        "positions": "Absolute sample/timestamp positions are summarized relative to duration, not compared as aligned waveforms",
    },
}
SPECIFICATION_SHA256 = hashlib.sha256(
    json.dumps(SPECIFICATION, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


def _get(value, path):
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


def _numbers(value, length):
    if (
        not isinstance(value, list)
        or len(value) != length
        or not all(_valid(x, "finite") for x in value)
    ):
        return None
    return value


def _percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    part = position - lower
    return ordered[lower] * (1 - part) + ordered[upper] * part


def _stats(values):
    values = sorted(float(x) for x in values if _valid(x, "finite"))
    if not values:
        return {stat: None for stat in STATS}
    try:
        result = dict(
            mean=statistics.fmean(values),
            std=statistics.pstdev(values),
            p05=_percentile(values, 0.05),
            p50=_percentile(values, 0.5),
            p95=_percentile(values, 0.95),
        )
        return {key: value if math.isfinite(value) else None for key, value in result.items()}
    except (OverflowError, ValueError):
        return {stat: None for stat in STATS}


def _intervals(value, duration):
    if not isinstance(value, list) or not value or duration is None:
        return None
    previous_end = 0
    for item in value:
        if (
            not isinstance(item, dict)
            or not _valid(item.get("start"), "nonnegative")
            or not _valid(item.get("duration"), "positive")
        ):
            return None
        end = item["start"] + item["duration"]
        if not math.isfinite(end) or item["start"] < previous_end - 1e-6 or end > duration + 1e-6:
            return None
        previous_end = end
    return value


def _probability(values):
    values = _numbers(values, 12)
    if values is None or any(x < 0 for x in values):
        return None
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        return None
    return [float(x / total) for x in values]


def _quarter_contrasts(intervals, duration, get_values, dimensions):
    observations = []
    for item in intervals:
        values = get_values(item)
        if values is not None:
            observations.append((item["start"], item["duration"], values))
    if not observations:
        return [[None] * dimensions for _ in range(4)]
    total = sum(length for _, length, _ in observations)
    center = [
        sum(values[j] * (length / total) for _, length, values in observations)
        for j in range(dimensions)
    ]
    result = []
    for quarter in range(4):
        a, b = duration * quarter / 4, duration * (quarter + 1) / 4
        selected = [
            (max(0, min(start + length, b) - max(start, a)), values)
            for start, length, values in observations
        ]
        weight = sum(overlap for overlap, _ in selected)
        result.append(
            [
                sum(values[j] * (overlap / weight) for overlap, values in selected) - center[j]
                if weight
                else None
                for j in range(dimensions)
            ]
        )
    return result


def extract_features(analysis):
    """Return a versioned nullable feature document without loading any neural block."""
    if not isinstance(analysis, dict) or analysis.get("schema_version") != "1.1.0":
        raise ValueError("Expected an audio-analysis schema 1.1.0 result")
    duration = _field(analysis, "audio_summary.duration")
    duration = duration if _valid(duration, "positive") else None
    derived = {}
    for name in ("segments", "sections"):
        intervals = _intervals(analysis.get(name), duration)
        if intervals is None:
            continue
        derived[name + "_per_minute"] = len(intervals) * 60 / duration
        derived[name + "_duration_fraction"] = _stats(
            item["duration"] / duration for item in intervals
        )
        if name == "sections":
            derived["section_loudness"] = _stats(item.get("loudness") for item in intervals)
            continue
        for field in ("loudness_start", "loudness_max", "loudness_end"):
            derived["segment_" + field] = _stats(item.get(field) for item in intervals)
        for label, field in (("attack_db", "loudness_start"), ("release_db", "loudness_end")):
            derived["segment_" + label] = _stats(
                item["loudness_max"] - item[field]
                for item in intervals
                if _valid(item.get("loudness_max"), "finite") and _valid(item.get(field), "finite")
            )
        derived["segment_peak_fraction"] = _stats(
            item["loudness_max_time"] / item["duration"]
            for item in intervals
            if _valid(item.get("loudness_max_time"), "nonnegative")
            and item["loudness_max_time"] <= item["duration"]
        )
        timbre_changes, pitch_changes = [], []
        for left, right in zip(intervals, intervals[1:]):
            a, b = _numbers(left.get("timbre"), 12), _numbers(right.get("timbre"), 12)
            if a is not None and b is not None:
                timbre_changes.append(math.hypot(*(x - y for x, y in zip(a, b))) / math.sqrt(12))
            a, b = _probability(left.get("pitches")), _probability(right.get("pitches"))
            if a is not None and b is not None:
                pitch_changes.append(
                    math.hypot(*(math.sqrt(x) - math.sqrt(y) for x, y in zip(a, b))) / math.sqrt(2)
                )
        derived["timbre_change"], derived["pitch_change"] = (
            _stats(timbre_changes),
            _stats(pitch_changes),
        )
        derived["timbre_quarter_contrast"] = _quarter_contrasts(
            intervals, duration, lambda item: _numbers(item.get("timbre"), 12), 12
        )
        derived["loudness_quarter_contrast"] = [
            row[0]
            for row in _quarter_contrasts(
                intervals,
                duration,
                lambda item: [item["loudness_max"]]
                if _valid(item.get("loudness_max"), "finite")
                else None,
                1,
            )
        ]
    beats = _intervals(analysis.get("beats"), duration)
    if beats is not None:
        derived["beat_interval_changes"] = _stats(
            abs(a["duration"] - b["duration"]) for a, b in zip(beats, beats[1:])
        )
    if duration:
        fade_in, fade_out = analysis.get("end_of_fade_in"), analysis.get("start_of_fade_out")
        if _valid(fade_in, "nonnegative") and fade_in <= duration:
            derived["fade_in_fraction"] = fade_in / duration
        if _valid(fade_out, "nonnegative") and fade_out <= duration:
            derived["fade_out_fraction"] = (duration - fade_out) / duration
    source = analysis | {"derived": derived}
    values = {}
    for feature in FEATURES:
        value = _get(source, feature["name"])
        values[feature["name"]] = float(value) if _valid(value, feature["constraint"]) else None
    key, mode = _field(analysis, "audio_summary.key"), _field(analysis, "audio_summary.mode")
    return {
        "schema_version": "1.0.0",
        "specification_sha256": SPECIFICATION_SHA256,
        "values": values,
        "specials": {
            "chroma": _probability(
                _field(analysis, "statistics.tonal.chroma_distribution_c_first")
            ),
            "key": key if type(key) is int and 0 <= key < 12 else None,
            "mode": mode if type(mode) is int and mode in (0, 1) else None,
        },
    }
