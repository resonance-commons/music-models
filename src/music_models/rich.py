"""Fitted, family-balanced open descriptors with explicit missing-data kernels."""

import copy
import hashlib
import json
import math

from .dsp import EmbeddingUnavailable, _valid
from .features import (
    FAMILIES,
    FEATURES,
    SPECIALS,
    SPECIFICATION,
    SPECIFICATION_SHA256,
    _percentile,
    extract_features,
)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _weights(weights):
    if not isinstance(weights, dict) or set(weights) != set(FAMILIES):
        raise ValueError("Weights must name exactly the five descriptor families")
    if not all(_valid(value, "nonnegative") for value in weights.values()) or not max(
        weights.values()
    ):
        raise ValueError("Family weights must be finite, nonnegative and not all zero")
    maximum = max(weights.values())
    scaled = {name: weights[name] / maximum for name in FAMILIES}
    total = sum(scaled.values())
    return {name: value / total for name, value in scaled.items()}


def _transformed(value, feature):
    transform = feature["transform"]
    if transform == "log1p":
        return math.log1p(value)
    if transform == "log2":
        return math.log2(value)
    if transform == "sqrt":
        return math.sqrt(value)
    return float(value)


def _document(document):
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != "1.0.0"
        or document.get("specification_sha256") != SPECIFICATION_SHA256
    ):
        raise ValueError("Expected compatible extracted descriptor document")
    values, specials = document.get("values"), document.get("specials")
    if not isinstance(values, dict) or set(values) != {item["name"] for item in FEATURES}:
        raise ValueError("Descriptor values must match the complete specification")
    if not isinstance(specials, dict) or set(specials) != set(SPECIALS):
        raise ValueError("Descriptor specials must match the specification")
    for feature in FEATURES:
        value = values[feature["name"]]
        if value is not None and not _valid(value, feature["constraint"]):
            raise ValueError("Invalid descriptor: " + feature["name"])
    key, mode, chroma = specials["key"], specials["mode"], specials["chroma"]
    if key is not None and (type(key) is not int or not 0 <= key < 12):
        raise ValueError("Key must be null or an integer pitch class")
    if mode is not None and (type(mode) is not int or mode not in (0, 1)):
        raise ValueError("Mode must be null, minor=0 or major=1")
    if chroma is not None and (
        not isinstance(chroma, list)
        or len(chroma) != 12
        or not all(_valid(x, "ratio") for x in chroma)
        or not math.isclose(sum(chroma), 1, abs_tol=1e-8)
    ):
        raise ValueError("Chroma must be null or a normalized twelve-class distribution")
    return values, specials


def _special(name, value):
    if value is None:
        return [0.0] * SPECIALS[name]["dimensions"]
    if name == "chroma":
        return [math.sqrt(x) for x in value]
    if name == "mode":
        return [float(value == 0), float(value == 1)]
    chromatic, fifths = 2 * math.pi * value / 12, 2 * math.pi * ((7 * value) % 12) / 12
    return [
        math.cos(chromatic) / math.sqrt(2),
        math.sin(chromatic) / math.sqrt(2),
        math.cos(fifths) / math.sqrt(2),
        math.sin(fifths) / math.sqrt(2),
    ]


def _artifact(geometry, calibration):
    return {
        "schema_version": "1.0.0",
        "model_id": "rich-dsp",
        "model_version": "2.0.0",
        "specification_sha256": SPECIFICATION_SHA256,
        "geometry": geometry,
        "calibration": calibration,
        "space_id": "rich-dsp:2.0.0:" + _digest(geometry),
        "license": "AGPL-3.0-or-later",
        "neural": False,
    }


class DescriptorModel:
    """Immutable validated preprocessing geometry; fit only on training observations.

    Component angular kernels distinguish a known numerical zero from a missing
    observation. Fixed family/block energy prevents feature-count domination.
    """

    def __init__(self, artifact):
        if (
            not isinstance(artifact, dict)
            or artifact.get("schema_version") != "1.0.0"
            or artifact.get("model_id") != "rich-dsp"
            or artifact.get("model_version") != "2.0.0"
            or artifact.get("specification_sha256") != SPECIFICATION_SHA256
        ):
            raise ValueError("Expected compatible rich-dsp model artifact")
        json.dumps(artifact, allow_nan=False)
        calibration = artifact.get("calibration")
        if (
            not isinstance(calibration, dict)
            or type(calibration.get("observations")) is not int
            or calibration["observations"] < 2
        ):
            raise ValueError("Model requires calibration provenance")
        geometry = artifact.get("geometry")
        if (
            not isinstance(geometry, dict)
            or set(geometry)
            != {"specification_sha256", "scalers", "specials_enabled", "family_weights"}
            or geometry["specification_sha256"] != SPECIFICATION_SHA256
        ):
            raise ValueError("Invalid model geometry")
        if artifact.get("space_id") != "rich-dsp:2.0.0:" + _digest(geometry):
            raise ValueError("Model geometry does not match space_id")
        scalers = geometry["scalers"]
        if not isinstance(scalers, dict) or set(scalers) != {
            feature["name"] for feature in FEATURES
        }:
            raise ValueError("Model scalers do not match specification")
        for feature in FEATURES:
            scaler = scalers[feature["name"]]
            if (
                not isinstance(scaler, dict)
                or set(scaler) != {"center", "scale", "enabled"}
                or type(scaler["enabled"]) is not bool
                or not _valid(scaler["center"], "finite")
                or not _valid(scaler["scale"], "positive")
                or scaler["scale"] < feature["scale_floor"]
            ):
                raise ValueError("Invalid fitted scaler: " + feature["name"])
        enabled = geometry["specials_enabled"]
        if (
            not isinstance(enabled, dict)
            or set(enabled) != set(SPECIALS)
            or not all(type(value) is bool for value in enabled.values())
        ):
            raise ValueError("Invalid special-component availability")
        normalized = _weights(geometry["family_weights"])
        if any(
            not math.isclose(
                normalized[name], geometry["family_weights"][name], rel_tol=1e-12, abs_tol=1e-12
            )
            for name in FAMILIES
        ):
            raise ValueError("Model family weights must be normalized")
        self._artifact = copy.deepcopy(artifact)
        self._geometry = self._artifact["geometry"]
        self._blocks = {}
        for family in FAMILIES:
            names = list(
                dict.fromkeys(
                    [feature["block"] for feature in FEATURES if feature["family"] == family]
                    + [value["block"] for value in SPECIALS.values() if value["family"] == family]
                )
            )
            self._blocks[family] = [
                (
                    [
                        feature
                        for feature in FEATURES
                        if feature["family"] == family and feature["block"] == name
                    ],
                    [
                        key
                        for key, value in SPECIALS.items()
                        if value["family"] == family and value["block"] == name
                    ],
                )
                for name in names
            ]

    @classmethod
    def fit(cls, analyses, *, family_weights=None):
        return cls.fit_features(
            (extract_features(analysis) for analysis in analyses), family_weights=family_weights
        )

    @classmethod
    def fit_features(cls, documents, *, family_weights=None):
        values = {feature["name"]: [] for feature in FEATURES}
        specials = {name: 0 for name in SPECIALS}
        fingerprints = []
        for document in documents:
            raw, special = _document(document)
            fingerprints.append(_digest(document))
            for feature in FEATURES:
                if raw[feature["name"]] is not None:
                    values[feature["name"]].append(_transformed(raw[feature["name"]], feature))
            for name in SPECIALS:
                specials[name] += special[name] is not None
        if len(fingerprints) < 2:
            raise ValueError("Calibration requires at least two training analyses")
        scalers = {}
        for feature in FEATURES:
            observed = sorted(values[feature["name"]])
            center = _percentile(observed, 0.5) if observed else 0.0
            spread = _percentile(observed, 0.75) - _percentile(observed, 0.25) if observed else 0.0
            if not math.isfinite(center) or not math.isfinite(spread):
                raise ValueError("Calibration contains numerically extreme measurements")
            scalers[feature["name"]] = {
                "center": center,
                "scale": max(feature["scale_floor"], spread),
                "enabled": bool(observed),
            }
        geometry = {
            "specification_sha256": SPECIFICATION_SHA256,
            "scalers": scalers,
            "specials_enabled": {name: count > 0 for name, count in specials.items()},
            "family_weights": _weights(
                dict.fromkeys(FAMILIES, 1.0) if family_weights is None else family_weights
            ),
        }
        calibration = {
            "observations": len(fingerprints),
            "feature_observations": {name: len(row) for name, row in values.items()},
            "special_observations": specials,
            "input_fingerprint": _digest(sorted(fingerprints)),
            "fit_scope": "Caller-supplied training observations only; caller owns temporal split",
        }
        return cls(_artifact(geometry, calibration))

    def to_dict(self):
        return copy.deepcopy(self._artifact)

    def with_weights(self, family_weights):
        geometry = copy.deepcopy(self._geometry)
        geometry["family_weights"] = _weights(family_weights)
        return DescriptorModel(_artifact(geometry, copy.deepcopy(self._artifact["calibration"])))

    def embed(self, analysis):
        return self.embed_features(extract_features(analysis))

    def embed_features(self, document):
        values, specials = _document(document)
        scalers, enabled = self._geometry["scalers"], self._geometry["specials_enabled"]
        coordinates, groups, missing = [], [], []
        for family in FAMILIES:
            blocks = []
            for features, names in self._blocks[family]:
                size = sum(scalers[feature["name"]]["enabled"] for feature in features) + sum(
                    enabled[name] for name in names
                )
                block = []
                for feature in features:
                    name = feature["name"]
                    if not scalers[name]["enabled"] or values[name] is None:
                        block.extend([0.0, 0.0])
                        if scalers[name]["enabled"]:
                            missing.append(name)
                    else:
                        value = _transformed(values[name], feature)
                        angle = math.atan(
                            (value - scalers[name]["center"]) / scalers[name]["scale"]
                        )
                        block.extend([math.cos(angle), math.sin(angle)])
                for name in names:
                    block.extend(
                        _special(name, specials[name])
                        if enabled[name]
                        else [0.0] * SPECIALS[name]["dimensions"]
                    )
                    if enabled[name] and specials[name] is None:
                        missing.append(name)
                blocks.append(([x / math.sqrt(size) for x in block] if size else block, size > 0))
            active = sum(is_active for _, is_active in blocks)
            family_values = [
                value / math.sqrt(active) if active else 0.0
                for block, _ in blocks
                for value in block
            ]
            coverage = min(1.0, sum(value * value for value in family_values))
            weight = self._geometry["family_weights"][family]
            groups.append(
                {
                    "family": family,
                    "offset": len(coordinates),
                    "dimensions": len(family_values),
                    "weight": weight,
                    "coverage": coverage,
                }
            )
            coordinates.extend(value * math.sqrt(weight) for value in family_values)
        norm = math.hypot(*coordinates)
        if norm * norm + 1e-12 < SPECIFICATION["minimum_weighted_coverage"]:
            raise EmbeddingUnavailable(["weighted_descriptor_coverage_below_0.5", *missing])
        return {
            "space_id": self._artifact["space_id"],
            "model_id": "rich-dsp",
            "model_version": "2.0.0",
            "preprocessing_version": SPECIFICATION_SHA256,
            "dimensions": len(coordinates),
            "values": [value / norm for value in coordinates],
            "normalization": "l2",
            "neural": False,
            "scaling_fitted": True,
            "license": "AGPL-3.0-or-later",
            "weighted_coverage": min(1.0, norm * norm),
            "groups": groups,
            "missing_fields": missing,
        }

    def describe(self):
        return {
            "schema_version": "1.0.0",
            "space_id": self._artifact["space_id"],
            "specification": copy.deepcopy(SPECIFICATION),
            "calibration": copy.deepcopy(self._artifact["calibration"]),
            "family_weights": copy.deepcopy(self._geometry["family_weights"]),
            "enabled_features": sum(
                scaler["enabled"] for scaler in self._geometry["scalers"].values()
            ),
            "dimensions": 2 * len(FEATURES)
            + sum(value["dimensions"] for value in SPECIALS.values()),
            "neural": False,
        }
