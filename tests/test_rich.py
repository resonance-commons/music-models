"""Synthetic measurements exercise representation geometry, not musical relevance."""

import copy
import json
import math

import pytest

from music_models import DescriptorModel, EmbeddingUnavailable, dsp_embedding, extract_features
from music_models.cli import main
from music_models.features import FAMILIES, FEATURES


def distribution(mean, spread=0.1):
    return {"mean": mean, "std": spread, "p05": mean - spread, "p50": mean, "p95": mean + spread}


def analysis(variation=0):
    # Deliberately generated measurements; no real recording or inferred label.
    factor = 1 + variation * 0.1
    result = {
        "schema_version": "1.1.0",
        "audio_summary": {
            "tempo": 120 * factor,
            "duration": 120,
            "loudness": -20 + variation,
            "key": 0,
            "mode": 1,
        },
        "statistics": {
            "spectral": {
                **{
                    name: distribution(value * factor, value * 0.1)
                    for name, value in (
                        ("centroid_hz", 2000),
                        ("bandwidth_hz", 1500),
                        ("rolloff_85_hz", 5000),
                    )
                },
                "flatness": distribution(0.1, 0.01),
                "zero_crossing_rate": distribution(0.2, 0.01),
                "active_frame_fraction": 0.9,
                "contrast_db": [distribution(15 + band + variation, 3) for band in range(7)],
                "mfcc_1_to_12": {
                    "mean": [(i + 1) * 5 + variation for i in range(12)],
                    "std": [i + 2.0 for i in range(12)],
                },
            },
            "dynamics": {
                "crest_factor_db": 12 + variation,
                "rms_range_db_p95_p05": 8,
                "rms_level_dbfs": distribution(-20 + variation, 4),
                "active_rms_window_fraction": 0.95,
            },
            "rhythm": {
                "onsets_per_second": 3 * factor,
                "beat_interval_cv": 0.1,
                "beat_interval_seconds": distribution(0.5, 0.05),
            },
            "tonal": {
                "chroma_entropy_normalized": 0.9,
                "chroma_distribution_c_first": [1 / 12] * 12,
            },
        },
        "segments": [],
        "sections": [],
        "beats": [{"start": i * 0.5, "duration": 0.5} for i in range(20)],
        "end_of_fade_in": 3,
        "start_of_fade_out": 115,
        "perceptual": {"embedding": {"values": [999]}, "scores": {"valence": 999}},
    }
    for i in range(4):
        result["segments"].append(
            {
                "start": i * 30,
                "duration": 30,
                "timbre": [j + i * factor for j in range(12)],
                "pitches": [1 if j == i * 3 else 0 for j in range(12)],
                "loudness_start": -25 + i,
                "loudness_max": -15 + i,
                "loudness_end": -22 + i,
                "loudness_max_time": 5 + i,
            }
        )
    for i in range(2):
        result["sections"].append({"start": i * 60, "duration": 60, "loudness": -20 + i * factor})
    return result


def model():
    return DescriptorModel.fit([analysis(i) for i in range(5)])


def test_complete_families_have_equal_energy_and_reproducible_namespaces():
    fitted = model()
    embedded = fitted.embed(analysis(2))
    assert embedded["dimensions"] > 200
    assert embedded["dimensions"] == fitted.describe()["dimensions"]
    assert len({feature["name"] for feature in FEATURES}) == len(FEATURES)
    assert len(embedded["values"]) == embedded["dimensions"]
    assert math.hypot(*embedded["values"]) == pytest.approx(1)
    assert embedded["weighted_coverage"] == pytest.approx(1)
    assert embedded["missing_fields"] == []
    for group in embedded["groups"]:
        values = embedded["values"][group["offset"] : group["offset"] + group["dimensions"]]
        assert sum(value * value for value in values) == pytest.approx(0.2)
    assert (
        fitted.to_dict()
        == DescriptorModel.fit(list(reversed([analysis(i) for i in range(5)]))).to_dict()
    )
    assert embedded == DescriptorModel(fitted.to_dict()).embed(analysis(2))
    exported = fitted.to_dict()
    exported["geometry"]["scalers"].clear()
    assert embedded == fitted.embed(analysis(2))
    described = fitted.describe()
    described["specification"]["features"].clear()
    assert embedded == fitted.embed(analysis(2))


@pytest.mark.parametrize("field", ["mfcc", "contrast", "key", "chroma", "segments"])
def test_previously_ignored_information_changes_rich_representation(field):
    source, changed = analysis(2), analysis(2)
    if field == "mfcc":
        changed["statistics"]["spectral"]["mfcc_1_to_12"]["mean"][4] += 20
    elif field == "contrast":
        changed["statistics"]["spectral"]["contrast_db"][3]["p95"] += 20
    elif field == "key":
        changed["audio_summary"]["key"] = 6
    elif field == "chroma":
        changed["statistics"]["tonal"]["chroma_distribution_c_first"] = [1] + [0] * 11
    else:
        reversed_values = [item["timbre"] for item in reversed(changed["segments"])]
        for item, timbre in zip(changed["segments"], reversed_values):
            item["timbre"] = timbre
    assert dsp_embedding(source) == dsp_embedding(changed)
    fitted = model()
    assert fitted.embed(source)["values"] != fitted.embed(changed)["values"]


def test_key_wraps_and_mode_is_categorical():
    fitted = model()
    embeddings = []
    for key in (0, 1, 11, 6):
        source = analysis(2)
        source["audio_summary"]["key"] = key
        embeddings.append(fitted.embed(source)["values"])

    def distance(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    assert distance(embeddings[0], embeddings[1]) == pytest.approx(
        distance(embeddings[0], embeddings[2])
    )
    assert distance(embeddings[0], embeddings[1]) < distance(embeddings[0], embeddings[3])
    source = analysis(2)
    source["audio_summary"]["mode"] = 0
    assert fitted.embed(source)["values"] != embeddings[0]


def test_missing_does_not_equal_measured_zero_or_mutate_input():
    fitted = model()
    zero = analysis(2)
    zero["statistics"]["spectral"]["flatness"]["mean"] = 0
    missing = copy.deepcopy(zero)
    missing["statistics"]["spectral"]["flatness"]["mean"] = None
    before = copy.deepcopy(missing)
    a, b = fitted.embed(zero), fitted.embed(missing)
    assert a["values"] != b["values"]
    assert b["weighted_coverage"] < a["weighted_coverage"]
    assert "statistics.spectral.flatness.mean" in b["missing_fields"]
    assert missing == before
    with pytest.raises(EmbeddingUnavailable, match="coverage"):
        fitted.embed({"schema_version": "1.1.0"})


def test_normalization_is_frozen_and_weight_changes_are_namespaced():
    fitted = model()
    before = fitted.to_dict()
    fitted.embed(analysis(100))
    assert fitted.to_dict() == before
    new = fitted.with_weights({name: 0 if name == "timbre" else 1 for name in FAMILIES})
    assert new.to_dict()["space_id"] != before["space_id"]
    assert new.to_dict()["geometry"]["scalers"] == before["geometry"]["scalers"]
    representation = new.embed(analysis(2))
    group = next(group for group in representation["groups"] if group["family"] == "timbre")
    assert set(
        representation["values"][group["offset"] : group["offset"] + group["dimensions"]]
    ) == {0}


@pytest.mark.parametrize(
    "weights",
    [
        {},
        dict.fromkeys(FAMILIES, 0),
        dict.fromkeys(FAMILIES, True),
        dict.fromkeys(FAMILIES, float("nan")),
    ],
)
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        DescriptorModel.fit([analysis(), analysis(1)], family_weights=weights)


def test_artifact_tampering_and_incompatible_feature_documents_are_rejected():
    fitted = model()
    changed = fitted.to_dict()
    name = FEATURES[0]["name"]
    changed["geometry"]["scalers"][name]["scale"] *= 2
    with pytest.raises(ValueError, match="space_id"):
        DescriptorModel(changed)
    features = extract_features(analysis())
    features["specification_sha256"] = "wrong"
    with pytest.raises(ValueError, match="compatible"):
        fitted.embed_features(features)
    with pytest.raises(ValueError, match="two"):
        DescriptorModel.fit([analysis()])


def test_neural_outputs_and_untrusted_metadata_do_not_change_embedding():
    fitted = model()
    source = analysis(2)
    original = fitted.embed(source)
    source["perceptual"] = {"scores": {"valence": -1}, "embedding": {"values": [-1] * 1280}}
    source["title"], source["provider"], source["genre"] = "Christmas", "untrusted", "Noël"
    source["diagnostics"] = {"key_strength_raw": 999, "tempo_confidence_raw": 999}
    assert fitted.embed(source) == original


def test_rich_cli_fit_extract_embed_and_legacy_compatibility(tmp_path):
    training = tmp_path / "training.json"
    source = tmp_path / "analysis.json"
    artifact = tmp_path / "model.json"
    output = tmp_path / "embedding.json"
    features = tmp_path / "features.json"
    training.write_text(json.dumps([analysis(i) for i in range(5)]))
    source.write_text(json.dumps(analysis(2)))
    assert main(["fit", str(training), "--output", str(artifact)]) == 0
    assert main(["extract", str(source), "--output", str(features)]) == 0
    assert main(["embed", str(source), "--model", str(artifact), "--output", str(output)]) == 0
    assert json.loads(output.read_text()) == DescriptorModel(
        json.loads(artifact.read_text())
    ).embed_features(json.loads(features.read_text()))
    assert main(["embed", str(source), "--model", str(artifact), "--output", str(output)]) == 2
    before = output.read_bytes()
    broken = json.loads(artifact.read_text())
    broken["space_id"] = "wrong"
    artifact.write_text(json.dumps(broken))
    assert (
        main(
            ["embed", str(source), "--model", str(artifact), "--output", str(tmp_path / "bad.json")]
        )
        == 2
    )
    assert not (tmp_path / "bad.json").exists()
    assert output.read_bytes() == before


def test_invalid_intervals_and_silent_pitch_profiles_stay_unavailable():
    source = analysis(2)
    source["segments"][1]["start"] = -1
    features = extract_features(source)
    assert features["values"]["derived.timbre_change.mean"] is None
    assert features["values"]["derived.segments_per_minute"] is None
    assert features["values"]["audio_summary.tempo"] == 144
    source = analysis(2)
    source["statistics"]["tonal"]["chroma_distribution_c_first"] = [0] * 12
    assert extract_features(source)["specials"]["chroma"] is None


def test_nonfinite_and_malformed_feature_documents_cannot_enter_inference():
    fitted = model()
    features = extract_features(analysis())
    features["values"][FEATURES[0]["name"]] = float("nan")
    with pytest.raises(ValueError, match="Invalid descriptor"):
        fitted.embed_features(features)
    features = extract_features(analysis())
    features["specials"]["key"] = True
    with pytest.raises(ValueError, match="Key"):
        fitted.embed_features(features)


def test_cli_rejects_overflowing_json_numbers_before_publication(tmp_path):
    source, output = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text('{"schema_version":"1.1.0","unused":1e999}')
    assert main(["extract", str(source), "--output", str(output)]) == 2
    assert not output.exists()
