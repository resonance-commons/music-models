import hashlib
import json
import math

import pytest

from music_models import EmbeddingUnavailable, dsp_embedding, verify_artifacts
from music_models.cli import main


def analysis():
    """Generated descriptor fixture; not a neural run or real recording."""
    return {
        "schema_version": "1.1.0",
        "audio_summary": {"tempo": 120, "loudness": -18},
        "statistics": {
            "spectral": {
                "centroid_hz": {"mean": 2000},
                "bandwidth_hz": {"mean": 1500},
                "rolloff_85_hz": {"mean": 5000},
                "flatness": {"mean": 0.01},
                "zero_crossing_rate": {"mean": 0.1},
            },
            "dynamics": {"crest_factor_db": 15, "rms_range_db_p95_p05": 12},
            "rhythm": {"onsets_per_second": 2, "beat_interval_cv": 0.05},
            "tonal": {"chroma_entropy_normalized": 0.9},
        },
    }


def test_normalized_and_namespaced_without_learned_weights():
    vector = dsp_embedding(analysis())
    assert vector["dimensions"] == len(vector["values"]) == 12
    assert math.hypot(*vector["values"]) == pytest.approx(1)
    assert all(math.isfinite(v) for v in vector["values"])
    assert vector["learned"] is False
    assert vector["space_id"].endswith(vector["preprocessing_version"])
    assert vector == dsp_embedding(analysis())


def test_measurements_affect_the_vector():
    first = dsp_embedding(analysis())
    changed = analysis()
    changed["statistics"]["spectral"]["centroid_hz"]["mean"] = 7000
    second = dsp_embedding(changed)
    assert first["space_id"] == second["space_id"]
    assert first["values"] != second["values"]


@pytest.mark.parametrize("value", [None, True, float("nan"), float("inf"), -1])
def test_missing_or_invalid_measurements_are_never_imputed(value):
    fixture = analysis()
    fixture["statistics"]["rhythm"]["beat_interval_cv"] = value
    with pytest.raises(EmbeddingUnavailable, match="beat_interval_cv"):
        dsp_embedding(fixture)


def test_schema_and_silent_groups_are_explicit():
    with pytest.raises(ValueError, match="1.1.0"):
        dsp_embedding({"schema_version": "2.0.0"})
    fixture = analysis()
    fixture["statistics"]["spectral"] = None
    with pytest.raises(EmbeddingUnavailable, match="centroid_hz"):
        dsp_embedding(fixture)


def manifest(data=b"synthetic artifact"):
    return {
        "schema_version": "1.0.0",
        "model_id": "synthetic-test",
        "model_version": "1",
        "kind": "test-only",
        "license": "CC0-1.0",
        "data": [],
        "artifacts": [
            {"path": "fixture.txt", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        ],
    }


def test_artifact_integrity_and_licenses(tmp_path):
    (tmp_path / "fixture.txt").write_bytes(b"synthetic artifact")
    assert verify_artifacts(manifest(), tmp_path)["verified"] == ["fixture.txt"]
    (tmp_path / "fixture.txt").write_bytes(b"wrong-sized")
    with pytest.raises(ValueError, match="size"):
        verify_artifacts(manifest(), tmp_path)
    restricted = manifest()
    restricted["license"] = "CC-BY-NC-SA-4.0"
    with pytest.raises(ValueError, match="license"):
        verify_artifacts(restricted, tmp_path)


def test_traversal_and_symlink_escape(tmp_path):
    value = manifest()
    value["artifacts"][0]["path"] = "../fixture.txt"
    with pytest.raises(ValueError, match="paths"):
        verify_artifacts(value, tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"synthetic artifact")
    inside = tmp_path / "inside"
    inside.mkdir()
    (inside / "fixture.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        verify_artifacts(manifest(), inside)


def test_cli_publishes_without_overwrite_or_nonfinite_json(tmp_path):
    source, output = tmp_path / "analysis.json", tmp_path / "embedding.json"
    source.write_text(json.dumps(analysis()))
    assert main(["embed", str(source), "--output", str(output)]) == 0
    before = output.read_bytes()
    assert main(["embed", str(source), "--output", str(output)]) == 2
    assert output.read_bytes() == before
    source.write_text('{"schema_version":"1.1.0","x":NaN}')
    assert main(["embed", str(source)]) == 2
