# Model and descriptor contracts

## DSP input and output

`dsp_embedding(analysis)` consumes the plain `audio-analysis` JSON **1.1.0** result. It does not consume provider metadata, a wrapper containing `result`, raw audio, or neural weights. The input requires finite measured tempo and RMS plus the twelve paths returned by `music-models describe`. The spectral frequency descriptors use their `mean` fields. Silence and unavailable statistics raise `EmbeddingUnavailable`; `.fields` lists the missing/invalid descriptors.

Output is an embedding object compatible with Resonance Commons recording schema 1.0.0:

```json
{
  "space_id": "dsp-descriptors:1.0.0:SPECIFICATION_SHA256",
  "model_id": "dsp-descriptors",
  "model_version": "1.0.0",
  "preprocessing_version": "SPECIFICATION_SHA256",
  "dimensions": 12,
  "values": ["twelve finite numeric coordinates in real output"],
  "normalization": "l2",
  "learned": false,
  "license": "AGPL-3.0-or-later"
}
```

The abbreviated values/hash above explain the shape; they are not a valid vector. The implementation hashes the complete ordered paths, constraints, transforms and scales in a canonical JSON specification. No consumer may compare this space to neural EffNet vectors or to a differently transformed DSP baseline merely because dimensions match.

Tempo must be positive; ratios stay in [0,1]; frequency means stay in [0,11025] Hz; crest/range/onset/CV values are nonnegative. RMS dBFS may be signed. Booleans, nulls, non-finite and overflowing values are rejected. Other unused fields are tolerated. No missing value is filled with zero.

## Model artifact manifest

`validate_manifest(manifest)` and `verify_artifacts(manifest, directory)` consume schema **1.0.0**. Required fields are nonempty `model_id`, `model_version`, `kind`, an SPDX `license`, and explicit `artifacts` and `data` arrays. This example describes the three literal synthetic bytes `abc`, not model weights:

```json
{
  "schema_version": "1.0.0",
  "model_id": "synthetic-text-fixture",
  "model_version": "1",
  "kind": "test-only",
  "license": "CC0-1.0",
  "artifacts": [{
    "path": "fixture.txt",
    "bytes": 3,
    "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  }],
  "data": []
}
```

Artifact licenses inherit the declared model license unless explicitly specified. Each dataset must document `name`, `source` and a reviewed SPDX `license`. The supported license subset is an explicit technical gate; no ownership or legal inference is made. Non-commercial licenses are rejected rather than described as open source.

Verification checks relative unique paths, no traversal/symlink escape, exact size and SHA-256. It returns `{schema_version, model_id, verified:[relative_paths]}`. It never fetches, imports or executes an artifact. JSON CLI input rejects duplicate keys and NaN/Infinity. A failed operation returns code 2; output files are published atomically without overwrite.

## Evidence

The baseline is untrained. Contract tests use generated descriptor values and synthetic text artifacts. Neither the vectors nor a passing test suite establish genre accuracy, human retrieval quality or personal recommendation quality.
