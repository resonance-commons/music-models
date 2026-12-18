# Music Models

Local, license-aware descriptor baselines and artifact checks for [Resonance Commons](https://github.com/resonance-commons). Code: **AGPL-3.0-or-later**. No accounts, network calls, downloads or pretrained weights are required.

The first implementation is an **untrained, hand-designed DSP baseline**. It converts measured `audio-analysis` **1.1.0** descriptors to a normalized 12-dimensional vector. It does not predict genres, human preference or neural-model accuracy. Fixed scales are hypotheses for a reproducible baseline; they have not been fitted or evaluated on held-out listening data.

```sh
uv sync --locked --dev
uv run --locked music-models describe
uv run --locked music-models embed analysis.json --output embedding.json
uv run --locked music-models verify model-manifest.json --artifacts ./artifacts
```

`analysis.json` is the result of `audio-analysis analyze TRACK --signal-only`; the analyzer is a separately installed component. It is not imported or required for this repository's build or tests. Output files are published without overwriting existing files. Errors go to stderr and return exit code 2.

```python
from music_models import dsp_embedding, EmbeddingUnavailable

try:
    embedding = dsp_embedding(analysis_result)
except EmbeddingUnavailable as error:
    print(error.fields)  # Required null/missing/invalid descriptors, not fabricated zeros.
```

The descriptor specification uses tempo / 200, RMS dBFS / 60, log-scaled centroid/bandwidth/85% rolloff with 11025 Hz reference, square-root flatness, zero-crossing rate, crest / 40, RMS percentile range / 60, log-scaled onset density with 20/s reference, beat interval CV and normalized chroma entropy. The final vector is L2-normalized. RMS is not LUFS; CV is not confidence; spectral descriptors are not genre labels. Coordinates and transforms are fully exposed by `describe` and hashed into `space_id`. Compare only identical spaces and dimensions. Any change to the specification creates a different namespace.

All twelve descriptors must be finite and valid. Silent/near-silent signals, missing rhythm estimates and incompatible schemas can make an embedding unavailable. Unknowns remain explicit; callers may skip those recordings or choose a separately versioned method.

Manifest verification accepts `schema_version`, `model_id`, `model_version`, `kind`, an explicit SPDX `license`, `artifacts` and `data`. Each artifact declares relative `path`, exact `bytes` and lowercase `sha256`. Each dataset declares `name`, `license` and `source`. Paths cannot escape the explicit artifact directory. The reviewed license subset is listed in `music_models.manifests.OPEN_LICENSES`; it is a technical gate, not legal advice or proof of training-data ownership. Unknown and non-commercial licenses are rejected. Nothing is downloaded or executed.

The current optional MTG weights in `audio-analysis` have non-commercial restrictions and are **not open source**. They are not distributed here. Replacing those models remains separate work; this baseline supplies a fully open operational path without claiming equivalent learned behavior.

See [contracts](docs/contracts.md), [contribution rules](CONTRIBUTING.md) and [AI contributor instructions](AGENTS.md). This initial code is AI-assisted. Tests use generated numerical descriptors and temporary synthetic text artifacts, not real model inference, licensed recordings or a recommendation benchmark.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv build --wheel
```
