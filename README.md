# Music Models

Local, license-aware descriptor baselines and artifact checks for [Resonance Commons](https://github.com/resonance-commons). Code: **AGPL-3.0-or-later**. No accounts, network calls, downloads or pretrained weights are required.

Version **0.2.0** adds a fitted descriptor representation covering five families: rhythm, dynamics, timbre, harmony and structure. It extracts **220 scalar measurements/aggregates**, full chroma, key and mode from `audio-analysis` **1.1.0**, producing a **458-dimensional** unit vector. Median/IQR normalization is fitted on caller-supplied training observations. Explicit family weights and equal block energy prevent the larger MFCC/spectral groups from dominating merely through their dimension count.

This is a numerical descriptor model, not a neural genre/theme/preference classifier. Fitted scaling and more parameters do not by themselves establish human recommendation quality. See [rich descriptors, missing data and evaluation](docs/rich-descriptors.md). The original 12-D `dsp_embedding()` remains available unchanged as a reference.

```python
from music_models import DescriptorModel

model = DescriptorModel.fit(training_analyses)  # Training split only.
embedding = model.embed(another_analysis)
artifact = model.to_dict()  # Keep private if fitted on personal data.
restored = DescriptorModel(artifact)
```

```sh
uv run --locked music-models describe --rich
uv run --locked music-models fit training-analyses.json --output /tmp/descriptor-model.json
uv run --locked music-models embed analysis.json --model /tmp/descriptor-model.json \
  --output /tmp/rich-embedding.json
```

Training input is an array of plain analysis results. A single fitted artifact must be reused for all tracks in an index/profile; fitting independently per track would create incompatible spaces. Feature extraction and embedding use only the already-calculated open measurements, without reading neural outputs or redecoding audio. Model artifacts contain data-derived calibration statistics and belong in private storage when fitted on a personal library.

## Legacy 12-dimensional reference

```sh
uv sync --locked --dev
uv run --locked music-models describe
uv run --locked music-models embed analysis.json --output embedding.json
uv run --locked music-models verify model-manifest.json --artifacts ./artifacts
```

`analysis.json` is the result of `audio-analysis analyze TRACK --signal-only`; the analyzer is a separately installed component. It is not imported or required for this repository's build or tests. Omitting `--model` explicitly retains the legacy 12-D CLI behavior for compatibility; rich inference requires its fitted model artifact. Output files are published without overwriting existing files. Errors go to stderr and return exit code 2.

```python
from music_models import dsp_embedding, EmbeddingUnavailable

try:
    embedding = dsp_embedding(analysis_result)
except EmbeddingUnavailable as error:
    print(error.fields)  # Required null/missing/invalid descriptors, not fabricated zeros.
```

The descriptor specification uses tempo / 200, RMS dBFS / 60, log-scaled centroid/bandwidth/85% rolloff with 11025 Hz reference, square-root flatness, zero-crossing rate, crest / 40, RMS percentile range / 60, log-scaled onset density with 20/s reference, beat interval CV and normalized chroma entropy. The final vector is L2-normalized. RMS is not LUFS; CV is not confidence; spectral descriptors are not genre labels. Coordinates and transforms are fully exposed by `describe` and hashed into `space_id`. Compare only identical spaces and dimensions. Any change to the specification creates a different namespace.

All twelve legacy descriptors must be finite and valid. Silent/near-silent signals, missing rhythm estimates and incompatible schemas can make a legacy embedding unavailable. Rich descriptors handle partial observations with explicit missing kernels and a weighted-coverage threshold instead. Unknown measurements are not imputed as physical zeros.

## Artifact governance

Manifest verification accepts `schema_version`, `model_id`, `model_version`, `kind`, an explicit SPDX `license`, `artifacts` and `data`. Each artifact declares relative `path`, exact `bytes` and lowercase `sha256`. Each dataset declares `name`, `license` and `source`. Paths cannot escape the explicit artifact directory. The reviewed license subset is listed in `music_models.manifests.OPEN_LICENSES`; it is a technical gate, not legal advice or proof of training-data ownership. Unknown and non-commercial licenses are rejected. Nothing is downloaded or executed.

The current optional MTG weights in `audio-analysis` have non-commercial restrictions and are **not open source**. They are not distributed here. Replacing those models remains separate work; this baseline supplies a fully open operational path without claiming equivalent learned behavior.

See [contracts](docs/contracts.md), [validation](docs/validation.md), [contribution rules](CONTRIBUTING.md) and [AI contributor instructions](AGENTS.md). The implementation is AI-assisted. Public tests use generated numerical descriptors and temporary synthetic text artifacts, not licensed recordings or a human recommendation benchmark.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv build --wheel
```
