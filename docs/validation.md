# Local validation

Verified on 2026-12-22 with CPython 3.12.14 and the repository's independent uv environment.

- 30 tests pass, including the 11 legacy descriptor/artifact tests.
- Rich synthetic cases verify equal family energy despite different dimension counts, normalized finite output and namespace/serialization stability.
- Changing MFCC/contrast/chroma/key/segment order changes rich output while preserving the original 12-D output in the relevant regression cases.
- Tests cover circular key wrap, categorical mode, missing versus measured zero, invalid intervals/silent pitch profiles, partial-coverage refusal, frozen inference preprocessing, weight validation/ablation, artifact tampering and malformed/nonfinite input.
- Actual CLI fit/extract/embed and no-overwrite behavior execute against generated temporary JSON. Neural blocks and provider metadata cannot affect embeddings.
- Ruff lint/format and wheel packaging are checked through the documented contribution commands.

These are synthetic functional and numerical checks, not real-song genre classification, neural inference or human recommendation-quality evidence. Personal calibration/evaluation artifacts are intentionally not distributed. Implementation and review were AI-assisted.
