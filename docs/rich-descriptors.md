# Fitted open audio descriptors

Package 0.2.0 introduces `DescriptorModel` / representation `rich-dsp` 2.0.0. It covers the numerical signal measurements already emitted by `audio-analysis` 1.1.0, including previously unused distributions, MFCCs, spectral contrast, pitch distribution, key/mode and temporal summaries. It requires no additional runtime dependency, audio decoding, model download or non-commercial neural weights.

## Feature coverage

| Family | Continuous scalars | Coordinates | Included information |
| --- | ---: | ---: | --- |
| Rhythm | 13 | 26 | Tempo, onset density, full beat-interval distribution/CV, adjacent timing changes |
| Dynamics | 39 | 78 | Global RMS, crest/range, RMS distribution/activity; segment start/max/end distributions, attack/release differences and relative peak position |
| Timbre | 85 | 170 | Mean/std/p05/p50/p95 of centroid, bandwidth, rolloff, flatness and zero-crossing rate; active fraction; seven contrast-band distributions; 12 MFCC means/stds |
| Harmony | 1 + special components | 20 | Chroma entropy, full 12-class pitch distribution, key on chromatic/fifths circles, categorical minor/major mode |
| Structure | 82 | 164 | Duration, segment/section density and relative-duration distributions, adjacent timbre/pitch changes, section loudness, duration-weighted quarter contrasts of timbre/loudness, detected fade fractions |
| Total | 220 + chroma/key/mode | 458 | Fixed layout, independently versioned namespace |

Statistics expose mean, population standard deviation and linearly interpolated p05/p50/p95. Temporal distributions use available valid observations; quarter profiles are weighted by overlap duration and centered relative to that track's weighted mean. Segment timbre change is adjacent MFCC RMS distance; pitch change is normalized Hellinger distance between adjacent pitch distributions. These summaries capture evolution, not aligned waveform identity or semantic verse/chorus labels.

Absolute key number is not treated as an ordinal scalar. Its chromatic and circle-of-fifths sine/cosine pairs share equal energy; minor/major is one-hot. Chroma uses square-root probabilities, preserving all twelve pitch classes. These are explicit geometric hypotheses, not a learned theory of harmonic preference.

The ordered specification, units/constraints, transforms, scale floors, missing-data rule and aggregation are available through `music-models describe --rich` and hashed into `specification_sha256`. Missing entire groups or invalid intervals do not generate fabricated temporal statistics.

## Calibration and weights

`DescriptorModel.fit(training_analyses, family_weights=None)` first extracts measurements. `fit_features(training_feature_documents, ...)` reuses extracted data for efficient repeatable calibration/ablation. At least two training observations are required. No labels, provider metadata, titles, genres or neural outputs enter this operation.

Frequency/rate/duration features use specified log transforms, ratios use specified square-root/identity transforms and dB/MFCC values retain their defined units before scaling. Each scalar is centered by its training median and divided by its training interquartile range, with a documented positive physical-unit floor for constant/narrow features. All-missing training features are disabled explicitly and remain reserved in the fixed layout; inference never fits new statistics or enables them from held-out data.

For a transformed standardized scalar `z`, the observed kernel is `[cos(atan(z)), sin(atan(z))]`. This bounded smooth representation limits the influence of extreme values. It also compresses distinctions far outside training support, a tradeoff to evaluate rather than an accuracy guarantee.

Every observed scalar or special component has unit energy. Components are averaged equally within blocks, and active blocks equally within families. For example, 24 MFCC coefficients cannot automatically outweigh an entire rhythm family. Five family weights default to equal shares; `.with_weights({...})` returns a new namespaced model using unchanged fitted scalers. Weights must name all five families, be finite/nonnegative and not all zero. Zero is permitted for a documented ablation; it means that family does not influence similarity.

Weight selection belongs to a training/validation protocol, not the extractor. Compare a predeclared small grid on validation data; retain a separate chronological test for reporting, and include family ablations as diagnostics. A richer representation can underperform the 12-D reference and should not be assumed better because it has more coordinates.

## Missing observations and identity

An unavailable scalar's coordinate pair is `[0,0]`; every observed value, including a real physical zero, maps to a nonzero unit pair. This is a masked kernel encoding, **not an imputed numerical measurement**. An absent chroma/key/mode component likewise has zero kernel energy. Two absent observations do not create a positive matching contribution.

Missing observations reduce block/family energy. The weighted observed coverage must reach 0.5 before final L2 normalization, otherwise `EmbeddingUnavailable` is raised. Embeddings include `weighted_coverage`, group offsets/dimensions/weights/coverage and `missing_fields`. Nondetected/null fade durations remain unavailable rather than becoming zero-length fades. Effective family influence can differ from nominal weights when observations are missing; inspect the coverage metadata.

`space_id` hashes the complete preprocessing geometry: specification digest, fitted centers/scales, enabled components and normalized weights. Changing any of these creates an incompatible space even if dimensions stay 458. Calibration provenance is recorded separately, including counts and a fingerprint of extracted training observations; geometry identity is not a signature proving training-data ownership or provenance.

Model construction validates finite parameters, positive scale floors, known components, normalized weights and the geometry/namespace binding. Inference uses immutable copied geometry. Fitting is invariant to training-row order. Artifact statistics are data-derived: keep personal artifacts private. The AGPL field describes the representation implementation; it does not license or authorize redistribution of calibration recordings/data.

## Exclusions

- Existing optional neural scores, tags and the EffNet embedding retain their non-commercial restrictions and are not consumed.
- Raw tracker confidence/key strength, sample counts and technical hashes are diagnostics/provenance, not calibrated musical distances.
- Absolute boundaries are summarized relative to duration. Variable-length sequences are not concatenated into falsely aligned coordinates.
- Provider genres, popularity, seasonal themes and lyrics are not inferred by this representation. More signal descriptors do not by themselves identify a Christmas theme or remove catalogue/source bias.

## CLI and migration

```sh
music-models extract analysis.json --output features.json
music-models fit training-analyses.json --output model.json
music-models fit training-features.json --features --family-weights weights.json --output weighted-model.json
music-models describe --model model.json
music-models embed analysis.json --model model.json --output embedding.json
```

Training JSON is an array of plain analysis results or, with `--features`, an array of extracted feature documents. The latter requires schema 1.0.0 and the exact specification digest; scalar keys and special-component shapes are validated. `weights.json` maps `rhythm`, `dynamics`, `timbre`, `harmony`, `structure` to explicit weights. All outputs retain atomic no-overwrite publication and finite JSON rules.

`dsp_embedding()` and `embed` without a model preserve the legacy 12-D result and namespace. Rich adoption requires rebuilding embeddings, taste profiles and search indexes from the same fitted artifact; mixing old/new spaces is invalid. The recording/embedding 1.x exchange schema remains compatible with search, profile and ranking components. Existing raw analysis JSON can be reused without reanalyzing audio.

## Evaluation protocol

Split explicit timestamped feedback chronologically and protect known recording/reissue groups. Fit preprocessing only on the training positives/observations selected by the protocol; never fit a scaler on held-out descriptors. Select weights using validation feedback, then report a final test separately against the unchanged legacy reference. Keep inference candidate availability, source catalogue, exclusions and ranking policy comparable across representations. Exclude unavailable targets explicitly and report that choice.

Report recall/nDCG at the displayed list length and at retrieval depth, coverage, artist/source concentration and each family's ablation. A fixed current catalogue used retrospectively does not reconstruct historical release/playback availability. Artist overlap may be allowed for personal recommendation but must not be described as artist-held-out generalization. Sparse positive-only, single-user evidence cannot establish human satisfaction or broad recommendation quality.

Public validation here is synthetic geometry/contract evidence. Personal experiments, histories, fitted parameters and local research outputs stay outside the repository. No personal preference-quality claim is attached to the package.
