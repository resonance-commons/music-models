"""Open descriptor baselines and reproducible model artifact governance."""

__version__ = "0.1.0"

from .dsp import SPACE_ID, EmbeddingUnavailable, dsp_embedding
from .manifests import validate_manifest, verify_artifacts

__all__ = [
    "SPACE_ID",
    "EmbeddingUnavailable",
    "dsp_embedding",
    "validate_manifest",
    "verify_artifacts",
]
