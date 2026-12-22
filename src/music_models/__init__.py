"""Open descriptor baselines and reproducible model artifact governance."""

__version__ = "0.2.0"

from .dsp import SPACE_ID, EmbeddingUnavailable, dsp_embedding
from .features import extract_features
from .manifests import validate_manifest, verify_artifacts
from .rich import DescriptorModel

__all__ = [
    "SPACE_ID",
    "DescriptorModel",
    "extract_features",
    "EmbeddingUnavailable",
    "dsp_embedding",
    "validate_manifest",
    "verify_artifacts",
]
