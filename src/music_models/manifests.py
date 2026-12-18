"""License and artifact validation without downloads or executing models."""

import hashlib
import re
from pathlib import Path

OPEN_LICENSES = frozenset(
    {
        "AGPL-3.0-or-later",
        "GPL-3.0-or-later",
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
    }
)


def validate_manifest(manifest):
    """Validate the supported open-license manifest subset, without legal inference."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0.0":
        raise ValueError("Expected model manifest schema 1.0.0")
    for field in ("model_id", "model_version", "kind"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"Manifest requires {field}")
    license_id = manifest.get("license")
    if not isinstance(license_id, str) or license_id not in OPEN_LICENSES:
        raise ValueError(
            "Model license is restricted, unknown, or outside the reviewed SPDX subset"
        )
    artifacts = manifest.get("artifacts")
    data = manifest.get("data")
    if not isinstance(artifacts, list) or not isinstance(data, list):
        raise ValueError("Manifest artifacts and data must be explicit arrays")
    names = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("Invalid artifact")
        name = artifact.get("path")
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or Path(name).is_absolute()
            or any(part in ("..", ".", "") for part in name.split("/"))
            or name in names
        ):
            raise ValueError("Artifact paths must be unique, relative paths without traversal")
        names.add(name)
        checksum = artifact.get("sha256")
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Artifact requires a lowercase SHA-256")
        size = artifact.get("bytes")
        if type(size) is not int or size < 0:
            raise ValueError("Artifact byte size must be a nonnegative integer")
        artifact_license = artifact.get("license", license_id)
        if not isinstance(artifact_license, str) or artifact_license not in OPEN_LICENSES:
            raise ValueError("Artifact license is restricted or unreviewed")
    for dataset in data:
        if (
            not isinstance(dataset, dict)
            or not isinstance(dataset.get("name"), str)
            or not dataset["name"]
            or not isinstance(dataset.get("license"), str)
            or dataset["license"] not in OPEN_LICENSES
            or not isinstance(dataset.get("source"), str)
            or not dataset["source"]
        ):
            raise ValueError("Every dataset needs a name, source and reviewed license")
    return manifest


def verify_artifacts(manifest, directory):
    """Verify every declared local artifact's size and SHA-256; never fetch or load it."""
    validate_manifest(manifest)
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Artifact root is not a directory")
    verified = []
    for artifact in manifest["artifacts"]:
        path = root.joinpath(artifact["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Artifact escapes its root or is not a regular file")
        if path.stat().st_size != artifact["bytes"]:
            raise ValueError("Artifact byte size does not match its manifest")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != artifact["sha256"]:
            raise ValueError("Artifact SHA-256 does not match its manifest")
        verified.append(artifact["path"])
    return {"schema_version": "1.0.0", "model_id": manifest["model_id"], "verified": verified}
