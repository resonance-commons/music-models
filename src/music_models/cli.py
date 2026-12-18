"""Explicit local JSON operations for descriptor embeddings and model manifests."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .dsp import SPECIFICATION, SPECIFICATION_SHA256, dsp_embedding
from .manifests import verify_artifacts


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _load(path):
    def reject(_):
        raise ValueError("Non-finite JSON is invalid")

    return json.loads(Path(path).read_text(), object_pairs_hook=_object, parse_constant=reject)


def _publish(value, path):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path is None:
        print(text, end="")
        return
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as f:
            temporary = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    embed = commands.add_parser("embed", help="Make an untrained DSP embedding from analysis JSON")
    embed.add_argument("analysis")
    embed.add_argument("--output")
    verify = commands.add_parser("verify", help="Verify a licensed manifest's local artifacts")
    verify.add_argument("manifest")
    verify.add_argument("--artifacts", required=True)
    verify.add_argument("--output")
    describe = commands.add_parser("describe", help="Print the baseline specification")
    describe.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.command == "embed":
            value = dsp_embedding(_load(args.analysis))
        elif args.command == "verify":
            value = verify_artifacts(_load(args.manifest), args.artifacts)
        else:
            value = {
                "schema_version": "1.0.0",
                "specification_sha256": SPECIFICATION_SHA256,
                "specification": SPECIFICATION,
                "license": "AGPL-3.0-or-later",
                "artifacts": [],
                "data": [],
                "learned": False,
                "validation": "Synthetic contract tests only; no held-out retrieval benchmark",
            }
        _publish(value, args.output)
    except (ValueError, OSError) as error:
        print(f"music-models: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
