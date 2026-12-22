"""Explicit local JSON operations for descriptor embeddings and model manifests."""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from .dsp import SPECIFICATION, SPECIFICATION_SHA256, dsp_embedding
from .features import SPECIFICATION as RICH_SPECIFICATION
from .features import SPECIFICATION_SHA256 as RICH_SHA256
from .features import extract_features
from .manifests import verify_artifacts
from .rich import DescriptorModel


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

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON is invalid")
        return result

    return json.loads(
        Path(path).read_text(),
        object_pairs_hook=_object,
        parse_constant=reject,
        parse_float=finite_float,
    )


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
    embed.add_argument("--model", help="Use a fitted rich-dsp model; omit for legacy 12-D baseline")
    extract = commands.add_parser("extract", help="Extract all open descriptor families")
    extract.add_argument("analysis")
    extract.add_argument("--output")
    fit = commands.add_parser(
        "fit", help="Fit rich-dsp normalization on training observations only"
    )
    fit.add_argument("training", help="Array of analysis results, or extracted feature documents")
    fit.add_argument("--features", action="store_true", help="Input is already extracted")
    fit.add_argument("--family-weights", help="JSON weights for all five descriptor families")
    fit.add_argument("--output")
    verify = commands.add_parser("verify", help="Verify a licensed manifest's local artifacts")
    verify.add_argument("manifest")
    verify.add_argument("--artifacts", required=True)
    verify.add_argument("--output")
    describe = commands.add_parser("describe", help="Print the baseline specification")
    describe.add_argument("--output")
    detail = describe.add_mutually_exclusive_group()
    detail.add_argument("--rich", action="store_true")
    detail.add_argument("--model")
    args = parser.parse_args(argv)
    try:
        if args.command == "embed":
            value = (
                DescriptorModel(_load(args.model)).embed(_load(args.analysis))
                if args.model
                else dsp_embedding(_load(args.analysis))
            )
        elif args.command == "extract":
            value = extract_features(_load(args.analysis))
        elif args.command == "fit":
            training = _load(args.training)
            if not isinstance(training, list):
                raise ValueError("Training input must be an array")
            weights = _load(args.family_weights) if args.family_weights else None
            model = (
                DescriptorModel.fit_features(training, family_weights=weights)
                if args.features
                else DescriptorModel.fit(training, family_weights=weights)
            )
            value = model.to_dict()
        elif args.command == "verify":
            value = verify_artifacts(_load(args.manifest), args.artifacts)
        elif args.model:
            value = DescriptorModel(_load(args.model)).describe()
        elif args.rich:
            value = {
                "schema_version": "1.0.0",
                "specification_sha256": RICH_SHA256,
                "specification": RICH_SPECIFICATION,
                "neural": False,
                "license": "AGPL-3.0-or-later",
            }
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
    except (ValueError, OSError, TypeError, KeyError, OverflowError) as error:
        print(f"music-models: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
