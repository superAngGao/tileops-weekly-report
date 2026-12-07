from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .ascend import fetch_ascend
from .fetch import fetch
from .report import build
from .validate import validate


def main():
    parser = argparse.ArgumentParser(description="Consume TileOPs Nightly artifacts; no GPU needed")
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch", help="Fetch a pinned snapshot, source checkout, and matching logs")
    get.add_argument("--output", type=Path, required=True)
    get.add_argument("--snapshot-repo", default="tile-ai/TileOPs-nightly")
    get.add_argument("--ref", default="snapshots", help="Snapshot ref, resolved once to an immutable commit")
    get.add_argument("--source-repo", default="tile-ai/TileOPs")
    get.add_argument("--no-logs", action="store_true")
    ascend = commands.add_parser("fetch-ascend", help="Fetch a Friday Ascend 950 weekly artifact")
    ascend.add_argument("--output", type=Path, required=True)
    ascend.add_argument("--allow-unavailable", action="store_true",
                        help="Record GitHub access errors as a visible gap in a multi-run report")
    ascend.add_argument("--friday", type=date.fromisoformat, help="Beijing report date (default: latest Friday)")
    report = commands.add_parser("build", help="Build reports offline from one or more fetched inputs")
    report.add_argument("--input", type=Path, action="append", required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--label", action="append", help="One display label per input, in order")
    check = commands.add_parser("validate", help="Check schemas, counts, averages, stream provenance, and relative links")
    check.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            result = fetch(args.output, snapshot_repo=args.snapshot_repo, ref=args.ref,
                           source_repo=args.source_repo, logs=not args.no_logs)
            print(json.dumps({k: result[k] for k in ("run_id", "source_commit", "snapshot_commit", "issues")}, indent=2))
        elif args.command == "fetch-ascend":
            print(json.dumps(fetch_ascend(args.output, args.friday, allow_unavailable=args.allow_unavailable), indent=2))
        elif args.command == "build":
            print(json.dumps(build(args.input, args.output, args.label), indent=2))
        else:
            result = validate(args.path)
            print(json.dumps(result, indent=2))
            return 0 if result["valid"] else 1
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
