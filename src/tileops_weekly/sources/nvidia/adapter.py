"""TileOPs Nightly snapshot adapter; no upstream changes are required."""
from ...sources import CollectionResult
from .fetch import fetch
from .report import export_run as export
from .validate import validate_execution as validate

__all__ = ["export", "validate"]

FORMAT = None  # Existing NVIDIA execution.json predates a source_format field.


def collect(config, output_dir):
    fetch(output_dir, **config)
    return CollectionResult(output_dir)


def matches_input(raw):
    return (raw / "meta.json").is_file()


def input_notice(raw):
    return None


def register_commands(commands):
    from pathlib import Path

    parser = commands.add_parser("fetch", help="Fetch pinned NVIDIA Nightly evidence")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-repo", default="tile-ai/TileOPs-nightly")
    parser.add_argument("--ref", default="snapshots")
    parser.add_argument("--source-repo", default="tile-ai/TileOPs")
    parser.add_argument("--no-logs", action="store_true")
    parser.set_defaults(handler=_fetch_command)


def _fetch_command(args):
    result = fetch(args.output, snapshot_repo=args.snapshot_repo, ref=args.ref,
                   source_repo=args.source_repo, logs=not args.no_logs)
    return {k: result[k] for k in ("run_id", "source_commit", "snapshot_commit", "issues")}
