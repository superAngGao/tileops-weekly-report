from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import sources
from .report import build
from .validate import validate
from .weekly import run


def main():
    parser = argparse.ArgumentParser(description="Consume TileOPs Nightly artifacts; no GPU needed")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in sources.ADAPTERS:
        sources.get_adapter(name).register_commands(commands)
    weekly = commands.add_parser("run", help="Collect configured sources sequentially, build and validate")
    weekly.add_argument("--config", type=Path, default=Path("sources.yml"))
    weekly.add_argument("--data-dir", type=Path, required=True)
    weekly.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("build", help="Build reports offline from one or more fetched inputs")
    report.add_argument("--input", type=Path, action="append", required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--label", action="append", help="One display label per input, in order")
    check = commands.add_parser("validate", help="Check schemas, counts, averages, stream provenance, and relative links")
    check.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if hasattr(args, "handler"):
            print(json.dumps(args.handler(args), indent=2))
        elif args.command == "run":
            result = run(args.config, args.data_dir, args.output)
            print(json.dumps(result, indent=2))
            return 1 if result["failures"] else 0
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
