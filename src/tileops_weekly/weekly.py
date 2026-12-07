"""Sequential collection with per-source failure isolation and offline evidence receipts."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

from . import sources
from .common import read_json, write_json
from .report import build


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected source configuration schema_version: 1")
    entries = config.get("sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Configure at least one source")
    seen, result = set(), []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each source must be a mapping")
        identity = entry.get("id", "")
        if not isinstance(identity, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", identity):
            raise ValueError("Source id must be a simple lowercase directory name")
        if identity in seen:
            raise ValueError(f"Duplicate source id: {identity}")
        seen.add(identity)
        sources.get_adapter(entry.get("adapter"))  # Reject config errors before any collection.
        options, overrides = entry.get("options", {}), entry.get("options_from_env", {})
        if not isinstance(options, dict) or not isinstance(overrides, dict):
            raise ValueError("Source options and options_from_env must be mappings")
        options = dict(options)
        for key, variable in overrides.items():
            if not isinstance(variable, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", variable):
                raise ValueError("Invalid source option environment variable")
            if os.environ.get(variable):
                options[key] = os.environ[variable]
        if "label" in entry and not isinstance(entry["label"], str):
            raise ValueError("Source label must be text")
        result.append({**entry, "options": options})
    return result


def run(config: Path, data_dir: Path, output: Path):
    entries = load_config(config)
    # No collector runs if either destination would overwrite an earlier run.
    for path in (data_dir, output):
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"Output must be empty: {path}")
    data_root, report_root = data_dir.resolve(), output.resolve()
    if data_root.is_relative_to(report_root) or report_root.is_relative_to(data_root):
        raise ValueError("Evidence and report directories must not overlap")
    data_dir.mkdir(parents=True, exist_ok=True)
    receipts, inputs = [], []
    for entry in entries:
        raw = data_dir / entry["id"]
        raw.mkdir()
        receipt = {"schema_version": 1, "id": entry["id"], "adapter": entry["adapter"]}
        if "label" in entry:
            receipt["label"] = entry["label"]
        try:
            collected = sources.get_adapter(entry["adapter"]).collect(entry["options"], raw)
            if (not isinstance(collected, sources.CollectionResult)
                    or collected.evidence_dir.resolve() != raw.resolve()
                    or collected.status not in {"ready", "unavailable"}
                    or collected.status == "unavailable" and not collected.notice):
                raise ValueError("Adapter returned an invalid collection result")
            receipt.update(status=collected.status)
            if collected.notice:
                receipt["notice"] = collected.notice
        except Exception as exc:
            # An adapter failure must not prevent the next contributor's source from running.
            # KeyboardInterrupt/SystemExit deliberately propagate.
            receipt.update(status="failed", notice=f"Source {entry['id']}: collection failed: {exc}")
        write_json(raw / "source.json", receipt)
        receipts.append(receipt)
        inputs.append(raw)
        print(f"{entry['id']}: {receipt['status']}", flush=True)
    write_json(data_dir / "collection.json", {"schema_version": 1, "sources": receipts})
    executions = build(inputs, output, continue_on_error=True)
    bundle = read_json(output / "bundle.json")
    return {"executions": executions, "sources": receipts, "failures": bundle.get("failures", [])}
