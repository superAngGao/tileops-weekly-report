"""Assemble source-owned exports into one portable report."""
from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from . import sources
from .common import csv_file, write_json
from .render import render_bundle


def build(inputs: list[Path], output: Path, labels=None, *, continue_on_error=False):
    if not inputs:
        raise ValueError("At least one input is required")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Report output must be empty; never overwrite a previous report")
    if labels and len(labels) != len(inputs):
        raise ValueError("Provide one label per input")
    output.mkdir(parents=True, exist_ok=True)
    entries, notices, failures = [], [], []
    for i, raw in enumerate(inputs):
        execution_id = f"execution-{i+1}"
        relative = f"runs/{execution_id}"
        destination = output / relative
        try:
            adapter, info = sources.identify_input(raw)
            if info["status"] != "ready":
                notices.append(info["notice"])
                if info["status"] == "failed":
                    failures.append({"input": i + 1, "stage": "collect", "message": info["notice"]})
                continue
            label = labels[i] if labels else info.get("label")
            execution = adapter.export(raw, destination, label)
            item = {"execution_id": execution_id, "path": relative,
                    "label": execution["label"], "run_id": execution["run_id"],
                    "source_commit": execution["source_commit"],
                    "unassociated_accuracy": execution["unassociated_accuracy"],
                    "stream_fidelity": execution["stream_fidelity"]}
            adapter.validate(destination, item)
            from .validate import validate_links
            validate_links(output, destination)
            entries.append(item)
        except Exception as exc:
            if not continue_on_error:
                raise
            message = f"Source {raw.name}: export/validation failed: {exc}"
            notices.append(message)
            failures.append({"input": i + 1, "stage": "export", "message": message})
            # Only this newly created directory is removed; raw evidence is retained.
            if destination.exists():
                if destination.is_symlink() or not destination.resolve().is_relative_to(output.resolve()):
                    raise ValueError("Unsafe failed-export directory") from exc
                shutil.rmtree(destination)
    if not entries:
        write_json(output / "failures.json", {"notices": notices, "failures": failures})
        raise ValueError("No input contains a reportable execution; see failures.json")
    bundle = {"schema_version": "0.1", "generated_at": datetime.now(UTC).isoformat(),
              "executions": entries, "notices": notices}
    if failures:
        bundle["failures"] = failures
    write_json(output / "bundle.json", bundle)
    csv_file(output / "executions.csv", list(entries[0]), [list(e.values()) for e in entries])
    render_bundle(output, entries, notices)
    from .validate import validate
    validation = validate(output)
    write_json(output / "validation.json", validation)
    if not validation["valid"]:
        raise ValueError(f"Generated report failed validation: {validation['errors'][:5]}")
    return entries
