"""Internal source registry. Upstream repositories do not implement this interface."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Literal

from ..common import read_json

ADAPTERS = {
    "nvidia": "tileops_weekly.sources.nvidia.adapter",
    "ascend": "tileops_weekly.sources.ascend.adapter",
}


@dataclass(frozen=True)
class CollectionResult:
    evidence_dir: Path
    status: Literal["ready", "unavailable"] = "ready"
    notice: str | None = None


def get_adapter(name):
    if name not in ADAPTERS:
        raise ValueError(f"Unknown source adapter: {name}")
    return import_module(ADAPTERS[name])


def identify_input(raw):
    receipt = raw / "source.json"
    if receipt.is_file():
        info = read_json(receipt)
        if info.get("schema_version") != 1 or info.get("status") not in {"ready", "unavailable", "failed"}:
            raise ValueError("Invalid collection receipt")
        adapter = get_adapter(info["adapter"])
        if info["status"] != "ready" and not info.get("notice"):
            raise ValueError("Missing collection failure/availability reason")
        return adapter, info
    matches = [get_adapter(name) for name in ADAPTERS if get_adapter(name).matches_input(raw)]
    if len(matches) != 1:
        raise ValueError(f"Expected one source adapter for {raw}, found {len(matches)}")
    adapter = matches[0]
    notice = adapter.input_notice(raw)
    return adapter, {"status": "unavailable" if notice else "ready", "notice": notice}


def execution_adapter(execution):
    matches = [get_adapter(name) for name in ADAPTERS
               if execution.get("source_format") == get_adapter(name).FORMAT]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous execution source format")
    return matches[0]
