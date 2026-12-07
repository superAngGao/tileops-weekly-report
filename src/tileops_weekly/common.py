from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path, PurePosixPath

DTYPES = {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16",
          "complex64": "cf64", "float8_e4m3fn": "f8-e4m3fn", "float8_e5m2": "f8-e5m2"}
CSV_DTYPES = ["fp16", "fp32", "bf16", "cf64", "int16", "int32", "int8", "uint8",
              "int64", "bool", "f8-e4m3fn", "f8-e5m2"]
CSV_FIELDS = ["No.", "ID", "AccRes", "AccStat(pass/fail/skip)", "PerfRes",
              *CSV_DTYPES, "PerfAvg", "Note"]
FILES = [f"{suite}_{kind}.{ext}" for suite in ("accuracy", "performance")
         for kind, ext in (("result", "json"), ("stdout", "log"), ("stderr", "log"))]


def write_json(path: Path, value) -> None:
    def serializable(item):
        # Manifest literals can contain infinity. Preserve the declaration explicitly;
        # never emit invalid JSON or pretend it is an observed finite metric.
        if isinstance(item, float) and not math.isfinite(item):
            return {"nonfinite_literal": str(item)}
        if isinstance(item, dict):
            return {key: serializable(child) for key, child in item.items()}
        if isinstance(item, (tuple, list)):
            return [serializable(child) for child in item]
        return item
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(x) -> bool:
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def geomean(values):
    values = list(values)
    if not values:
        return None
    if not all(positive(v) for v in values):
        raise ValueError("geomean requires positive finite values")
    return math.exp(math.fsum(math.log(v) for v in values) / len(values))


def arithmetic_mean(values):
    values = list(values)
    if not values:
        return None
    if not all(positive(v) for v in values):
        raise ValueError("arithmetic mean requires positive finite values")
    return statistics.fmean(values)


def safe_name(value: str) -> str:
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,180}", value) and value.upper() not in {
        "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
    }:
        return value
    return "id_" + hashlib.sha256(value.encode()).hexdigest()[:20]


def relative_path(root: Path, value: str) -> Path:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or ":" in value:
        raise ValueError(f"Unsafe package path: {value!r}")
    target = root.joinpath(*p.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes root: {value!r}")
    return target


def csv_file(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow([f"{v:.3f}" if isinstance(v, float) else
                             "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                             else v for v in row])
