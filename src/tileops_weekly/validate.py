"""Validate package consistency, not numerical correctness of upstream tests."""
from __future__ import annotations

import csv
import math
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .common import CSV_FIELDS, FILES, geomean, read_json, relative_path


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"href", "src", "data-src"} and value:
                self.links.append(value)


def validate(root: Path):
    errors = []
    try:
        bundle = read_json(root / "bundle.json")
        if bundle.get("schema_version") != "0.1" or not bundle.get("executions"):
            raise ValueError("Unsupported/empty bundle")
        identities = set()
        for item in bundle["executions"]:
            if item["execution_id"] in identities:
                raise ValueError("Duplicate execution ID")
            identities.add(item["execution_id"])
            run = relative_path(root, item["path"])
            summary = read_json(run / "summary.json")
            execution = read_json(run / "execution.json")
            cases = read_json(run / "details/cases.json")
            with (run / "result.csv").open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != CSV_FIELDS:
                    raise ValueError("CSV column contract changed")
                csv_rows = list(reader)
            if len(csv_rows) != len(summary["result"]) or summary["total_ops"] != len(csv_rows):
                raise ValueError("Operator counts differ")
            csv_index = {row["ID"]: row for row in csv_rows}
            if set(csv_index) != set(summary["result"]):
                raise ValueError("CSV and summary operator identities differ")
            for suite, rows in cases.items():
                if execution["case_counts"][suite] != len(rows):
                    raise ValueError("Global cases must be counted once, not once per Op")
                if len({r["id"] for r in rows}) != len(rows):
                    raise ValueError("Duplicate normalized case identity")
            for op, entry in summary["result"].items():
                acc_path = relative_path(run, entry["accuracy"]["data_file"])
                perf_path = relative_path(run, entry["performance"]["data_file"])
                directory = acc_path.parent
                if perf_path.parent != directory:
                    raise ValueError("Op result files must share a directory")
                for filename in FILES + ["log_sources.json", "cases.json", "performance_combined.log"]:
                    if not (directory / filename).is_file():
                        raise ValueError(f"Missing {op}/{filename}")
                acc = read_json(acc_path)
                counts = Counter()
                for case in acc.values():
                    if set(case) != {"params", "result", "opname", "reason"} or op not in case["opname"]:
                        raise ValueError("Accuracy case contract mismatch")
                    if case["result"] not in {"passed", "failed", "skipped"}:
                        raise ValueError("Invalid accuracy outcome")
                    counts[case["result"]] += 1
                if entry["accuracy"]["total"] != len(acc):
                    raise ValueError("Accuracy total mismatch")
                for outcome in ("passed", "failed", "skipped"):
                    if entry["accuracy"][outcome] != counts[outcome]:
                        raise ValueError("Accuracy summary disagrees with details")
                perf = read_json(perf_path)
                means = []
                if perf:
                    if set(perf) != {op}:
                        raise ValueError("Performance Op identity mismatch")
                    for group in perf[op]["details"]:
                        speeds = [r["speedup"] for r in group["result"] if r["speedup"] is not None]
                        mean = geomean(speeds)
                        if mean is not None and group["dtype"] != "unknown":
                            means.append(mean)
                mean = geomean(means)
                value = csv_index[op]["PerfAvg"]
                if (mean is None and value) or (mean is not None and (
                    not value or not math.isclose(float(value), mean, abs_tol=0.000501)
                )):
                    raise ValueError(f"CSV geomean disagrees with details for {op}")
                for key, column in (("accuracy", "AccRes"), ("performance", "PerfRes")):
                    if entry[key]["status"] != csv_index[op][column]:
                        raise ValueError("CSV status differs from JSON")
                sources = read_json(directory / "log_sources.json")
                for records in sources.values():
                    if isinstance(records, list):
                        for record in records:
                            if not relative_path(run, record["source"]).is_file():
                                raise ValueError("Missing source log")
        for path in root.rglob("*.html"):
            parser = Links()
            parser.feed(path.read_text(encoding="utf-8"))
            for link in parser.links:
                url = urlsplit(link)
                if url.scheme in {"http", "https"} or not url.path:
                    continue
                target = (path.parent / unquote(url.path)).resolve()
                if url.scheme or not target.is_relative_to(root.resolve()):
                    raise ValueError(f"Unsafe HTML link: {link}")
                # validation.json is written immediately after this check.
                if target != (root / "validation.json").resolve() and not target.is_file():
                    raise ValueError(f"Broken link in {path.name}: {link}")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        errors.append(str(exc))
    return {"schema_version": "0.1", "valid": not errors, "errors": errors,
            "meaning": "Artifact consistency only; not a claim of numerical correctness, complete coverage, or complete original streams"}
