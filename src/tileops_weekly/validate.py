"""Validate package consistency, not numerical correctness of upstream tests."""
from __future__ import annotations

import csv
import math
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .ascend import FORMAT, read_run
from .common import (
    CSV_DTYPES,
    CSV_FIELDS,
    DTYPES,
    FILES,
    arithmetic_mean,
    geomean,
    read_json,
    relative_path,
)
from .parse import xml_cases
from .streams import TAGS, coverage, fidelity, render_stream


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
            if execution.get("source_format") == FORMAT:
                _, _, counts, _ = read_run(run, execution)
                if (counts != execution["case_counts"] or execution["source_commit"] != summary["nightly"]["commit"]
                        or execution["complete"] != summary["nightly"]["complete"]
                        or execution["baseline_release"] != summary["nightly"]["baseline_release"]
                        or item["source_commit"] != execution["source_commit"] or item["run_id"] != execution["run_id"]):
                    raise ValueError("Ascend execution metadata disagrees with evidence")
                continue
            cases = read_json(run / "details/cases.json")
            method = execution.get("aggregation_method", "geometric")  # pre-0.2 reports
            if method not in {"arithmetic", "geometric"}:
                raise ValueError("Unsupported aggregation method")
            aggregate = arithmetic_mean if method == "arithmetic" else geomean
            if method == "arithmetic" and execution.get("aggregation_dtype_scope") != "csv_columns":
                raise ValueError("Unsupported arithmetic dtype scope")
            if "stream_coverage" in execution:
                for suite, rows in cases.items():
                    filename = "test_results.xml" if suite == "accuracy" else "bench_results.xml"
                    original = xml_cases(run / "details/raw" / filename)
                    if len(original) != len(rows) or any(
                        (a["id"], a["junit_index"], a["streams"]) !=
                        (b["id"], b["junit_index"], b["streams"])
                        for a, b in zip(original, rows, strict=True)
                    ):
                        raise ValueError("Normalized streams disagree with source XML")
                if execution["stream_coverage"] != {s: coverage(r) for s, r in cases.items()}:
                    raise ValueError("Stream coverage disagrees with cases")
                if execution["stream_fidelity"] != fidelity(cases):
                    raise ValueError("Stream fidelity disagrees with cases")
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
                        mean = aggregate(speeds)
                        dtype = group["dtype"].removeprefix("torch.")
                        dtype = DTYPES.get(dtype, dtype)
                        if method == "arithmetic":
                            data = entry["performance"]["data"][dtype]
                            if data["speedup"] != mean or data["shape_count"] != len(speeds):
                                raise ValueError("Dtype summary disagrees with details")
                            eligible = [r for r in group["result"] if r["speedup"] is not None]
                            for key, metric in (("base", "latency_base"), ("gems", "latency")):
                                if data[key] != arithmetic_mean(r[metric] for r in eligible):
                                    raise ValueError("Dtype latency average disagrees with details")
                            if dtype in CSV_DTYPES:
                                value = csv_index[op][dtype]
                                if (mean is None and value) or (mean is not None and (
                                    not value or not math.isclose(float(value), mean, abs_tol=0.000501)
                                )):
                                    raise ValueError("CSV dtype average disagrees with details")
                        included = dtype in CSV_DTYPES if method == "arithmetic" else dtype != "unknown"
                        if mean is not None and included:
                            means.append(mean)
                mean = aggregate(means)
                value = csv_index[op]["PerfAvg"]
                if (mean is None and value) or (mean is not None and (
                    not value or not math.isclose(float(value), mean, abs_tol=0.000501)
                )):
                    raise ValueError(f"CSV average disagrees with details for {op}")
                for key, column in (("accuracy", "AccRes"), ("performance", "PerfRes")):
                    if entry[key]["status"] != csv_index[op][column]:
                        raise ValueError("CSV status differs from JSON")
                sources = read_json(directory / "log_sources.json")
                if sources.get("schema_version") == "0.2":
                    for suite, rows in cases.items():
                        selected = [r for r in rows if op in r["op_ids"]]
                        for stream in TAGS:
                            text, expected = render_stream(selected, suite, stream)
                            actual = sources[f"{suite}_{stream}"]
                            fallback = actual.get("fallback")
                            if fallback:
                                if suite != "accuracy" or stream != "stdout" or expected["present_cases"]:
                                    raise ValueError("Invalid stream fallback")
                                if fallback != "accuracy_status.log":
                                    raise ValueError("Unknown stream fallback")
                                text = (directory / fallback).read_text(encoding="utf-8")
                                expected["fallback"] = fallback
                            if actual != expected:
                                raise ValueError("Stream provenance disagrees with cases")
                            if (directory / f"{suite}_{stream}.log").read_bytes().decode("utf-8") != text:
                                raise ValueError("Exported stream disagrees with cases")
                for records in sources.values():
                    if isinstance(records, dict):
                        records = records.get("sources", [])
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
