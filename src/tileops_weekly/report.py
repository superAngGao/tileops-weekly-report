from __future__ import annotations

import csv
import re
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from .ascend import FORMAT, export_ascend
from .common import CSV_DTYPES, CSV_FIELDS, FILES, arithmetic_mean, read_json, safe_name, write_json
from .parse import normalize
from .render import render_bundle, render_run
from .streams import CAPTURE_SCOPE, TAGS, coverage, fidelity, render_stream


def status(rows):
    states = {r["outcome"] for r in rows}
    if "error" in states:
        return "Error"
    if "failed" in states:
        return "Failed"
    if "passed" in states:
        return "Passed"
    return "Skipped" if rows else "NotFound"


def csv_file(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow([f"{v:.3f}" if isinstance(v, float) else
                             "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                             else v for v in row])


def log_sections(text, pattern):
    lines = text.splitlines(keepends=True)
    starts = [(i, re.match(pattern, line.rstrip())) for i, line in enumerate(lines)]
    starts = [(i, match) for i, match in starts if match]
    out = {}
    for j, (start, match) in enumerate(starts):
        end = starts[j+1][0] if j+1 < len(starts) else len(lines)
        out[match.group(1)] = (''.join(lines[start:end]), start+1, end)
    return out


def export_run(raw: Path, output: Path, label=None):
    model = normalize(raw)
    output.mkdir(parents=True, exist_ok=True)
    evidence = output / "details/raw"
    evidence.mkdir(parents=True)
    for name in ("meta.json", "fetch.json", "bench_results.xml", "test_results.xml",
                 "tileops_benchmarks.log", "tileops_op_test.log", "env.json", "actions-jobs.json"):
        if (raw / name).exists():
            shutil.copyfile(raw / name, evidence / name)
    suites, meta = model["suites"], model["meta"]
    correctness_log = (raw / "tileops_op_test.log").read_text(encoding="utf-8") if (
        raw / "tileops_op_test.log").exists() else ""
    benchmark_log = (raw / "tileops_benchmarks.log").read_text(encoding="utf-8") if (
        raw / "tileops_benchmarks.log").exists() else ""
    file_sections = log_sections(benchmark_log.split("===== profile_run.log summary")[0],
                                 r"=== \[\d+/\d+\] (.+) ===")
    op_sections = log_sections(benchmark_log, r"## ([A-Za-z][A-Za-z0-9_]*Op)")
    acc_lines = correctness_log.splitlines(keepends=True)
    unresolved = [r for r in suites["accuracy"] if not r["op_ids"]]
    summary = {"timestamp": meta.get("date"), "total_duration": None,
               "total_ops": len(model["ops"]), "accuracy_counts": {}, "performance_counts": {},
               "env": {**meta.get("environment", {}), "commit": meta.get("commit"),
                       "run_id": meta.get("run_id"), "candidate": "TileOPs",
                       "latency_unit": "ms (device busy time)",
                       "aggregation": "arithmetic; equal workloads within dtype, equal displayed dtype groups"},
               "result": {}}
    details, csv_rows = {}, []
    for index, (op, spec) in enumerate(sorted(model["ops"].items()), 1):
        directory = safe_name(op)
        dest = output / directory
        dest.mkdir()
        acc = [r for r in suites["accuracy"] if op in r["op_ids"]]
        perf = [r for r in suites["performance"] if op in r["op_ids"]]
        counts = Counter(r["outcome"] for r in acc)
        astat, pstat = status(acc), status(perf)
        notes = [CAPTURE_SCOPE]
        if any(v["missing_cases"] for rows in (acc, perf) for v in coverage(rows).values()):
            notes.append("Some case streams are unavailable; see log_sources.json.")
        if unresolved:
            notes.append(f"{len(unresolved)} global correctness cases remain unassociated; Op coverage is not proven complete.")
        if any(r["attribution"]["method"] != "junit_property" for r in acc):
            notes.append("Includes source-derived test associations; see cases.json.")
        if not acc:
            notes.append("No associated correctness evidence; this does not prove the Op was not tested.")
        if not perf:
            notes.append("No benchmark evidence in this snapshot.")
        acc_detail = {r["id"]: {"params": r["parameters"],
                                "result": "failed" if r["outcome"] == "error" else r["outcome"],
                                "opname": r["op_ids"], "reason": r["reason"]} for r in acc}
        groups = defaultdict(list)
        for row in perf:
            groups[row["dtype"]].append(row)
        data, detail_groups = {}, []
        for dtype, readings in sorted(groups.items()):
            eligible = [r for r in readings if r["speedup"] is not None]
            data[dtype] = {"result": "OK" if eligible else "N/A",
                           "speedup": arithmetic_mean(r["speedup"] for r in eligible),
                           "base": arithmetic_mean(r["baseline"]["metrics"]["device_busy_ms"] for r in eligible),
                           "gems": arithmetic_mean(r["candidate"]["device_busy_ms"] for r in eligible),
                           "shape_count": len(eligible)}
            rows = []
            for r in readings:
                m = r["candidate"]
                b = r["baseline"]["metrics"] if r["baseline"] else {}
                rows.append({"legacy_shape": None, "shape_detail": r["parameters"],
                             "latency": m.get("device_busy_ms"), "latency_base": b.get("device_busy_ms"),
                             "speedup": r["speedup"], "gbps": m["bandwidth_tbs"] * 1000
                             if isinstance(m.get("bandwidth_tbs"), (float, int)) else None,
                             "gbps_base": b["bandwidth_tbs"] * 1000
                             if isinstance(b.get("bandwidth_tbs"), (float, int)) else None,
                             "accuracy": None, "tflops": m.get("tflops"), "utilization": None,
                             "compared_speedup": None, "base_miss_reason": r["ratio_reason"],
                             "time_share": None, "error_msg": r["reason"]})
            detail_groups.append({"op_name": op, "dtype": "torch." + {v: k for k, v in {
                "float16": "fp16", "float32": "fp32", "bfloat16": "bf16", "complex64": "cf64",
                "float8_e4m3fn": "f8-e4m3fn", "float8_e5m2": "f8-e5m2"}.items()}.get(dtype, dtype)
                if dtype != "unknown" and not dtype.startswith("mixed[") else dtype,
                "mode": "kernel", "level": "core", "result": rows})
        average = arithmetic_mean(d["speedup"] for dtype, d in data.items()
                                  if d["speedup"] is not None and dtype in CSV_DTYPES)
        perf_detail = {op: {"result": "passed" if pstat == "Passed" else "skipped" if pstat == "Skipped" else "failed",
                           "reason": ' '.join(notes), "test_case": perf[0]["id"],
                           "details": detail_groups}} if perf else {}
        entry = {"customized": False, "labels": [spec.get("family", "unknown")],
                 "accuracy": {"total": len(acc), "passed": counts["passed"],
                              "failed": counts["failed"] + counts["error"], "skipped": counts["skipped"],
                              "errors": counts["error"], "status": astat, "exit_code": None,
                              "duration": sum(r["duration_s"] or 0 for r in acc),
                              "data_file": f"{directory}/accuracy_result.json", "note": ' '.join(notes),
                              "details_mode": "external"},
                 "performance": {"status": pstat, "exit_code": None,
                                 "duration": sum(r["duration_s"] or 0 for r in perf),
                                 "data_file": f"{directory}/performance_result.json", "data": data,
                                 "reason": ' '.join(notes), "test_case": perf[0]["id"] if perf else None,
                                 "speedup_source": "origin", "details_mode": "external"}}
        write_json(dest / "accuracy_result.json", acc_detail)
        write_json(dest / "performance_result.json", perf_detail)
        write_json(dest / "cases.json", {"accuracy": acc, "performance": perf})
        sources = {"schema_version": "0.2", "accuracy_status": [], "performance_combined": []}
        for suite, readings in (("accuracy", acc), ("performance", perf)):
            for stream in TAGS:
                text, provenance = render_stream(readings, suite, stream)
                (dest / f"{suite}_{stream}.log").write_text(text, encoding="utf-8", newline="\n")
                sources[f"{suite}_{stream}"] = provenance
        # Original stdout emitted by pytest: extract exact matching status lines only.
        identifiers = {r["classname"].replace(".", "/") + ".py::" + r["name"] for r in acc}
        extracted = []
        for n, line in enumerate(acc_lines, 1):
            if any(line.startswith(node + " ") for node in identifiers):
                extracted.append(line)
                sources["accuracy_status"].append({"source": "details/raw/tileops_op_test.log",
                                                    "start_line": n, "end_line": n,
                                                    "scope": "pytest status line; not captured test output"})
        (dest / "accuracy_status.log").write_text(''.join(extracted), encoding="utf-8", newline="\n")
        # Preserve the legacy status-only stdout fallback, never mix it into JUnit capture.
        if sources["accuracy_stdout"]["present_cases"] == 0 and extracted:
            (dest / "accuracy_stdout.log").write_text(''.join(extracted), encoding="utf-8", newline="\n")
            sources["accuracy_stdout"]["fallback"] = "accuracy_status.log"
        combined = []
        module_files = {r["classname"].replace(".", "/") + ".py" for r in perf}
        for file in sorted(module_files):
            if file in file_sections:
                text, start, end = file_sections[file]
                combined.append(text)
                sources["performance_combined"].append({"source": "details/raw/tileops_benchmarks.log",
                    "start_line": start, "end_line": end, "scope": "shared benchmark file", "file": file})
        if op in op_sections:
            text, start, end = op_sections[op]
            combined.append(text)
            sources["performance_combined"].append({"source": "details/raw/tileops_benchmarks.log",
                "start_line": start, "end_line": end, "scope": "operator parameter/measurement table"})
        (dest / "performance_combined.log").write_text(''.join(combined), encoding="utf-8")
        for name in FILES:
            if not (dest / name).exists():
                (dest / name).write_text("", encoding="utf-8")
        write_json(dest / "log_sources.json", sources)
        summary["result"][op] = entry
        details[op] = {"directory": directory, "average": average, "readings": perf}
        csv_rows.append([index, op, astat, f'{counts["passed"]}/{counts["failed"]+counts["error"]}/{counts["skipped"]}',
                         pstat, *(data.get(d, {}).get("speedup") for d in CSV_DTYPES), average, ' '.join(notes)])
    for suite in ("accuracy", "performance"):
        summary[f"{suite}_counts"] = dict(Counter(
            "not_found" if v[suite]["status"] == "NotFound" else v[suite]["status"].lower()
            for v in summary["result"].values()))
    label = label or f'{meta.get("date", "Unknown date")} · {meta.get("gpu", "Unknown device")} · {meta.get("run_id")}'
    execution = {"schema_version": "0.1", "label": label, "run_id": meta.get("run_id"),
                 "source_commit": meta.get("commit", ""), "snapshot_commit": model["fetch"].get("snapshot_commit"),
                 "source_repo": model["fetch"].get("source_repo"),
                 "actual_target": None, "physical_device_uuid": None,
                 "target_note": "Backend runtime identity is not recorded in legacy artifacts",
                 "case_counts": {s: len(rows) for s, rows in suites.items()},
                 "case_outcomes": {s: dict(Counter(r["outcome"] for r in rows)) for s, rows in suites.items()},
                 "unassociated_accuracy": len(unresolved),
                 "source_recovered_accuracy": sum(r["attribution"]["method"] == "source_unique_candidate" for r in suites["accuracy"]),
                 "manifest_matched_performance": sum(r["parameter_status"].startswith("manifest_") for r in suites["performance"]),
                 "coverage_status": "not_proven_complete", "stream_fidelity": fidelity(suites),
                 "stream_coverage": model["stream_coverage"], "stream_scope": CAPTURE_SCOPE,
                 "aggregation": "equal workloads within dtype, equal displayed dtype groups; arithmetic means",
                 "aggregation_method": "arithmetic", "aggregation_dtype_scope": "csv_columns",
                 "legacy_latency_unit": "device_busy_ms", "legacy_gems_field": "TileOPs candidate",
                 "issues": model["fetch"].get("issues", []), "details": "details/cases.json"}
    write_json(output / "summary.json", summary)
    write_json(output / "execution.json", execution)
    write_json(output / "details/cases.json", suites)
    write_json(output / "details/gaps.json", model["gaps"])
    write_json(output / "details/unassociated_accuracy.json", unresolved)
    write_json(output / "details/manifest.json", model["ops"])
    csv_file(output / "result.csv", CSV_FIELDS, csv_rows)
    render_run(output, summary, details, execution)
    return execution


def build(inputs: list[Path], output: Path, labels=None):
    if not inputs:
        raise ValueError("At least one input is required")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Report output must be empty; never overwrite a previous report")
    output.mkdir(parents=True, exist_ok=True)
    if labels and len(labels) != len(inputs):
        raise ValueError("Provide one label per input")
    entries, notices = [], []
    for i, raw in enumerate(inputs):
        execution_id = f"execution-{i+1}"
        relative = f"runs/{execution_id}"
        exporter = export_run
        if (raw / "ascend.json").is_file():
            source = read_json(raw / "ascend.json")
            if source.get("source_format") != FORMAT:
                raise ValueError("Unknown weekly producer")
            if "notice" in source:
                notices.append(source["notice"])
                continue
            exporter = export_ascend
        execution = exporter(raw, output / relative, labels[i] if labels else None)
        entries.append({"execution_id": execution_id, "path": relative,
                        "label": execution["label"], "run_id": execution["run_id"],
                        "source_commit": execution["source_commit"],
                        "unassociated_accuracy": execution["unassociated_accuracy"],
                        "stream_fidelity": execution["stream_fidelity"]})
    if not entries:
        raise ValueError("No input contains a reportable execution")
    write_json(output / "bundle.json", {"schema_version": "0.1", "generated_at": datetime.now(UTC).isoformat(),
                                        "executions": entries, "notices": notices})
    csv_file(output / "executions.csv", list(entries[0]), [list(e.values()) for e in entries])
    render_bundle(output, entries, notices)
    from .validate import validate
    validation = validate(output)
    write_json(output / "validation.json", validation)
    if not validation["valid"]:
        raise ValueError(f"Generated report failed validation: {validation['errors'][:5]}")
    return entries
