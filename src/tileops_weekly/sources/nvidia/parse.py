from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from ...common import digest, number, positive, read_json, relative_path
from .source import SourceIndex
from .streams import coverage


def xml_cases(path: Path):
    if not path.exists():
        return []
    data = path.read_bytes()
    if len(data) > 100_000_000 or b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
        raise ValueError("Unsupported or oversized XML")
    rows = []
    identities = Counter()
    for junit_index, tc in enumerate(ET.fromstring(data).iter("testcase")):
        name, classname = tc.get("name", ""), tc.get("classname", "")
        case_id = classname + "::" + name
        identities[case_id] += 1
        props, duplicates = {}, []
        for p in tc.iter("property"):
            key = p.get("name")
            if key in props:
                duplicates.append(key)
            props[key] = p.get("value", "")
        state, reason = "passed", None
        for tag, outcome in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")):
            elem = tc.find(tag)
            if elem is not None:
                state = outcome
                reason = elem.text or elem.get("message") or tag
                break
        rows.append({"id": case_id, "classname": classname, "name": name,
                     "outcome": state, "reason": reason, "duration_s": number(tc.get("time")),
                     "properties": props, "duplicate_properties": duplicates,
                     "op_ids": list(dict.fromkeys(filter(None, (props.get("ops") or
                                       props.get("op", "")).split(",")))),
                     "junit_index": junit_index,
                     "streams": {tag: ''.join(e.text or "" for e in tc.findall(tag))
                                 if tc.findall(tag) else None
                                 for tag in ("system-out", "system-err")}})
    for row in rows:
        row["duplicate_identity"] = identities[row["id"]] > 1
        if row["duplicate_identity"]:
            # Retain all results instead of silently overwriting a mapping key.
            row["source_case_id"] = row["id"]
    seen = Counter()
    for row in rows:
        seen[row["id"]] += 1
        if row["duplicate_identity"]:
            row["id"] += f"#duplicate-{seen[row['id']]}"
    return rows


def measurement(props, tag):
    prefix = tag + "_"
    result = {}
    for key, value in props.items():
        if key.startswith(prefix):
            metric = key[len(prefix):]
            result[metric] = number(value) if number(value) is not None else value
    return result


def blocked(metrics):
    return bool(metrics.get("unverified")) or str(metrics.get("no_ratio", "")).lower() in {
        "true", "1"
    }


def performance(row):
    props = row["properties"]
    candidate = measurement(props, "tileops")
    tags = sorted({key.removesuffix("_device_busy_ms") for key in props
                   if key.endswith("_device_busy_ms")} - {"tileops", "baseline"})
    if not tags and positive(number(props.get("baseline_device_busy_ms"))):
        tags = ["baseline"]
    comparisons = []
    for tag in tags:
        baseline = measurement(props, tag)
        reasons = []
        if row["outcome"] != "passed":
            reasons.append("benchmark did not pass")
        if row["duplicate_identity"] or row["duplicate_properties"]:
            reasons.append("duplicate measurement identity/properties")
        if len(row["op_ids"]) != 1:
            reasons.append("multiple or unknown Ops: XML cannot disambiguate measurements")
        if blocked(candidate) or blocked(baseline):
            reasons.append("upstream marks unverified/noncomparable")
        if not positive(candidate.get("device_busy_ms")) or not positive(baseline.get("device_busy_ms")):
            reasons.append("missing/nonpositive busy time")
        if not candidate.get("timing") or candidate.get("timing") != baseline.get("timing"):
            reasons.append("missing or different timing protocol")
        if not candidate.get("l2_flush") or candidate.get("l2_flush") != baseline.get("l2_flush"):
            reasons.append("missing or different cache preparation")
        comparisons.append({"tag": props.get("baseline_tag", tag) if tag == "baseline" else tag,
                            "metrics": baseline, "eligible": not reasons,
                            "ratio": baseline["device_busy_ms"] / candidate["device_busy_ms"]
                            if not reasons else None, "reasons": reasons})
    eligible = [b for b in comparisons if b["eligible"]]
    best = min(eligible, key=lambda b: b["metrics"]["device_busy_ms"]) if eligible else None
    return {"candidate": candidate, "baselines": comparisons, "baseline": best,
            "speedup": best["ratio"] if best else None,
            "ratio_reason": None if best else "No eligible comparable baseline; see comparisons",
            "verification_basis": "Nightly success plus unverified/no_ratio properties; not a new check"}


def normalize(raw: Path):
    meta = read_json(raw / "meta.json")
    source = SourceIndex(raw / "source")
    fetch = read_json(raw / "fetch.json") if (raw / "fetch.json").exists() else {}
    if fetch.get("source_commit") and fetch["source_commit"] != meta.get("commit"):
        raise ValueError("Source commit and snapshot commit differ")
    for name, expected in fetch.get("files", {}).items():
        path = relative_path(raw, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Fetched evidence was modified or removed: {name}")
    suites = {"accuracy": xml_cases(raw / "test_results.xml"),
              "performance": xml_cases(raw / "bench_results.xml")}
    for suite, cases in suites.items():
        for row in cases:
            if row["op_ids"]:
                row["attribution"] = {"method": "junit_property"}
                row["parameters"] = {}
                row["parameter_status"] = "not_exported"
            else:
                ops, provenance, params = source.associate(row["classname"], row["name"])
                row.update(op_ids=ops, attribution=provenance, parameters=params,
                           parameter_status="source_selector" if params else "unresolved")
            row["unknown_op_ids"] = [op for op in row["op_ids"] if op not in source.ops]
            row["op_ids"] = [op for op in row["op_ids"] if op in source.ops]
            if suite == "performance":
                match = re.search(r"\[(.*)\]$", row["name"])
                row["workload_id"] = match.group(1) if match else None
                params, status, dtype = ({}, "unresolved", "unknown")
                if len(row["op_ids"]) == 1:
                    params, status, dtype = source.parameters(row["op_ids"][0], row["workload_id"])
                row.update(parameters=params, parameter_status=status, dtype=dtype)
                row.update(performance(row))
    unresolved = [r for r in suites["accuracy"] if not r["op_ids"]]
    gaps = [
        {"id": "accuracy_association", "category": "consumer_resolution_pending",
         "count": len(unresolved), "message": "Unassociated cases include framework tests and unsupported source patterns; not automatically an upstream data loss."},
        {"id": "performance_parameters", "category": "consumer_resolution_pending",
         "count": sum(r["parameter_status"] == "unresolved" for r in suites["performance"]),
         "message": "Workload IDs not uniquely resolved from the pinned manifest need an additional consumer-side adapter."},
        {"id": "runtime_trace", "category": "source_not_preserved",
         "message": "Source-derived associations describe test intent; all per-call outcomes, branch traces and multi-check errors are not serialized."},
    ]
    stream_coverage = {suite: coverage(rows) for suite, rows in suites.items()}
    missing_streams = {suite: {stream: info["missing_cases"] for stream, info in streams.items()}
                       for suite, streams in stream_coverage.items()}
    if any(n for counts in missing_streams.values() for n in counts.values()):
        gaps.append({"id": "separate_streams", "category": "source_not_preserved",
                     "missing_cases_by_stream": missing_streams,
                     "message": "Some testcase stream elements are absent from JUnit. Merged session logs do not restore them; an absent element is not an empty captured stream."})
    missing_passed = {suite: sum(r["outcome"] == "passed" and
                                any(v is None for v in r["streams"].values()) for r in rows)
                      for suite, rows in suites.items()}
    if any(missing_passed.values()):
        gaps.append({"id": "passed_test_capture", "category": "source_not_preserved",
                     "missing_cases_by_suite": missing_passed,
                     "message": "Some passing cases have no exported stdout or stderr element. No output content is inferred."})
    for suite, name in (("accuracy", "test_results.xml"), ("performance", "bench_results.xml")):
        if not (raw / name).exists():
            gaps.append({"id": f"missing_{suite}", "category": "source_unavailable",
                         "message": f"{name} is absent; no successful result inferred"})
    if not source.ops:
        raise ValueError("Pinned manifest is missing; fetch source evidence first")
    return {"schema_version": 1, "meta": meta, "fetch": fetch, "ops": source.ops,
            "suites": suites, "gaps": gaps, "stream_coverage": stream_coverage}
