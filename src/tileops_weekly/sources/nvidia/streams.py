"""Export captured JUnit text without claiming complete process/phase logs."""
from __future__ import annotations

import json

TAGS = {"stdout": "system-out", "stderr": "system-err"}
XML_FILES = {"accuracy": "test_results.xml", "performance": "bench_results.xml"}
CAPTURE_SCOPE = (
    "JUnit testcase capture only; session output, disabled capture, forcibly terminated "
    "processes and pytest runtime-skip teardown output may be absent."
)


def coverage(rows):
    result = {}
    for stream, tag in TAGS.items():
        present = sum(r["streams"][tag] is not None for r in rows)
        result[stream] = {
            "status": "not_applicable" if not rows else "available" if present == len(rows)
                      else "partial" if present else "unavailable",
            "total_cases": len(rows), "present_cases": present,
            "missing_cases": len(rows) - present,
            "empty_cases": sum(r["streams"][tag] == "" for r in rows),
        }
    return result


def fidelity(suites):
    rows = [r for cases in suites.values() for r in cases]
    statuses = {v["status"] for v in coverage(rows).values()}
    if not rows:
        return "not_applicable"
    if statuses == {"available"}:
        return "junit_case_streams"
    return "unavailable" if statuses == {"unavailable"} else "partial"


def render_stream(rows, suite, stream):
    """Return a log and provenance, including a source for present empty XML nodes."""
    tag = TAGS[stream]
    meta = {**coverage(rows)[stream], "scope": CAPTURE_SCOPE, "sources": [],
            "missing_case_ids": []}
    parts = []
    for row in rows:
        text = row["streams"][tag]
        if text is None:
            meta["missing_case_ids"].append(row["id"])
            continue
        meta["sources"].append({
            "source": f"details/raw/{XML_FILES[suite]}",
            "case_id": row["id"], "testcase_index": row["junit_index"],
            "element": tag, "empty": text == "", "op_ids": row["op_ids"],
            "shared": len(row["op_ids"]) > 1,
        })
        if text:
            # JSON quoting keeps a malicious/multiline case name out of the log structure.
            parts.append(f'===== JUnit case {json.dumps(row["id"], ensure_ascii=False)} / {stream} =====\n')
            parts.append(text)
            if not text.endswith("\n"):
                parts.append("\n")
    return ''.join(parts), meta
