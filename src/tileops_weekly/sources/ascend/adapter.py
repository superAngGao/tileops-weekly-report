"""Read the Ascend 950 producer's weekly interchange package (CPU only)."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import shutil
import sys
import tarfile
import zipfile
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from ...common import DTYPES, FILES, arithmetic_mean, digest, positive, read_json, write_json
from ...github import GitHubError, api, gh
from ...render import render_run
from ...sources import CollectionResult

REPO = "yyttt6/TileOPs.github.io"
WORKFLOW = "ascend950-nightly.yml"
ARTIFACT = "ascend950-weekly-results"
FORMAT = "ascend950-weekly"
BEIJING = ZoneInfo("Asia/Shanghai")
MAX_PACKED = 64 * 1024**2
MAX_EXPANDED = 256 * 1024**2
OP = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ALIASES = {**DTYPES, "float64": "fp64", "complex128": "cf128", "float8_e8m0fnu": "f8-e8m0fnu"}


def pages(endpoint, key, params=None):
    page = 1
    while True:
        query = urlencode({**(params or {}), "per_page": 100, "page": page})
        rows = api(f"repos/{REPO}/{endpoint}?{query}")[key]
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def fetch_ascend(output: Path, friday: date | None = None, *, allow_unavailable=False):
    today = datetime.now(BEIJING).date()
    friday = friday or today - timedelta(days=(today.weekday() - 4) % 7)
    if friday.weekday() != 4:
        raise ValueError("Expected a Friday in Asia/Shanghai")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Fetch output must be empty")
    start = datetime.combine(friday, time.min, BEIJING).astimezone(UTC)
    end = start + timedelta(days=1, seconds=-1)
    result = {"source_format": FORMAT, "repository": REPO, "friday": friday.isoformat()}
    output.mkdir(parents=True, exist_ok=True)
    try:
        runs = pages(
            f"actions/workflows/{WORKFLOW}/runs",
            "workflow_runs",
            {
                "branch": "main",
                "status": "completed",
                "created": f"{start.isoformat()}..{end.isoformat()}",
            },
        )
        artifact_info = download_weekly(runs, output)
    except GitHubError as exc:
        if not allow_unavailable:
            raise
        result["notice"] = (
            f"Ascend 950: could not read the weekly artifact for {friday}. See the fetch step."
        )
        print(f"{result['notice']} {exc}", file=sys.stderr)
    else:
        if artifact_info:
            result.update(artifact_info)
        else:
            result["notice"] = (
                f"Ascend 950: no unexpired weekly artifact for {friday} (Asia/Shanghai)."
            )
    write_json(output / "ascend.json", result)
    return result


def download_weekly(runs, output):
    for run in sorted(runs, key=lambda r: (r["created_at"], r["id"]), reverse=True):
        for artifact in pages(
            f"actions/runs/{run['id']}/artifacts", "artifacts", {"name": ARTIFACT}
        ):
            if artifact["name"] != ARTIFACT or artifact["expired"]:
                continue
            if not 0 < artifact["size_in_bytes"] <= MAX_PACKED:
                raise ValueError("Unexpected weekly artifact size")
            data = gh(f"repos/{REPO}/actions/artifacts/{artifact['id']}/zip")
            if "sha256:" + hashlib.sha256(data).hexdigest() != artifact["digest"]:
                raise ValueError("GitHub weekly artifact digest mismatch")
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                files = archive.infolist()
                if (
                    len(files) != 1
                    or not re.fullmatch(
                        r"TileOPs-Ascend950-[0-9-]+_[0-9]+_[0-9a-f]{8}\.tar\.gz", files[0].filename
                    )
                    or files[0].file_size > MAX_PACKED
                ):
                    raise ValueError("Expected one Ascend weekly tarball")
                packed = archive.read(files[0])
            (output / "weekly.tar.gz").write_bytes(packed)
            return dict(
                run_id=str(run["id"]),
                attempt=str(run["run_attempt"]),
                artifact_id=artifact["id"],
                artifact_digest=artifact["digest"],
                archive_name=files[0].filename,
                archive_sha256=hashlib.sha256(packed).hexdigest(),
            )
    return None


def unpack(archive, output):
    """Copy only expected producer data and plain logs. Render all HTML locally."""
    seen = set()
    root = None
    size = 0
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if root is None:
                root = parts[0]
            if (
                not re.fullmatch(r"logs_results_[0-9-]+_[0-9]+", root)
                or parts[0] != root
                or member.name in seen
                or len(seen) >= 20000
            ):
                raise ValueError("Unexpected weekly archive layout")
            seen.add(member.name)
            tail = parts[1:]
            if member.isdir() and (not tail or len(tail) == 1 and OP.fullmatch(tail[0])):
                continue
            if not member.isfile() or not (
                tail in (["summary.json"], ["result.csv"], ["result.html"])
                or len(tail) == 2
                and OP.fullmatch(tail[0])
                and tail[1] in FILES
            ):
                raise ValueError(f"Unexpected weekly archive member: {member.name!r}")
            size += member.size
            if size > MAX_EXPANDED or member.size > MAX_PACKED:
                raise ValueError("Weekly archive exceeds ingestion limits")
            if tail == ["result.html"]:
                continue
            target = output.joinpath(*tail)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                shutil.copyfileobj(tar.extractfile(member), f)


def same_mean(actual, reference):
    return actual == reference or (
        positive(actual) and positive(reference) and math.isclose(actual, reference, rel_tol=1e-10)
    )


def read_run(folder, source):
    summary = read_json(folder / "summary.json")
    nightly = summary["nightly"]
    stamp = datetime.strptime(summary["timestamp"], "%Y-%m-%d %H:%M:%S")
    expected_name = f"TileOPs-Ascend950-{stamp:%Y-%m-%d_%H%M%S}_{nightly['commit'][:8]}.tar.gz"
    if (
        source["archive_name"] != expected_name
        or source["repository"] != REPO
        or not isinstance(nightly["complete"], bool)
        or str(nightly["run_id"]) != source["run_id"]
        or str(nightly["attempt"]) != source["attempt"]
        or nightly["timezone"] != "Asia/Shanghai"
        or stamp.date().isoformat() != source["friday"]
        or not re.fullmatch(r"[0-9a-f]{40}", nightly["commit"])
        or summary["env"]["tileops"]["commit"] != nightly["commit"]
    ):
        raise ValueError("Ascend producer/run identity mismatch")
    with (folder / "result.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if (
            fields[:5] != ["No.", "ID", "AccRes", "AccStat(pass/fail/skip)", "PerfRes"]
            or fields[-2:] != ["PerfAvg", "Note"]
            or len(fields) != len(set(fields))
        ):
            raise ValueError("Unexpected Ascend CSV header")
        csv_rows = list(reader)
    columns = fields[5:-2]
    table = {r["ID"]: r for r in csv_rows}
    if (
        set(table) != set(summary["result"])
        or len(table) != len(csv_rows)
        or len(table) != summary["total_ops"]
    ):
        raise ValueError("Ascend operator counts disagree")
    details = {}
    counts = {"accuracy": 0, "performance": 0}
    for op, entry in summary["result"].items():
        if not OP.fullmatch(op):
            raise ValueError("Invalid Ascend operator ID")
        dest = folder / op
        if any(not (dest / n).is_file() for n in FILES):
            raise ValueError(f"Missing Ascend evidence for {op}")
        for suite in counts:
            if entry[suite]["data_file"] != f"{op}/{suite}_result.json":
                raise ValueError("Ascend detail path disagrees with operator")
        accuracy = read_json(dest / "accuracy_result.json")
        groups = read_json(dest / "performance_result.json")[op]["details"]
        outcomes = Counter(row["result"] for row in accuracy.values())
        acc, perf = entry["accuracy"], entry["performance"]
        if (
            any(row["opname"] != [op] for row in accuracy.values())
            or acc["total"] != len(accuracy)
            or acc["passed"] != outcomes["passed"]
            or acc["skipped"] != outcomes["skipped"]
            or acc["failed"] != outcomes["failed"]
            or acc["errors"] != outcomes["error"] + outcomes["not_found"]
        ):
            raise ValueError("Ascend accuracy counts disagree")
        readings, dtype_means = [], {}
        seen = set()
        for group in groups:
            dtype = group["dtype"].removeprefix("torch.")
            column = ALIASES.get(dtype, dtype)
            if group["op_name"] != op or column in dtype_means or column not in columns:
                raise ValueError("Duplicate or missing Ascend dtype column")
            ratios, measured, paired_bases = [], [], []
            for row in group["result"]:
                case = row["case_id"]
                node = f"manifest/{op}::{case}"
                if (
                    node in seen
                    or node not in accuracy
                    or accuracy[node]["params"] != row["workload_config"]
                ):
                    raise ValueError("Ascend accuracy/performance case mismatch")
                seen.add(node)
                speed, latency, base = row["speedup"], row["latency"], row["latency_base"]
                if any(t is not None and not positive(t) for t in (latency, base)):
                    raise ValueError("Invalid Ascend device time")
                if latency is not None:
                    measured.append(latency)
                if latency is not None and base is not None:
                    if not same_mean(speed, base / latency) or not row["baseline_measurement_id"]:
                        raise ValueError("Ascend speedup disagrees with paired device times")
                    ratios.append(speed)
                    paired_bases.append(base)
                elif speed is not None:
                    raise ValueError("Ascend speedup without paired device times")
                outcome = accuracy[node]["result"]
                if outcome == "passed" and speed is None:
                    outcome = "skipped" if latency is not None else "error"
                readings.append(
                    dict(
                        workload_id=case,
                        dtype=dtype,
                        outcome=outcome,
                        candidate={"device_busy_ms": latency},
                        baseline={"tag": row["selected_source"]} if base else None,
                        speedup=speed,
                        parameter_status="producer manifest",
                        ratio_reason=row["error_msg"] or row["base_miss_reason"],
                    )
                )
            avg = arithmetic_mean(ratios)
            dtype_means[column] = avg
            data = perf["data"][column]
            if (
                not same_mean(avg, data["speedup"])
                or len(ratios) != data["paired_shape_count"]
                or len(measured) != data["shape_count"]
                or not same_mean(data["gems"], arithmetic_mean(measured))
                or not same_mean(data["base"], arithmetic_mean(paired_bases))
            ):
                raise ValueError("Ascend dtype average disagrees with case ratios")
        avg = arithmetic_mean(v for v in dtype_means.values() if v is not None)
        if (
            seen != set(accuracy)
            or set(perf["data"]) != set(dtype_means)
            or not same_mean(avg, perf["perf_avg"])
        ):
            raise ValueError("Ascend operator average or case identities disagree")
        for col, value in [(c, dtype_means.get(c)) for c in columns] + [("PerfAvg", avg)]:
            if table[op][col] != ("" if value is None else f"{value:.3f}"):
                raise ValueError(f"Ascend CSV differs from measurements for {op}/{col}")
        if (
            table[op]["AccRes"] != acc["status"]
            or table[op]["PerfRes"] != perf["status"]
            or table[op]["AccStat(pass/fail/skip)"]
            != f"{acc['passed']}/{acc['failed'] + acc['errors']}/{acc['skipped']}"
        ):
            raise ValueError("Ascend CSV differs from reported outcomes")
        counts["accuracy"] += len(accuracy)
        counts["performance"] += len(readings)
        details[op] = {"directory": op, "average": avg, "readings": readings}
    return summary, details, counts, columns


def export_ascend(raw, folder, label):
    source = read_json(raw / "ascend.json")
    archive = raw / "weekly.tar.gz"
    if digest(archive) != source["archive_sha256"]:
        raise ValueError("Fetched weekly archive has changed")
    folder.mkdir(parents=True)
    unpack(archive, folder)
    summary, details, counts, columns = read_run(folder, source)
    n = summary["nightly"]
    execution = {
        **source,
        "source_commit": n["commit"],
        "baseline_release": n["baseline_release"],
        "complete": n["complete"],
        "case_counts": counts,
        "unassociated_accuracy": 0,
        "stream_fidelity": "producer-generated case status and timing logs",
        "label": label or f"Ascend 950 · {source['friday']} · {n['run_id']}",
    }
    write_json(folder / "execution.json", execution)
    notice = ("Ascend 950 producer measurements. Each case uses its fastest eligible baseline. "
              "PerfAvg gives each available dtype mean equal weight. Logs contain producer-generated "
              "case status and device timings.")
    if not execution["complete"]:
        notice += " The producer marked this snapshot incomplete."
    render_run(folder, summary, details, execution, columns=columns, notice=notice)
    return execution


def collect(config, output_dir):
    options = dict(config)
    friday = options.pop("friday", None)
    if options:
        raise ValueError(f"Unknown Ascend options: {sorted(options)}")
    result = fetch_ascend(output_dir, date.fromisoformat(str(friday)) if friday else None)
    return CollectionResult(output_dir, "unavailable" if result.get("notice") else "ready",
                            result.get("notice"))


def matches_input(raw):
    return (raw / "ascend.json").is_file()


def input_notice(raw):
    source = read_json(raw / "ascend.json")
    if source.get("source_format") != FORMAT:
        raise ValueError("Unknown weekly producer")
    return source.get("notice")


def export(raw, output_dir, label=None):
    return export_ascend(raw, output_dir, label)


def validate(run, item):
    summary = read_json(run / "summary.json")
    execution = read_json(run / "execution.json")
    _, _, counts, _ = read_run(run, execution)
    if (counts != execution["case_counts"] or execution["source_commit"] != summary["nightly"]["commit"]
            or execution["complete"] != summary["nightly"]["complete"]
            or execution["baseline_release"] != summary["nightly"]["baseline_release"]
            or item["source_commit"] != execution["source_commit"] or item["run_id"] != execution["run_id"]):
        raise ValueError("Ascend execution metadata disagrees with evidence")


def register_commands(commands):
    parser = commands.add_parser("fetch-ascend", help="Fetch a Friday Ascend 950 weekly artifact")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-unavailable", action="store_true")
    parser.add_argument("--friday", type=date.fromisoformat, help="Beijing report date (latest Friday by default)")
    parser.set_defaults(handler=_fetch_command)


def _fetch_command(args):
    return fetch_ascend(args.output, args.friday, allow_unavailable=args.allow_unavailable)
