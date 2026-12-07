import csv
import hashlib
import io
import tarfile
import zipfile
from datetime import date

import pytest

from tileops_weekly.common import FILES, read_json, write_json
from tileops_weekly.report import build
from tileops_weekly.sources.ascend import adapter as ascend
from tileops_weekly.validate import validate

FRIDAY = date(2026, 12, 4)
ARCHIVE = "TileOPs-Ascend950-2026-12-04_020000_aaaaaaaa.tar.gz"


def artifact_bytes(folder):
    """Three distinct weights: two fp16 cases and one fp64 case with a different ratio."""
    op = "DemoOp"
    src = folder / "logs_results_2026-12-04_020000"
    sub = src / op
    sub.mkdir(parents=True)
    groups, accuracy = [], {}
    for dtype, values in (("float16", [1, 3]), ("float64", [4])):
        rows = []
        for i, ratio in enumerate(values):
            case = dtype + str(i)
            accuracy[f"manifest/{op}::{case}"] = {"result": "passed", "opname": [op], "params": {}}
            rows.append(
                dict(
                    case_id=case,
                    latency=1,
                    latency_base=ratio,
                    speedup=ratio,
                    workload_config={},
                    selected_source="eager",
                    baseline_measurement_id=case,
                    error_msg=None,
                    base_miss_reason=None,
                )
            )
        groups.append({"op_name": op, "dtype": "torch." + dtype, "result": rows})
    data = {
        k: dict(base=speed, gems=1, shape_count=count, paired_shape_count=count, speedup=speed)
        for k, speed, count in (("fp16", 2, 2), ("fp64", 4, 1))
    }
    write_json(sub / "accuracy_result.json", accuracy)
    write_json(sub / "performance_result.json", {op: {"details": groups}})
    for name in FILES:
        if name.endswith(".log"):
            (sub / name).write_text("case log\n")
    write_json(
        src / "summary.json",
        dict(
            timestamp="2026-12-04 02:00:00",
            total_ops=1,
            env={"tileops": {"commit": "a" * 40}},
            nightly=dict(
                timezone="Asia/Shanghai",
                run_id="500",
                attempt="2",
                commit="a" * 40,
                baseline_release="release",
                complete=True,
            ),
            result={
                op: {
                    "accuracy": dict(
                        total=3,
                        passed=3,
                        failed=0,
                        skipped=0,
                        errors=0,
                        status="Passed",
                        data_file=op + "/accuracy_result.json",
                    ),
                    "performance": dict(
                        status="Passed",
                        data=data,
                        perf_avg=3,
                        data_file=op + "/performance_result.json",
                    ),
                }
            },
        ),
    )
    with (src / "result.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [
                [
                    "No.",
                    "ID",
                    "AccRes",
                    "AccStat(pass/fail/skip)",
                    "PerfRes",
                    "fp16",
                    "fp64",
                    "PerfAvg",
                    "Note",
                ],
                [1, op, "Passed", "3/0/0", "Passed", "2.000", "4.000", "3.000", ""],
            ]
        )
    (src / "result.html").write_text("<p>producer-original</p>")
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w:gz") as tar:
        tar.add(src, arcname=src.name)
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w") as archive:
        archive.writestr(ARCHIVE, tar_bytes.getvalue())
    return zipped.getvalue()


def serve(monkeypatch, data):
    def pages(endpoint, key, params):
        if key == "workflow_runs":
            assert endpoint.endswith("ascend950-nightly.yml/runs")
            assert params["created"] == "2026-12-03T16:00:00+00:00..2026-12-04T15:59:59+00:00"
            return [dict(id=500, run_attempt=2, created_at="2026-12-03T18:00:00Z")]
        assert endpoint == "actions/runs/500/artifacts"
        return [
            dict(
                id=800,
                name=ascend.ARTIFACT,
                expired=False,
                size_in_bytes=len(data),
                digest="sha256:" + hashlib.sha256(data).hexdigest(),
            )
        ]

    monkeypatch.setattr(ascend, "pages", pages)
    monkeypatch.setattr(ascend, "gh", lambda url: data)


def test_weekly_roundtrip_and_tamper(tmp_path, monkeypatch):
    serve(monkeypatch, artifact_bytes(tmp_path))
    raw, report = tmp_path / "input", tmp_path / "output"
    record = ascend.fetch_ascend(raw, FRIDAY)
    assert record["artifact_id"] == 800
    build([raw], report)
    out = report / "runs/execution-1"
    assert validate(report)["valid"]
    assert read_json(out / "execution.json")["case_counts"] == {"accuracy": 3, "performance": 3}
    assert (
        "fp64" in (out / "result.html").read_text(encoding="utf-8")
        and "producer-original" not in (out / "result.html").read_text(encoding="utf-8")
    )
    path = out / "result.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",3.000,", ",2.667,"))
    assert not validate(report)["valid"]
    write_json(raw / "ascend.json", {**record, "attempt": "1"})
    with pytest.raises(ValueError, match="identity"):
        build([raw], tmp_path / "wrong-run")


def test_fetch_rejects_substituted_archive(tmp_path, monkeypatch):
    serve(monkeypatch, artifact_bytes(tmp_path))
    monkeypatch.setattr(ascend, "gh", lambda url: b"wrong")
    with pytest.raises(ValueError, match="digest"):
        ascend.fetch_ascend(tmp_path / "bad", FRIDAY, allow_unavailable=True)


def test_missing_friday_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(ascend, "pages", lambda *args: [])
    record = ascend.fetch_ascend(tmp_path / "missing", FRIDAY)
    assert "2026-12-04" in record["notice"] and "run_id" not in record
    with pytest.raises(ValueError, match="Friday"):
        ascend.fetch_ascend(tmp_path / "invalid", date(2026, 12, 7))


def test_github_access_error_is_distinct_from_missing(tmp_path, monkeypatch):
    def denied(*args):
        raise ascend.GitHubError("HTTP 403")

    monkeypatch.setattr(ascend, "pages", denied)
    assert (
        "could not read"
        in ascend.fetch_ascend(tmp_path / "absent", FRIDAY, allow_unavailable=True)["notice"]
    )
    with pytest.raises(RuntimeError, match="403"):
        ascend.fetch_ascend(tmp_path / "strict", FRIDAY)


def test_reject_archive_link(tmp_path):
    packed = tmp_path / "bad.tar.gz"
    with tarfile.open(packed, "w:gz") as tar:
        entry = tarfile.TarInfo("logs_results_2026-12-04_020000/DemoOp/accuracy_stdout.log")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "/etc/passwd"
        tar.addfile(entry)
    with pytest.raises(ValueError, match="archive member"):
        ascend.unpack(packed, tmp_path / "report")
