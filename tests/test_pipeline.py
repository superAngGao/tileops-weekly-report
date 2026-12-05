"""Synthetic fixtures only. No GPU, upstream import, or network is used."""
import importlib
import io
import json
import math
import shutil
import zipfile
from xml.sax.saxutils import quoteattr

import pytest

from tileops_weekly.common import CSV_FIELDS, FILES, digest, geomean, read_json, write_json
from tileops_weekly.fetch import unpack_source
from tileops_weekly.parse import normalize, performance, xml_cases
from tileops_weekly.report import build
from tileops_weekly.source import SourceIndex
from tileops_weekly.validate import validate


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def xml_case(name, props=None, child="", classname="tests.ops.test_demo"):
    properties = ''.join(f'<property name={quoteattr(k)} value={quoteattr(str(v))}/>'
                         for k, v in (props or {}).items())
    return (f'<testcase classname={quoteattr(classname)} name={quoteattr(name)} time="0.2">'
            f'<properties>{properties}</properties>{child}</testcase>')


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path / "input"
    write_json(root / "meta.json", {"commit": "a"*40, "run_id": "123", "date": "2026-12-04",
                                   "gpu": "Synthetic", "environment": {"gpu": "Synthetic"}})
    spec = """
FooOp:
  family: synthetic
  signature:
    forall: {N: Dim, T: DType}
    params: {dim: {type: int, default: -1}}
    inputs: {input: {shape: '[N]', dtype: T}}
  workloads:
    - {N: 16, label: small, dtype_cases: [{T: float16}, {T: float32}]}
    - {N: 32, label: large, dtype_cases: [{T: float16}]}
BarOp:
  family: synthetic
  signature: {forall: {}, params: {}, inputs: {}}
  workloads: []
"""
    put(root, "source/src/tileops/manifest/spec/demo.yaml", spec)
    put(root, "source/tests/ops/test_demo.py", '''
raise RuntimeError("THIS SOURCE MUST NEVER BE EXECUTED")
from tileops.demo import FooOp, BarOp
_OPS = {"foo": FooOp, "bar": BarOp}
def _check(kind):
    _OPS[kind]()
def test_select(op_kind):
    _check(op_kind)
def test_shared():
    _check("foo")
    _check("bar")
def _make(name):
    import tileops.demo as demo
    return getattr(demo, name)()
def test_named(name):
    _make(name)
def test_global():
    assert True
''')
    acc = xml_case("test_select[foo]", child="") + xml_case("test_global")
    acc += xml_case("test_shared", {"op": "FooOp", "ops": "FooOp,BarOp"})
    acc += xml_case("test_failure", {"op": "FooOp"}, '<failure message="bad">&lt;script&gt;bad&lt;/script&gt;</failure>')
    put(root, "test_results.xml", '<testsuites><testsuite>' + acc + '</testsuite></testsuites>')
    rows = []
    # Dtype means: sqrt(2*8)=4 and 16. Op mean=sqrt(4*16)=8, not cbrt(256).
    for name, ratio in [("small-float16", 2), ("large-float16", 8), ("small-float32", 16)]:
        props = {"op": "FooOp", "tileops_device_busy_ms": 1, "tileops_timing": "events",
                 "tileops_l2_flush": "none", "torch_device_busy_ms": ratio,
                 "torch_timing": "events", "torch_l2_flush": "none",
                 "untrusted_tag": '<script>alert("x")</script>'}
        rows.append(xml_case(f"test_bench[{name}]", props, classname="benchmarks.ops.bench_demo"))
    put(root, "bench_results.xml", '<testsuite>' + ''.join(rows) + '</testsuite>')
    put(root, "tileops_op_test.log", 'tests/ops/test_demo.py::test_select[foo] PASSED\n')
    put(root, "tileops_benchmarks.log", '=== [1/1] benchmarks/ops/bench_demo.py ===\ncombined stdout and stderr\n'
        '===== profile_run.log summary =====\n## FooOp\nparameter table\n')
    return root


def test_source_reconstruction_never_executes(evidence):
    index = SourceIndex(evidence / "source")
    ops, provenance, params = index.associate("tests.ops.test_demo", "test_select[foo]")
    assert ops == ["FooOp"]
    assert params == {"op_kind": "foo"}
    assert provenance["method"] == "source_unique_candidate"
    assert index.associate("tests.ops.test_demo", "test_named[BarOp]")[0] == ["BarOp"]
    # Calling the same helper with two selectors must not silently keep only the first.
    assert index.associate("tests.ops.test_demo", "test_shared")[0] == []
    assert index.associate("tests.ops.test_demo", "test_global")[0] == []
    params, status, dtype = index.parameters("FooOp", "small-float16")
    assert params["inputs"]["input"] == {"shape": [16], "dtype": "float16"}
    assert params["arguments"]["dim"] == -1
    assert status == "manifest_resolved" and dtype == "fp16"


def test_legacy_exports_geomeans_logs_and_relocation(evidence, tmp_path):
    output = tmp_path / "report"
    build([evidence, evidence], output, ["first", "second <script>"])
    assert validate(output)["valid"]
    run = output / "runs/execution-1"
    summary = read_json(run / "summary.json")
    assert summary["result"]["FooOp"]["accuracy"]["status"] == "Failed"
    assert summary["result"]["FooOp"]["performance"]["data"]["fp16"]["speedup"] == pytest.approx(4)
    assert '8.000' in (run / "result.csv").read_text()
    execution = read_json(run / "execution.json")
    assert execution["case_counts"]["accuracy"] == 4  # shared case counted once globally
    assert execution["unassociated_accuracy"] == 1
    for op in ("FooOp", "BarOp"):
        assert all((run / op / f).is_file() for f in FILES)
    assert (run / "FooOp/performance_stdout.log").read_text() == ""
    assert (run / "FooOp/performance_stderr.log").read_text() == ""
    assert "combined stdout and stderr" in (run / "FooOp/performance_combined.log").read_text()
    assert "test_select[foo] PASSED" in (run / "FooOp/accuracy_stdout.log").read_text()
    assert 'second &lt;script&gt;' in (output / "result.html").read_text(encoding="utf-8")
    relocated = tmp_path / "relocated"
    shutil.copytree(output, relocated)
    assert validate(relocated)["valid"]
    (relocated / "runs/execution-1/FooOp/accuracy_result.json").write_text('{}')
    assert not validate(relocated)["valid"]


def test_ineligible_baselines_and_fastest_choice(evidence):
    row = normalize(evidence)["suites"]["performance"][0]
    props = row["properties"]
    props.update(fast_device_busy_ms="0.25", fast_timing="events", fast_l2_flush="none",
                 slow_device_busy_ms="10", slow_timing="events", slow_l2_flush="none")
    assert performance(row)["speedup"] == 0.25  # slower than baseline is still a passed test
    props["fast_no_ratio"] = "True"
    assert performance(row)["baseline"]["tag"] == "torch"
    props["tileops_unverified"] = "No numerical oracle"
    assert performance(row)["speedup"] is None


def test_missing_suite_not_fabricated(evidence, tmp_path):
    (evidence / "test_results.xml").unlink()
    build([evidence], tmp_path / "report")
    s = read_json(tmp_path / "report/runs/execution-1/summary.json")
    assert s["result"]["FooOp"]["accuracy"]["status"] == "NotFound"


def test_duplicate_measurement_not_silently_averaged(evidence):
    path = evidence / "bench_results.xml"
    row = xml_case("same", {"op": "FooOp"}, classname="benchmarks.ops.bench_demo")
    path.write_text('<testsuite>' + row + row + '</testsuite>')
    rows = xml_cases(path)
    assert len({r['id'] for r in rows}) == 2
    assert all(r["duplicate_identity"] for r in rows)


def test_xml_entities_rejected(tmp_path):
    path = tmp_path / "evil.xml"
    path.write_text('<!DOCTYPE x [<!ENTITY a "x">]><testsuite/>')
    with pytest.raises(ValueError, match="Unsupported"):
        xml_cases(path)


@pytest.mark.parametrize("name", ["root/../escape.py", "root/tests/../../../escape.py"])
def test_archive_traversal_rejected(tmp_path, name):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(name, "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        unpack_source(buf.getvalue(), tmp_path / "source")


def test_evidence_integrity(evidence):
    write_json(evidence / "fetch.json", {"source_commit": "a"*40,
        "files": {"test_results.xml": digest(evidence / "test_results.xml")}})
    with (evidence / "test_results.xml").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="modified"):
        normalize(evidence)


def test_aggregation_rejects_invalid_values():
    assert geomean([]) is None
    assert geomean([0.25, 4]) == pytest.approx(1)
    for invalid in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            geomean([invalid])


def test_contract_columns():
    assert len(CSV_FIELDS) == 19
    assert CSV_FIELDS[-2:] == ["PerfAvg", "Note"]


def test_fetch_rejects_logs_overwritten_by_rerun(tmp_path, monkeypatch):
    fetcher = importlib.import_module("tileops_weekly.fetch")
    source = io.BytesIO()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("checkout/src/tileops/manifest/spec/demo.yaml", "{}")
    artifact = io.BytesIO()
    with zipfile.ZipFile(artifact, "w") as archive:
        archive.writestr("bench_results.xml", "<testsuite name='different attempt'/>")
        archive.writestr("tileops_benchmarks.log", "This log must not be admitted")
    meta = {"commit": "a"*40, "run_id": "123"}

    def fake_api(endpoint):
        if "/commits/" in endpoint:
            return {"sha": "b"*40}
        if "/git/trees/" in endpoint:
            return {"tree": [{"path": p} for p in ("meta.json", "bench_results.xml")]}
        if "/jobs?" in endpoint:
            return {"jobs": []}
        if "/artifacts?" in endpoint:
            return {"artifacts": [{"name": "tileops_benchmark_123", "id": 456, "expired": False}]}
        return {"head_sha": "a"*40}

    def fake_gh(endpoint, raw=False):
        if "/zipball/" in endpoint:
            return source.getvalue()
        if endpoint.endswith("/zip"):
            return artifact.getvalue()
        if "meta.json" in endpoint:
            return json.dumps(meta).encode()
        return b"<testsuite/>"

    monkeypatch.setattr(fetcher, "api", fake_api)
    monkeypatch.setattr(fetcher, "gh", fake_gh)
    result = fetcher.fetch(tmp_path / "fetched")
    assert "Rejected artifact" in result["issues"][0]
    assert not (tmp_path / "fetched/tileops_benchmarks.log").exists()


def test_unknown_dtype_not_folded_into_op_average(evidence, tmp_path):
    path = evidence / "bench_results.xml"
    text = path.read_text()
    text = text.replace('test_bench[small-float32]', 'test_bench[unknown-workload]')
    path.write_text(text)
    build([evidence], tmp_path / "report")
    assert validate(tmp_path / "report")["valid"]
    csv_text = (tmp_path / "report/runs/execution-1/result.csv").read_text()
    assert '4.000' in csv_text
