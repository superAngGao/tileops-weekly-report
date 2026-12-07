"""Synthetic fixtures only. No GPU, upstream import, or network is used."""
import importlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from xml.sax.saxutils import quoteattr

import pytest

from tileops_weekly.common import (
    CSV_FIELDS,
    FILES,
    arithmetic_mean,
    digest,
    geomean,
    read_json,
    write_json,
)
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
    # Dtype means: (2+8)/2=5 and 16. Op mean=(5+16)/2=10.5, not 26/3.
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


def test_legacy_exports_arithmetic_means_logs_and_relocation(evidence, tmp_path):
    output = tmp_path / "report"
    build([evidence, evidence], output, ["first", "second <script>"])
    assert validate(output)["valid"]
    run = output / "runs/execution-1"
    summary = read_json(run / "summary.json")
    assert summary["result"]["FooOp"]["accuracy"]["status"] == "Failed"
    assert summary["result"]["FooOp"]["performance"]["data"]["fp16"]["speedup"] == pytest.approx(5)
    assert '10.500' in (run / "result.csv").read_text()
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
        with pytest.raises(ValueError):
            arithmetic_mean([invalid])
    assert arithmetic_mean([]) is None
    assert arithmetic_mean([0.25, 4]) == pytest.approx(2.125)


def add_streams(evidence):
    for filename in ("test_results.xml", "bench_results.xml"):
        path = evidence / filename
        tree = ET.parse(path)
        for tc in tree.iter("testcase"):
            ET.SubElement(tc, "system-out").text = f'out {tc.get("name")} <script>&\n'
            ET.SubElement(tc, "system-err").text = f'err {tc.get("name")}\n'
        tree.write(path, encoding="utf-8", xml_declaration=True)


def test_junit_stream_export_and_dynamic_gaps(evidence, tmp_path):
    add_streams(evidence)
    output = tmp_path / "report"
    build([evidence], output)
    run = output / "runs/execution-1"
    assert validate(output)["valid"]
    execution = read_json(run / "execution.json")
    assert execution["stream_fidelity"] == "junit_case_streams"
    gaps = {g["id"] for g in read_json(run / "details/gaps.json")}
    assert not {"separate_streams", "passed_test_capture"} & gaps
    assert {"accuracy_association", "runtime_trace"} <= gaps
    for suite in ("accuracy", "performance"):
        stdout = (run / f"FooOp/{suite}_stdout.log").read_text(encoding="utf-8")
        stderr = (run / f"FooOp/{suite}_stderr.log").read_text(encoding="utf-8")
        assert 'out test_' in stdout and 'err test_' not in stdout
        assert 'err test_' in stderr and 'out test_' not in stderr
        assert 'PASSED' not in stdout  # status lines have their own file
    assert 'test_failure' in (run / 'FooOp/accuracy_stderr.log').read_text()
    assert 'test_shared' in (run / 'BarOp/accuracy_stdout.log').read_text()
    assert 'test_global' not in (run / 'FooOp/accuracy_stdout.log').read_text()
    cases = read_json(run / 'details/unassociated_accuracy.json')
    assert 'out test_global' in cases[0]['streams']['system-out']
    sources = read_json(run / 'BarOp/log_sources.json')['accuracy_stdout']
    assert sources['status'] == 'available'
    assert sources['sources'][0]['shared']
    assert sources['sources'][0]['testcase_index'] == 2
    (run / 'FooOp/performance_stderr.log').write_text('tampered')
    assert not validate(output)['valid']


def test_present_empty_missing_and_duplicate_stream_elements(evidence, tmp_path):
    add_streams(evidence)
    path = evidence / 'test_results.xml'
    tree = ET.parse(path)
    cases = list(tree.iter('testcase'))
    cases[0].find('system-out').text = None
    cases[0].find('system-err').text = None
    cases[1].remove(cases[1].find('system-err'))
    # Some JUnit writers emit repeated stream elements; do not silently lose the tail.
    ET.SubElement(cases[2], 'system-out').text = 'second captured segment\n'
    tree.write(path, encoding='utf-8')
    rows = xml_cases(path)
    assert rows[0]['streams'] == {'system-out': '', 'system-err': ''}
    assert rows[1]['streams']['system-err'] is None
    output = tmp_path / 'report'
    build([evidence], output)
    run = output / 'runs/execution-1'
    execution = read_json(run / 'execution.json')
    assert execution['stream_fidelity'] == 'partial'
    assert execution['stream_coverage']['accuracy']['stderr']['missing_cases'] == 1
    assert execution['stream_coverage']['accuracy']['stdout']['empty_cases'] == 1
    assert 'second captured segment' in (run / 'FooOp/accuracy_stdout.log').read_text()
    sources = read_json(run / 'FooOp/log_sources.json')['accuracy_stdout']
    assert sources['sources'][0]['empty']
    gaps = {g['id']: g for g in read_json(run / 'details/gaps.json')}
    assert gaps['passed_test_capture']['missing_cases_by_suite']['accuracy'] == 1
    assert gaps['separate_streams']['missing_cases_by_stream']['performance'] == {'stdout': 0, 'stderr': 0}


def test_empty_capture_is_available_and_not_status_fallback(evidence, tmp_path):
    for filename in ('test_results.xml', 'bench_results.xml'):
        path = evidence / filename
        tree = ET.parse(path)
        for tc in tree.iter('testcase'):
            ET.SubElement(tc, 'system-out')
            ET.SubElement(tc, 'system-err')
        tree.write(path, encoding='utf-8')
    output = tmp_path / 'report'
    build([evidence], output)
    run = output / 'runs/execution-1'
    assert (run / 'FooOp/accuracy_stdout.log').read_text() == ''
    assert 'PASSED' in (run / 'FooOp/accuracy_status.log').read_text()
    assert read_json(run / 'FooOp/log_sources.json')['accuracy_stdout']['status'] == 'available'
    assert read_json(run / 'execution.json')['stream_fidelity'] == 'junit_case_streams'


def test_stream_gap_not_reported_for_complete_passing_cases(evidence):
    add_streams(evidence)
    path = evidence / 'test_results.xml'
    tree = ET.parse(path)
    failed = next(tc for tc in tree.iter('testcase') if tc.find('failure') is not None)
    failed.remove(failed.find('system-err'))
    tree.write(path, encoding='utf-8')
    gaps = {g['id'] for g in normalize(evidence)['gaps']}
    assert 'separate_streams' in gaps and 'passed_test_capture' not in gaps


def test_reference_arithmetic_and_displayed_dtype_scope(evidence, tmp_path):
    # Values copied from the supplied add_rms_norm fp16 reference artifact.
    assert arithmetic_mean([8.942028714091569, 9.936507825049583, 4.2390241647541425,
                            2.817596480320215, 3.668604683902631]) == pytest.approx(5.920752373623628)
    spec = evidence / 'source/src/tileops/manifest/spec/demo.yaml'
    spec.write_text(spec.read_text().replace('float32', 'float64'))
    path = evidence / 'bench_results.xml'
    path.write_text(path.read_text().replace('small-float32', 'small-float64'))
    output = tmp_path / 'report'
    build([evidence], output)
    run = output / 'runs/execution-1'
    data = read_json(run / 'summary.json')['result']['FooOp']['performance']['data']
    assert data['float64']['speedup'] == 16  # retained in details, not a displayed CSV dtype
    assert data['fp16']['base'] == 5 and data['fp16']['gems'] == 1
    import csv
    with (run / 'result.csv').open() as stream:
        row = next(r for r in csv.DictReader(stream) if r['ID'] == 'FooOp')
    assert float(row['PerfAvg']) == 5
    assert validate(output)['valid']


def test_real_pytest_junit_capture_is_exported(evidence, tmp_path):
    probe = tmp_path / 'probe'
    put(probe, 'pytest.ini', '[pytest]\n')
    put(probe, 'test_probe.py', '''
import os
import pytest
@pytest.fixture(autouse=True)
def identify(record_property):
    record_property("op", "FooOp")
def emit():
    os.write(1, b"native stdout\\n")
    os.write(2, b"native stderr\\n")
def test_pass():
    emit()
def test_fail():
    emit()
    assert False, "intentional failure"
def test_skip():
    emit()
    pytest.skip("intentional skip")
''')
    env = {**os.environ, 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    env.pop('PYTEST_ADDOPTS', None)
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-c', 'pytest.ini', '--assert=plain', '-p', 'no:cacheprovider',
         '--capture=fd', '-o', 'junit_logging=out-err', '-o', 'junit_log_passing_tests=true',
         f'--junitxml={evidence / "test_results.xml"}', 'test_probe.py'],
        cwd=probe, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    rows = xml_cases(evidence / 'test_results.xml')
    assert {r['outcome'] for r in rows} == {'passed', 'failed', 'skipped'}
    output = tmp_path / 'report'
    build([evidence], output)
    run = output / 'runs/execution-1'
    for stream in ('stdout', 'stderr'):
        text = (run / f'FooOp/accuracy_{stream}.log').read_text()
        # Some pytest versions repeat capture elements for skips; preserve the source.
        tag = 'system-out' if stream == 'stdout' else 'system-err'
        assert text.count(f'native {stream}') == sum(
            r['streams'][tag].count(f'native {stream}') for r in rows
        )
        assert all(f'native {stream}' in r['streams'][tag] for r in rows)
    assert read_json(run / 'execution.json')['stream_coverage']['accuracy']['stderr']['missing_cases'] == 0
    assert validate(output)['valid']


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
    assert '5.000' in csv_text


def test_missing_ascend_shows_gap_alongside_nv(evidence, tmp_path):
    raw = tmp_path / "missing"
    note = "Ascend 950: no weekly artifact for 2026-12-04."
    write_json(raw / "ascend.json", {"source_format": "ascend950-weekly", "notice": note})
    out = tmp_path / "mixed"
    items = build([evidence, raw], out)
    assert len(items) == 1 and validate(out)["valid"]
    assert note in (out / "result.html").read_text()
