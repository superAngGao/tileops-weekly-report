"""Shared synthetic evidence; no upstream code is executed."""
from xml.sax.saxutils import quoteattr

import pytest

from tileops_weekly.common import write_json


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
