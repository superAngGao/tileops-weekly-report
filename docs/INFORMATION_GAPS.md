# Information sources and remaining work

The source boundary is **the tested source commit + published snapshot + matching Actions artifacts/logs**. An absent XML field is not automatically lost information or an upstream defect.

Every report includes machine-readable `details/gaps.json`, unresolved cases, per-case attribution/parameter provenance, and per-Op log references. `validation.json` validates artifact consistency, not source completeness or numerical correctness.

## Implementable in this consumer

| Information | Source / implementation |
| --- | --- |
| Public Op names and signatures | Manifest YAML at `meta.json.commit`. |
| Benchmark workload IDs, dtype choices, parameters and defaults | Exact case ID + manifest row/dtype case; simple expressions are resolved, complex expressions stay explicit. Benchmark log parameter tables are retained as additional evidence. |
| Correctness attribution omitted by JUnit | Test parameter IDs, imported Op names, selector dictionaries, and helper calls in the pinned source. Attribution remains source-declared rather than runtime-observed. |
| Public/framework tests | Preserve globally, even when no single Op applies; never distribute a whole file to every Op it imports. |
| Per-Op reports, geomeans, CSV/JSON and HTML | Derived from normalized existing observations; no new tests needed. |
| Useful per-Op logs | Extract actual status lines, shared benchmark-file sections, and Op tables; identify source files, line ranges and shared scope. |
| Historical source reconstruction | Use each snapshot's exact source commit, not today's main. |

Unsupported AST patterns, unresolved symbolic expressions, explicit multi-Op test associations, and source-only parameters are consumer extension tasks. The first release deliberately leaves ambiguous matches unresolved. It does not claim that all such cases require upstream modifications. Dtype/shape reconstruction describes the declared workload, not tensor contents or an unrecorded runtime mutation.

## Information not faithfully recoverable from legacy sources

These are candidates for a discussion with the upstream maintainers; this repository does not modify their tests.

1. **Separate original benchmark stdout/stderr.** The existing launcher redirects stderr to stdout. Once merged without stream labels, reliable separation cannot be reconstructed. A producer could retain two streams or emit tagged events while preserving the same test execution.
2. **Captured passing-test output that was never exported.** Default pytest capture can consume stdout/stderr without writing it into JUnit or the uploaded transcript. Empty report stream files mean unavailable, not proof of silence. Producer-side capture export would be needed if retaining that output is mandatory.
3. **Complete runtime verification traces.** Source can establish a test's intended Op associations, but cannot reconstruct unrecorded branch execution, intermediate results, all `check()` calls, or per-call numerical error. Legacy correctness properties hold one Op/check record; benchmark XML can list several Ops while exposing the first candidate's measurements. Do not infer additional successful measurements from a list of Op names.
4. **Unrecorded physical device/backend identity.** Current metadata identifies model, stack and clocks, but does not consistently provide physical UUID or actual serving target. The report leaves these null rather than using a display label as evidence.

Expired or inaccessible Actions artifacts are classified as **source unavailable**, separately from data never preserved and consumer resolution work. A later rerun can overwrite an artifact; an XML mismatch makes the artifact ineligible for that snapshot. The same run ID alone is insufficient.

## Format limitations to resolve with consumers

- Six legacy per-Op files are always created on successful report finalization. Unavailable separate streams are empty, with reasons in metadata; merged excerpts have their own extra `.log` file. This preserves filenames without asserting full stream fidelity.
- Exact source-run wall duration and per-Op process exit codes are not inferred from sums of testcase times. Unknown values are null.
- `accuracy` in a performance detail is null when the source does not give a numeric error value. Eligibility can use Nightly's existing success/`unverified`/`no_ratio` policy, but cannot invent a numerical error.
- Performance history comparison requires compatible environments, timing methods and workloads; this first release displays separate run tabs and does not synthesize regression verdicts.
- No external consuming project's parser was supplied. This release validates the documented reference shapes and internal consistency, not an untested external integration.

