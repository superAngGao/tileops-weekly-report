# TileOPs Weekly Report

An independent, CPU-only consumer of existing [TileOPs Nightly](https://github.com/tile-ai/TileOPs/actions/workflows/nightly.yml) evidence. It fetches published results, joins them to the **exact tested source commit**, and produces operator JSON/CSV files, traceable log excerpts, and an offline HTML report with one tab per input run.

It does **not** run pytest against TileOPs, execute benchmark kernels, allocate GPUs, change clocks, or add another Runner mode. Source files are parsed as YAML/AST data, never imported or executed.

## Quick start

Requires Python 3.11+ and an authenticated [GitHub CLI](https://cli.github.com/) for fetching. Building and validating an already fetched bundle are offline operations. No Torch, TileLang, CUDA, or upstream installation is needed.

```bash
python -m pip install -e .
gh auth status

# Resolve the current published snapshot once, then pin both snapshot and source.
python -m tileops_weekly fetch --output data/latest
python -m tileops_weekly build --input data/latest --output reports/latest
python -m tileops_weekly validate reports/latest
```

Open `reports/latest/result.html` locally. Download links and navigation work without a web server. Output directories must be empty; use a new directory for every build to avoid mixing old and new files.

For a reproducible historical run:

```bash
python -m tileops_weekly fetch \
  --ref a548d9b8d5dd50d450872be72d451efcb1384fa3 \
  --output data/2026-12-04
python -m tileops_weekly build \
  --input data/2026-12-04 --input data/another-run \
  --label "H200 / first run" --label "Second published run" \
  --output reports/comparison
```

Inputs are rendered in the order supplied. They are separate observations, not pooled performance samples. There is no cross-device global speedup. Other producers can add an ingestion adapter later; this first release consumes TileOPs' existing Nightly format.

## What is implemented

- Immutable snapshot resolution; original XML/metadata download; source acquisition at `meta.json.commit`.
- Optional matching Actions artifacts, including original test and benchmark logs. If reruns overwrote an artifact, its XML must match the published XML before its logs are accepted. Expired/inaccessible logs are reported, not fabricated.
- SHA-256 inventory of fetched evidence and integrity verification before report generation.
- JUnit outcomes, failure/skip reasons, benchmark metrics, all available baseline tags, and verification/comparability flags.
- Workload-ID to manifest association, parameter/default reconstruction, simple shape expression resolution, and dtype grouping. More complex expressions are retained symbolically with an explicit completeness marker.
- Conservative correctness attribution from runtime properties first, then the pinned source's Op constructors, selector dictionaries, helper calls, and explicit parameter IDs. Source-derived associations are identified separately from runtime evidence. Ambiguous cases remain visible.
- Fastest **eligible** baseline per workload. Ratios use device busy milliseconds, exclude unverified/noncomparable measurements, and require matching timing/cache preparation. A speedup below 1 does not fail execution.
- Equal-workload geometric means within each dtype, followed by equal-dtype geometric means. Unknown dtype groups stay visible but are excluded from the Op aggregate.
- Reference-shaped per-Op JSON and 19-column CSV, complete file inventory, portable relative paths, standalone execution pages, per-Op detail pages, search/filter controls, and multi-run tabs.
- Package validation of identities, counts, aggregation, required files, log references, and HTML links.

## Output contract

```text
reports/latest/
  result.html
  bundle.json
  executions.csv
  validation.json
  runs/execution-1/
    execution.json
    summary.json
    result.csv
    result.html
    <Op>/
      accuracy_result.json
      accuracy_stdout.log
      accuracy_stderr.log
      performance_result.json
      performance_stdout.log
      performance_stderr.log
      performance_combined.log
      log_sources.json
      cases.json
      details.html
    details/
      cases.json
      gaps.json
      unassociated_accuracy.json
      manifest.json
      raw/
```

Correctness JSON remains `case-key -> {params, result, opname, reason}`. Performance JSON remains `Op -> {result, reason, test_case, details}`. Summary retains `timestamp`, `total_duration`, `total_ops`, `accuracy_counts`, `performance_counts`, `env`, and `result`. `gems` is retained as a compatibility field naming the **TileOPs candidate**, not FlagGems. Details retain all baseline identities.

CSV columns are:

```text
No.,ID,AccRes,AccStat(pass/fail/skip),PerfRes,fp16,fp32,bf16,cf64,int16,int32,int8,uint8,int64,bool,f8-e4m3fn,f8-e5m2,PerfAvg,Note
```

Legacy `latency`/`latency_base` mean **device busy ms**; native latency metrics remain in normalized records. `gbps` is decimal **GB/s**, converted from TB/s. Summary `total_duration` and per-Op `exit_code` are null when not directly established by the source. Per-Op durations are sums of associated testcase wall times, not an invented isolated session duration. Op-status counts and globally deduplicated case counts are different quantities.

This is a **reference-shaped package with declared evidence limitations**, not a claim of end-to-end compatibility with unknown external consumers. In particular, the original requirement for separate stdout/stderr cannot be fully satisfied from legacy merged logs. All six legacy files exist; unavailable streams are empty and explicitly declared unavailable in `log_sources.json`/`execution.json`. Merged source excerpts go in `performance_combined.log`, never masquerade as separated streams, and identify their original line ranges and shared scope.

`Passed` means the associated test records passed. It does not establish complete Op coverage, numerical verification of every branch, or a performance win. Unassociated tests and unknown metadata are retained. Read [information gaps](docs/INFORMATION_GAPS.md) before interpreting missing fields.

## Automation

- **CI** runs package tests and lint on pushes/PRs, using synthetic fixtures without GPUs or network test dependencies.
- **Weekly report** can be dispatched with a snapshot ref and also runs Mondays at 01:00 UTC (09:00 Asia/Shanghai). It fetches the latest published snapshot, builds/validates the report, and uploads the full report and evidence as Actions artifacts (90 days). It does not select a run merely because the entire workflow passed; snapshot publication and per-suite evidence are recorded independently.
- The initial job consumes one snapshot. Use repeatable `--input` locally for multiple runs/devices. Long-term database/history regression detection, third-party producer adapters, and automatic Pages publication are not part of this first release.

Upstream Actions logs expire (currently 14 days); the published snapshot repository does not retain them. Fetch promptly. A token that can read public Actions artifacts is needed; if a restricted workflow token cannot access them, the report retains available snapshot data and records the missing log source. Use a suitable `GH_TOKEN` for a full fetch.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check src tests
```

The implementation separates acquisition (`fetch.py`), pinned-source enrichment (`source.py`), normalization (`parse.py`), export (`report.py`), rendering (`render.py`), and validation (`validate.py`). Extend consumer-side resolution before requesting producer changes. Never guess a missing test outcome or infer original stderr from text that merely looks like an error.

