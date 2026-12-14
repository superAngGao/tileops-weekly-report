# TileOPs Weekly Report

An independent, CPU-only consumer of existing [TileOPs Nightly](https://github.com/tile-ai/TileOPs/actions/workflows/nightly.yml) evidence. It fetches published results, joins them to the **exact tested source commit**, and produces operator JSON/CSV files, traceable log excerpts, and an offline HTML report with one tab per input run.

It does **not** run pytest against TileOPs, execute benchmark kernels, allocate GPUs, change clocks, or add another Runner mode. Source files are parsed as YAML/AST data, never imported or executed.

## Quick start

Requires Python 3.11+ and an authenticated [GitHub CLI](https://cli.github.com/) for fetching. Building and validating an already fetched bundle are offline operations. No Torch, TileLang, CUDA, or upstream installation is needed.

```bash
python -m pip install -e .
gh auth status

# Collect every configured source in order, then build and validate one report.
python -m tileops_weekly run --config sources.yml --data-dir data/latest --output reports/latest
```

For NVIDIA-only acquisition or offline rebuilding, the existing commands remain available:

```bash
# Resolve the current published snapshot once, then pin both snapshot and source.
python -m tileops_weekly fetch --output data/nvidia-only
python -m tileops_weekly build --input data/nvidia-only --output reports/nvidia-only
python -m tileops_weekly validate reports/nvidia-only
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

Inputs are rendered in the order supplied. They are separate observations, not pooled performance samples. There is no cross-device global speedup. The Ascend 950 adapter reads the weekly interchange artifact produced by `yyttt6/TileOPs.github.io`.

## What is implemented

- Immutable snapshot resolution; original XML/metadata download; source acquisition at `meta.json.commit`.
- Optional matching Actions artifacts, including original test and benchmark logs. If reruns overwrote an artifact, its XML must match the published XML before its logs are accepted. Expired/inaccessible logs are reported, not fabricated.
- SHA-256 inventory of fetched evidence and integrity verification before report generation.
- JUnit outcomes, failure/skip reasons, benchmark metrics, all available baseline tags, and verification/comparability flags.
- Workload-ID to manifest association, parameter/default reconstruction, simple shape expression resolution, and dtype grouping. More complex expressions are retained symbolically with an explicit completeness marker.
- Conservative correctness attribution from runtime properties first, then the pinned source's Op constructors, selector dictionaries, helper calls, and explicit parameter IDs. Source-derived associations are identified separately from runtime evidence. Ambiguous cases remain visible.
- Fastest **eligible** baseline per workload. Ratios use device busy milliseconds, exclude unverified/noncomparable measurements, and require matching timing/cache preparation. A speedup below 1 does not fail execution.
- Reference-aligned arithmetic means of eligible case speedups within each dtype, then an equal-weight arithmetic mean of the populated dtype columns displayed in the CSV/HTML. Unknown and non-displayed dtypes stay in the JSON/details but do not enter `PerfAvg`. Per-dtype `base` and `gems` are mean device busy times, not sums; mean speedup is the mean of case ratios, not the ratio of mean times.
- Captured JUnit `<system-out>` / `<system-err>` exported separately per Op, with case identity, XML position and shared-case provenance. Availability and log gaps are computed from the input, not the source date or expected Nightly configuration.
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
      accuracy_status.log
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

This is a **reference-shaped package with declared evidence limitations**, not a claim of end-to-end compatibility with unknown external consumers. All six legacy files exist. New Nightly XML with per-case capture supplies the four per-Op stream logs; case headings identify each nonempty excerpt and the captured text is preserved. Shared cases are marked as shared, and unassociated case streams remain in `details/cases.json` and the original XML. Session-level benchmark excerpts remain in `performance_combined.log`.

`log_sources.json` version `0.2` describes each stream as `available`, `partial`, `unavailable`, or `not_applicable`, with present/missing/empty case counts, missing IDs and XML references (zero-based `testcase_index`). An empty XML element is available empty capture; an absent element is unavailable. Repeated stream elements are concatenated in document order. `accuracy_status.log` retains pytest status lines separately. For old XML with no associated stdout elements, `accuracy_stdout.log` keeps the legacy status-only fallback, explicitly marked as a fallback and not as available case capture.

Execution `stream_fidelity=junit_case_streams` means both elements exist for every observed case, **not** complete original process output. Pytest can omit runtime-skip teardown output; disabled capture, session output and forcibly terminated processes have further limits. `details/gaps.json` reports `separate_streams` only for missing case stream elements and `passed_test_capture` only for passing cases missing either element. Old snapshots retain their missing-log gaps.

New reports declare `aggregation_method=arithmetic` and `aggregation_dtype_scope=csv_columns`. Existing reports without these fields remain validatable using the earlier geometric rule. The supplied reference's arithmetic aggregation is now the default; historical geometric reports need rebuilding for comparable averages.

`Passed` means the associated test records passed. It does not establish complete Op coverage, numerical verification of every branch, or a performance win. Unassociated tests and unknown metadata are retained. Read [information gaps](docs/INFORMATION_GAPS.md) before interpreting missing fields.

## Automation

- **CI** runs package tests and lint on pushes/PRs, using synthetic fixtures without GPUs or network test dependencies.
- **Weekly report** is scheduled for Mondays at 12:20 UTC (20:20 Beijing, 21:20 Tokyo). It can also be triggered manually with a snapshot ref. It fetches the latest published snapshot, builds/validates the report, and uploads the full report and evidence as Actions artifacts (90 days). It does not select a run merely because the entire workflow passed; snapshot publication and per-suite evidence are recorded independently.
- The Monday report also looks up the preceding Friday in `Asia/Shanghai` and fetches `ascend950-weekly-results` from `yyttt6/TileOPs.github.io`'s `ascend950-nightly.yml` on `main`. It checks GitHub's artifact digest and the producer's measurement date, run ID, attempt and source commit. An absent/expired package leaves a visible availability notice. Access errors and invalid packages fail the Action while preserving other sources' reports and the diagnostic evidence. An incomplete snapshot is labelled in its tab.

To reproduce a particular Ascend edition alongside a fetched NVIDIA snapshot:

```bash
python -m tileops_weekly fetch-ascend --friday 2026-12-04 --output data/ascend
python -m tileops_weekly build --input data/latest --input data/ascend --output reports/combined
python -m tileops_weekly validate reports/combined
```

The Actions dispatch input `ascend_friday` accepts the same date. For cross-repository download, configure `NIGHTLY_READ_TOKEN` with Actions read access to the source repositories. The fetched tarball, artifact ID and checksums are included under `data/ascend/`. The Ascend tab preserves the producer's per-case baseline identities, device milliseconds, dtype columns and equal-weight dtype average. Its per-operator logs are producer-generated status/timing summaries.

Upstream Actions logs expire (currently 14 days); the published snapshot repository does not retain them. Fetch promptly. A token that can read public Actions artifacts is needed; if a restricted workflow token cannot access them, the report retains available snapshot data and records the missing log source. Use a suitable `GH_TOKEN` for a full fetch.

### Weekly dispatch

GitHub's native schedule remains enabled until the external scheduler has credentials. When switching to external cron, remove the `schedule` block in `weekly.yml` to avoid duplicate reports. The external scheduler calls `workflow_dispatch` on `main`. Its runs and manual runs both appear as `workflow_dispatch` in GitHub Actions. GitHub-hosted runners collect and archive the reports.

On a UTC Linux host with GitHub CLI, Bash, `timeout` and `flock`, install the script and check access under the cron account. Authenticate with `gh` or store a fine-grained token for this repository with Actions read and write access in `~/.config/tileops-weekly-report/token` (mode 600). Keep credentials out of the repository and crontab.

```bash
mkdir -p ~/.local/bin ~/.local/state/tileops-weekly-report
install -m 700 scripts/dispatch-weekly.sh ~/.local/bin/tileops-weekly-report
env -i HOME="$HOME" /bin/bash "$HOME/.local/bin/tileops-weekly-report" --check
```

The check verifies repository access and workflow availability. Only an actual dispatch confirms permission to start the workflow. Install this line once in the scheduler account's crontab. Check `dispatch.log` for the request outcome and GitHub Actions for the resulting run.

```cron
20 12 * * 1 /bin/bash "$HOME/.local/bin/tileops-weekly-report" >> "$HOME/.local/state/tileops-weekly-report/dispatch.log" 2>&1
```

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check src tests
```

Source-specific acquisition, interpretation, export and validation live in `sources/nvidia/` and `sources/ascend/`. Shared `weekly.py` orchestrates collection; `report.py`, `render.py` and `validate.py` assemble and validate the bundle. See [adding a source](docs/SOURCE_ADAPTERS.md) for the internal interface and failure policy. Extend consumer-side resolution before requesting producer changes. Never guess a missing test outcome or infer original stderr from text that merely looks like an error.

