# Independent source adapters

This interface belongs to the report consumer. Upstream contributors keep their own repositories, workflows, filenames, test methods and publication schedules. They do not need to import this package or implement an API. Each adapter translates the evidence its upstream actually publishes.

## Execution and configuration

```bash
python -m tileops_weekly run --config sources.yml --data-dir data/current --output reports/current
```

The Action invokes this command once. `sources.yml` is an ordered list, currently containing NVIDIA and Ascend. Collection is sequential; each entry gets its own evidence directory. After collection, exports are validated and assembled in the same order into HTML tabs. Reusing an adapter with different options is supported. No upstream code is imported or executed.

```yaml
schema_version: 1
sources:
  - id: nvidia
    adapter: nvidia
    options:
      ref: snapshots
    options_from_env:
      ref: SNAPSHOT_REF
  - id: ascend
    adapter: ascend
    options_from_env:
      friday: ASCEND_FRIDAY
```

Each `id` is unique and names a subdirectory. `adapter` selects a module from the static registry, not an arbitrary import path. `options` are interpreted only by that adapter. `options_from_env` overrides individual options when the named variable is nonempty. Optional `label` overrides the HTML tab label. Configuration errors are rejected before acquisition begins. Evidence and report directories must be empty and must not overlap.

## Adding another upstream

1. Add `src/tileops_weekly/sources/<name>/` with its acquisition, interpretation and export code and tests. Module structure inside the directory is the contributor's choice.
2. Register its module in `sources.ADAPTERS` and add an entry to `sources.yml`. The workflow does not need another acquisition step.
3. Implement these consumer-side functions:

| Interface | Responsibility |
| --- | --- |
| `collect(config, output_dir) -> CollectionResult` | Fetch evidence into the supplied empty directory. Return `ready`, or `unavailable` with a reason when the requested edition is not published/retained. Raise for access, integrity or interpretation errors. |
| `export(raw, output, label) -> dict` | Build one standalone execution from saved evidence, without fetching again. Return the execution metadata used in the bundle. |
| `validate(run, item)` | Validate that source's exported files, counts and provenance; raise on inconsistency. |
| `matches_input(raw) -> bool` | Identify historical evidence directories that have no collection receipt. |
| `input_notice(raw) -> str or None` | Recover an availability notice from such historical evidence. |
| `register_commands(subparsers)` | Optionally register source-specific acquisition commands; a no-op is valid. |
| `FORMAT` | Unique `execution.json.source_format` value used when validating an existing export. NVIDIA retains `None` for compatibility with its older exports. |

`CollectionResult` contains `evidence_dir`, `status` and optional `notice`. Its directory must be the supplied `output_dir`. It carries acquisition state, not a test pass/fail result. The coordinator owns `source.json`; adapters must not use that filename for upstream evidence.

The execution dictionary includes `label`, `run_id`, `source_commit`, `unassociated_accuracy` and `stream_fidelity`. Each execution contains `execution.json`, `summary.json`, `result.csv`, `result.html`, and the six per-operator JSON/log files described in the README. Source extensions and documented unknown values remain visible. Shared assembly does not recalculate source averages or pretend that producer-generated summaries are original stdout/stderr. New adapters should reuse the reference-shaped contract while explicitly validating their own evidence semantics.

## Failure handling and replay

`data/current/<id>/source.json` records the adapter, optional label, and `ready`, `unavailable` or `failed` state. `data/current/collection.json` inventories all collection attempts. Source-owned metadata, checksums and downloaded files remain alongside the receipt.

- A missing edition is `unavailable`: show a notice and continue. If another source is reportable, this alone does not fail the Action.
- An acquisition/export/validation error is a failure: continue other sources, retain raw evidence, omit the invalid execution and record the failure in the bundle. The `run` command exits nonzero, so a partial report cannot appear as a fully successful Action.
- If no execution is reportable, write `failures.json` and fail. Artifact upload runs even after failure.
- Interrupts are not swallowed. Configuration or shared assembly errors fail the invocation.

The original `fetch`, `fetch-ascend`, `build` and `validate` commands remain available. Rebuild healthy saved inputs offline with:

```bash
python -m tileops_weekly build --input data/current/nvidia --input data/current/ascend --output reports/replay
```

`build` stays strict about invalid exports by default. Programmatic callers can use `build(..., continue_on_error=True)` for the same partial-report behavior as `run`. Old inputs without receipts are still recognized. Report paths, JSON/CSV fields, arithmetic aggregation and per-source log semantics are preserved by this refactor; receipts are additional acquisition metadata.
