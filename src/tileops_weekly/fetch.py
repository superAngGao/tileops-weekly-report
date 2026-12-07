"""Fetch immutable evidence via gh; source files are read as data, never imported."""
from __future__ import annotations

import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

from .common import digest, relative_path, write_json

SNAPSHOT_FILES = ["meta.json", "bench_results.xml", "test_results.xml", "coverage.xml",
                  "nightly-vs-baseline.json", "regressions.json"]
ARTIFACT_FILES = {"bench_results.xml", "test_results.xml", "tileops_benchmarks.log",
                  "tileops_op_test.log", "env.json", "bench_coverage.md"}


class GitHubError(RuntimeError):
    """GitHub CLI failed to retrieve the requested evidence."""


def gh(endpoint: str, *, raw=False) -> bytes:
    args = ["gh", "api", endpoint]
    if raw:
        args += ["-H", "Accept: application/vnd.github.raw+json"]
    result = subprocess.run(args, capture_output=True, timeout=300, check=False)
    if result.returncode:
        raise GitHubError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def api(endpoint: str):
    return json.loads(gh(endpoint))


def unpack_source(data: bytes, root: Path) -> int:
    count = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        total = 0
        for info in archive.infolist():
            if info.is_dir():
                continue
            # GitHub zipballs wrap the checkout in one top-level directory.
            parts = info.filename.split("/", 1)
            if len(parts) != 2:
                continue
            name = parts[1]
            path = relative_path(root, name)
            if not name.endswith((".py", ".yaml", ".toml", ".yml")):
                continue
            if not name.startswith(("src/tileops/manifest/", "tests/", "benchmarks/",
                                    "workloads/", "scripts/", ".github/workflows/")) and name not in {
                "pyproject.toml", "conftest.py"
            }:
                continue
            total += info.file_size
            if info.file_size > 10_000_000 or total > 150_000_000:
                raise ValueError("Source archive exceeds ingestion limits")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Source symlinks are not accepted")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(info))
            count += 1
    return count


def fetch(output: Path, *, snapshot_repo="tile-ai/TileOPs-nightly", ref="snapshots",
          source_repo="tile-ai/TileOPs", logs=True) -> dict:
    for repo in (snapshot_repo, source_repo):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValueError("Expected owner/repo")
    if not re.fullmatch(r"[A-Za-z0-9_. /-]+", ref) or ".." in ref:
        raise ValueError("Invalid snapshot ref")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Fetch output must be empty; use a new directory for each snapshot")
    output.mkdir(parents=True, exist_ok=True)
    from urllib.parse import quote
    revision = api(f"repos/{snapshot_repo}/commits/{quote(ref, safe='')}")["sha"]
    index = {"schema_version": 1, "snapshot_repo": snapshot_repo, "snapshot_commit": revision,
             "source_repo": source_repo, "issues": [], "artifacts": [], "files": {}}
    tree = api(f"repos/{snapshot_repo}/git/trees/{revision}")
    available = {item["path"] for item in tree["tree"]}
    for name in SNAPSHOT_FILES:
        if name in available:
            (output / name).write_bytes(gh(
                f"repos/{snapshot_repo}/contents/{name}?ref={revision}", raw=True))
    if not (output / "meta.json").exists():
        raise ValueError("Snapshot has no meta.json")
    meta = json.loads((output / "meta.json").read_bytes())
    commit, run_id = meta.get("commit", ""), str(meta.get("run_id", ""))
    if not re.fullmatch(r"[a-fA-F0-9]{40}", commit) or not run_id.isdigit():
        raise ValueError("Snapshot must identify a full source commit and numeric run ID")
    index.update(source_commit=commit, run_id=run_id)
    source_zip = gh(f"repos/{source_repo}/zipball/{commit}")
    index["source_files"] = unpack_source(source_zip, output / "source")
    if logs:
        try:
            run = api(f"repos/{source_repo}/actions/runs/{run_id}")
            if run["head_sha"] != commit:
                raise ValueError("Actions run commit does not match snapshot")
            write_json(output / "actions-run.json", run)
            jobs = api(f"repos/{source_repo}/actions/runs/{run_id}/jobs?per_page=100")
            write_json(output / "actions-jobs.json", jobs)
            artifacts = api(f"repos/{source_repo}/actions/runs/{run_id}/artifacts?per_page=100")
            for artifact in artifacts["artifacts"]:
                if artifact["name"] not in {f"tileops_benchmark_{run_id}", f"tileops_op_test_{run_id}"}:
                    continue
                index["artifacts"].append(artifact)
                if artifact["expired"]:
                    index["issues"].append(f"Expired artifact: {artifact['name']}")
                    continue
                data = gh(f"repos/{source_repo}/actions/artifacts/{artifact['id']}/zip")
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    # Reruns overwrite artifacts. Never mix them with another snapshot attempt.
                    xml = "bench_results.xml" if "benchmark" in artifact["name"] else "test_results.xml"
                    if xml not in archive.namelist() or not (output / xml).exists() or (
                        archive.read(xml).strip() != (output / xml).read_bytes().strip()
                    ):
                        index["issues"].append(f"Rejected artifact with different XML: {artifact['name']}")
                        continue
                    for info in archive.infolist():
                        # Preserve published XML; logs require an exact XML match above.
                        if (info.filename in ARTIFACT_FILES and info.file_size <= 100_000_000
                                and not info.filename.endswith(".xml")):
                            (output / info.filename).write_bytes(archive.read(info))
        except (RuntimeError, ValueError) as exc:
            index["issues"].append(f"Optional Actions evidence unavailable: {exc}")
    for path in sorted(output.rglob("*")):
        if path.is_file():
            index["files"][path.relative_to(output).as_posix()] = digest(path)
    write_json(output / "fetch.json", index)
    return index
