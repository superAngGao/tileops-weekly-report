"""Authenticated GitHub transport shared by source adapters."""
import json
import subprocess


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
