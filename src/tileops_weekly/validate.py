"""Validate bundle structure and links; each adapter validates its own evidence."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import sources
from .common import read_json, relative_path


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"href", "src", "data-src"} and value:
                self.links.append(value)


def validate_links(root: Path, scope: Path | None = None):
    for path in (scope or root).rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for link in parser.links:
            url = urlsplit(link)
            if url.scheme in {"http", "https"} or not url.path:
                continue
            target = (path.parent / unquote(url.path)).resolve()
            if url.scheme or not target.is_relative_to(root.resolve()):
                raise ValueError(f"Unsafe HTML link: {link}")
            if target != (root / "validation.json").resolve() and not target.is_file():
                raise ValueError(f"Broken link in {path.name}: {link}")


def validate(root: Path):
    errors = []
    try:
        bundle = read_json(root / "bundle.json")
        if bundle.get("schema_version") != "0.1" or not bundle.get("executions"):
            raise ValueError("Unsupported/empty bundle")
        identities = set()
        for item in bundle["executions"]:
            if item["execution_id"] in identities:
                raise ValueError("Duplicate execution ID")
            identities.add(item["execution_id"])
            run = relative_path(root, item["path"])
            execution = read_json(run / "execution.json")
            sources.execution_adapter(execution).validate(run, item)
        validate_links(root)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        errors.append(str(exc))
    return {"schema_version": "0.1", "valid": not errors, "errors": errors,
            "meaning": "Artifact consistency only; not a claim of numerical correctness, complete coverage, or complete original streams"}
