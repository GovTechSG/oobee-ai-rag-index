#!/usr/bin/env python3
"""Write the release record for a precomputed-index release.

Produces two files for release-docs-corpus.yml:
  release-info.json  machine-readable record, attached as a release asset
  release-notes.md   human-readable record, used as the release body

Together the GitHub Releases list is the release log: who released what,
when, from which commit and run, with which upstream doc versions, and the
checksums of the published archives.

Run metadata comes from the default GITHUB_* variables; the workflow passes
the rest (tag, counts, source PR, WCAG ref, cache paths) through env.

Sources without a commit to pin are recorded by content hash instead:
  - Oobee DETAILS.md is fetched live from oobee@master, so the record holds
    its source URL and the SHA-256 of the exact file that was indexed.
  - DSS is scraped live, so the record holds the SHA-256 of the scraped
    category files (see dss_content_sha256), the fetch time and the counts.
"""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from build_wcag_index import DETAILS_MD_URL, DSS_BASE_URL

ARCHIVES = ["docs-index.zip", "docs-precompute.zip"]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return ""


def cell(value: str) -> str:
    """Make free text safe inside a markdown table cell."""
    return " ".join(str(value).split()).replace("|", "\\|")


def user(login: str) -> str:
    """Render a GitHub login without @, so the release body pings no one."""
    return f"`{cell(login)}`" if login else "unknown"


def code(value: str) -> str:
    """Render free text (e.g. a PR title) as a code span, so @mentions in it
    don't ping anyone and markdown in it isn't interpreted."""
    return f"`{cell(value).replace('`', chr(39))}`"


def previous_release(current_tag: str) -> str:
    tags = git("tag", "--list", "precompute/*", "--sort=-creatordate").splitlines()
    return next((t for t in tags if t and t != current_tag), "")


def framework_commits(manifest_text: str) -> dict:
    try:
        frameworks = json.loads(manifest_text).get("frameworks", {})
    except (json.JSONDecodeError, AttributeError):
        return {}
    return {name: fw.get("commit", "") for name, fw in frameworks.items()}


def read_sha256(archive: str) -> str:
    sidecar = Path(f"{archive}.sha256")
    return sidecar.read_text().split()[0] if sidecar.exists() else ""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def dss_content_sha256(cache_dir: Path) -> str:
    """SHA-256 over the scraped DSS category files, in file-name order, each
    as `<name>\\0<bytes>\\0`. The cache's manifest.json is left out because it
    carries the fetch time, so the hash only changes when DSS content does."""
    files = sorted(p for p in cache_dir.glob("*.json") if p.name != "manifest.json")
    if not files:
        return ""
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> None:
    tag = env("TAG")
    commit = env("GITHUB_SHA")
    server = env("GITHUB_SERVER_URL", "https://github.com")
    repo = env("GITHUB_REPOSITORY")
    run_url = f"{server}/{repo}/actions/runs/{env('GITHUB_RUN_ID')}"

    sources = yaml.safe_load(Path("config.yaml").read_text()).get("sources", {})
    current = framework_commits(Path("manifest.json").read_text())
    prev_tag = previous_release(tag)
    previous = framework_commits(git("show", f"{prev_tag}:manifest.json")) if prev_tag else {}

    upstream = []
    for name, sha in sorted(current.items()):
        source_repo = (sources.get(name) or {}).get("repo", "")
        before = previous.get(name, "")
        upstream.append({
            "framework": name,
            "repo": source_repo,
            "commit": sha,
            "previous_commit": before,
            "changed": bool(prev_tag) and before != sha,
        })

    # Unpinned sources, from the build's meta.json plus hashes of the exact
    # inputs the builder read.
    meta = read_json(Path(env("INDEX_META", "index-build/meta.json")))
    dss_meta = meta.get("dss") or {}
    details_meta = meta.get("oobeeDetails") or {}
    details_path = Path(env("DETAILS_MD", ".cache/oobee-DETAILS.md"))
    dss_dir = Path(env("DSS_CACHE_DIR", ".cache/dss"))
    unpinned = {
        "oobee_details": {
            "source_url": details_meta.get("sourceUrl") or DETAILS_MD_URL,
            "sha256": file_sha256(details_path),
            "sections": details_meta.get("total_sections"),
            "coverage_rows": details_meta.get("total_coverage_rows"),
        },
        "dss": {
            "source_url": DSS_BASE_URL,
            "fetched_at": dss_meta.get("fetchedAt", ""),
            "content_sha256": dss_content_sha256(dss_dir),
            "categories": dss_meta.get("total_categories"),
            "controls": dss_meta.get("total_controls"),
        },
    }

    record = {
        "tag": tag,
        "released_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit,
        "trigger": env("GITHUB_EVENT_NAME"),
        "actor": env("GITHUB_ACTOR"),
        "triggering_actor": env("GITHUB_TRIGGERING_ACTOR"),
        "source_pr": {
            "number": env("SOURCE_PR_NUMBER"),
            "title": env("SOURCE_PR_TITLE"),
            "url": env("SOURCE_PR_URL"),
            "merged_by": env("SOURCE_PR_MERGED_BY"),
        } if env("SOURCE_PR_NUMBER") else None,
        "run_url": run_url,
        "run_attempt": env("GITHUB_RUN_ATTEMPT"),
        "previous_release": prev_tag or None,
        "model": MODEL,
        "wcag_source_ref": env("WCAG_REF"),
        "markdown_files": env("FILE_COUNT"),
        "chunks": env("CHUNK_COUNT"),
        "archives": {a: {"sha256": read_sha256(a)} for a in ARCHIVES},
        "upstream": upstream,
        "unpinned_sources": unpinned,
    }
    Path("release-info.json").write_text(json.dumps(record, indent=2) + "\n")

    pr = record["source_pr"]
    lines = [
        "Precomputed RAG index snapshot for oobee-dev-suite-vscode-extension.",
        "",
        "### Release record",
        "",
        "| | |",
        "|---|---|",
        f"| Released at (UTC) | {record['released_at']} |",
        f"| Released by | {user(record['actor'])} (run triggered by "
        f"{user(record['triggering_actor'])}, `{cell(record['trigger'])}`) |",
    ]
    if pr:
        merged_by = f", merged by {user(pr['merged_by'])}" if pr["merged_by"] else ""
        lines.append(
            f"| Source PR | [#{cell(pr['number'])}]({cell(pr['url'])}) "
            f"{code(pr['title'])}{merged_by} |"
        )
    lines += [
        f"| Commit | {commit} |",
        f"| Build run | {run_url} (attempt {cell(record['run_attempt'])}) |",
    ]
    if prev_tag:
        lines.append(
            f"| Changes since {cell(prev_tag)} | {server}/{repo}/compare/{prev_tag}...{commit} |"
        )
    lines += [
        f"| Markdown files / chunks | {cell(record['markdown_files'])} / {cell(record['chunks'])} |",
        f"| Model | {MODEL} (matches the Xenova ONNX used by the extension at query time) |",
        f"| WCAG source | w3c/wcag @ {cell(record['wcag_source_ref'])} |",
        "",
        "### Archives",
        "",
        "| File | Size | SHA-256 |",
        "|---|---|---|",
        f"| docs-index.zip | {cell(env('IDX_SIZE'))} | `{record['archives']['docs-index.zip']['sha256']}` |",
        f"| docs-precompute.zip | {cell(env('FULL_SIZE'))} | `{record['archives']['docs-precompute.zip']['sha256']}` |",
        "",
        "### Upstream documentation versions",
        "",
        "| Source | Commit | Changed since previous release |",
        "|---|---|---|",
    ]
    for u in upstream:
        link = f"[`{u['commit'][:12]}`]({u['repo']}/tree/{u['commit']})" if u["repo"] and u["commit"] else f"`{u['commit'][:12]}`"
        changed = "yes" if u["changed"] else ("no" if prev_tag else "n/a")
        lines.append(f"| {cell(u['framework'])} | {link} | {changed} |")

    details, dss = unpinned["oobee_details"], unpinned["dss"]

    def sizes(*pairs: tuple) -> str:
        parts = [f"{n} {label}" for n, label in pairs if n is not None]
        return ", ".join(parts) or "n/a"

    lines += [
        "",
        "### Unpinned sources",
        "",
        "These are fetched live at build time, so they are recorded by content hash.",
        "",
        "| Source | Fetched from | SHA-256 | Size |",
        "|---|---|---|---|",
        f"| Oobee DETAILS.md | {cell(details['source_url'])} | "
        f"`{details['sha256'] or 'n/a'}` | "
        f"{sizes((details['sections'], 'sections'), (details['coverage_rows'], 'coverage rows'))} |",
        f"| DSS control catalogue | {cell(dss['source_url'])} "
        f"(fetched {cell(dss['fetched_at']) or 'n/a'}) | `{dss['content_sha256'] or 'n/a'}` | "
        f"{sizes((dss['categories'], 'categories'), (dss['controls'], 'controls'))} |",
        "",
        "Consumed by `src/services/ragIndexUpdater.ts` in oobee-dev-suite-vscode-extension. "
        "The full record is attached as `release-info.json`.",
    ]
    Path("release-notes.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
