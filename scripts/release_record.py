#!/usr/bin/env python3
"""Write the release record for a precomputed-index release.

Produces two files for release-docs-corpus.yml:
  release-info.json  machine-readable record, attached as a release asset
  release-notes.md   human-readable record, used as the release body

Together the GitHub Releases list is the release log: who released what,
when, from which commit and run, with which upstream doc versions, and the
checksums of the published archives.

Run metadata comes from the default GITHUB_* variables; the workflow passes
the rest (tag, counts, source PR, WCAG ref) through env.
"""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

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
        f"| Released by | @{record['actor']} (run triggered by @{record['triggering_actor']}, `{record['trigger']}`) |",
    ]
    if pr:
        merged_by = f", merged by @{pr['merged_by']}" if pr["merged_by"] else ""
        lines.append(f"| Source PR | [#{pr['number']}]({pr['url']}) {pr['title']}{merged_by} |")
    lines += [
        f"| Commit | {commit} |",
        f"| Build run | {run_url} (attempt {record['run_attempt']}) |",
    ]
    if prev_tag:
        lines.append(
            f"| Changes since {prev_tag} | {server}/{repo}/compare/{prev_tag}...{commit} |"
        )
    lines += [
        f"| Markdown files / chunks | {record['markdown_files']} / {record['chunks']} |",
        f"| Model | {MODEL} (matches the Xenova ONNX used by the extension at query time) |",
        f"| WCAG source | w3c/wcag @ {record['wcag_source_ref']} |",
        "",
        "### Archives",
        "",
        "| File | Size | SHA-256 |",
        "|---|---|---|",
        f"| docs-index.zip | {env('IDX_SIZE')} | `{record['archives']['docs-index.zip']['sha256']}` |",
        f"| docs-precompute.zip | {env('FULL_SIZE')} | `{record['archives']['docs-precompute.zip']['sha256']}` |",
        "",
        "### Upstream documentation versions",
        "",
        "| Source | Commit | Changed since previous release |",
        "|---|---|---|",
    ]
    for u in upstream:
        link = f"[`{u['commit'][:12]}`]({u['repo']}/tree/{u['commit']})" if u["repo"] and u["commit"] else f"`{u['commit'][:12]}`"
        changed = "yes" if u["changed"] else ("no" if prev_tag else "n/a")
        lines.append(f"| {u['framework']} | {link} | {changed} |")
    lines += [
        "",
        "Consumed by `src/services/ragIndexUpdater.ts` in oobee-dev-suite-vscode-extension. "
        "The full record is attached as `release-info.json`.",
    ]
    Path("release-notes.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
