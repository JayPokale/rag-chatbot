"""Single source of truth for project authorship, version, and build metadata.

Everything user-facing that names the project, its author, or its build reads from HERE
(About page via /health, the API banner, startup logs, Docker labels). Change it in one
place. All of this is TRANSPARENT and intended to be read — there is no hidden behaviour.

Build stamp: `build_date` and `git_commit` are best-effort. In a git checkout they are read
live from git; in a built/deployed artifact they are read from an optional `_build_stamp.py`
written at build time (see scripts/stamp_build.py), falling back to "unknown" so nothing
ever crashes for lack of a stamp.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache

from .config import ROOT

PROJECT_NAME = "GST RAG Chatbot"
AUTHOR = "Jay Pokale"
WEBSITE = "https://jaypokale.me"
COPYRIGHT = "© Jay Pokale"
LICENSE_NAME = "Proprietary — All Rights Reserved (see LICENSE)"


@lru_cache(maxsize=1)
def get_version() -> str:
    """Project version. Prefers installed package metadata, falls back to the pyproject
    literal so it works from a bare source tree too."""
    try:
        from importlib.metadata import version as _v
        return _v("gst-rag")
    except Exception:
        return "0.2.0"


@lru_cache(maxsize=1)
def git_commit() -> str:
    """Short git commit hash, or a build-time stamp, or 'unknown'. Never raises."""
    try:
        from ._build_stamp import GIT_COMMIT  # written by scripts/stamp_build.py at build
        if GIT_COMMIT:
            return GIT_COMMIT
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


@lru_cache(maxsize=1)
def build_date() -> str:
    """Build/commit date (ISO). From the build stamp if present, else the HEAD commit
    date, else 'unknown'. Never raises. (No live clock — keeps it reproducible.)"""
    try:
        from ._build_stamp import BUILD_DATE
        if BUILD_DATE:
            return BUILD_DATE
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["git", "log", "-1", "--format=%cs"],
            cwd=ROOT, capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def build_info() -> dict:
    """Everything the About page / /health / startup banner needs, in one dict."""
    return {
        "project": PROJECT_NAME,
        "version": get_version(),
        "author": AUTHOR,
        "website": WEBSITE,
        "copyright": COPYRIGHT,
        "license": LICENSE_NAME,
        "build_date": build_date(),
        "git_commit": git_commit(),
        "backend_version": get_version(),
    }


def banner() -> str:
    """One-line human banner for startup logs and CLIs."""
    i = build_info()
    return (f"{i['project']} v{i['version']} — {i['copyright']} · {i['website']} "
            f"· build {i['build_date']} ({i['git_commit']})")
