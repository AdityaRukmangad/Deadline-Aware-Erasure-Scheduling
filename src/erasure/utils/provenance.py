"""Run provenance: git commit, working-tree state, environment. Saved with every result."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

_PACKAGES = ("numpy", "scipy", "pyyaml", "erasure")


def _git(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_commit(cwd: Path | None = None) -> str:
    """Full commit hash of HEAD, or 'unknown' outside a git checkout."""
    return _git(["rev-parse", "HEAD"], cwd) or "unknown"


def git_dirty(cwd: Path | None = None) -> bool | None:
    """True if tracked files have uncommitted changes; None if git is unavailable."""
    status = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    return None if status is None else bool(status)


def package_versions() -> dict[str, str]:
    versions = {}
    for pkg in _PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def run_metadata(cwd: Path | None = None) -> dict:
    return {
        "git_commit": git_commit(cwd),
        "git_dirty": git_dirty(cwd),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
    }
