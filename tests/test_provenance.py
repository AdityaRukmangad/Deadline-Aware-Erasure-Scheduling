import re

from erasure.utils.provenance import git_commit, run_metadata


def test_git_commit_format():
    c = git_commit()
    assert c == "unknown" or re.fullmatch(r"[0-9a-f]{40}", c)


def test_metadata_has_package_versions():
    meta = run_metadata()
    assert "numpy" in meta["packages"]
