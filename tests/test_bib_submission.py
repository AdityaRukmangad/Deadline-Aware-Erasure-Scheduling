from erasure.viz.bib_submission import strip_verify


def test_strips_only_verify_notes():
    bib = ("@article{a,\n  title = {X},\n  doi = {10/1}, note = {VERIFY year}\n}\n"
           "@article{b,\n  title = {Y},\n  note = {Extended version}\n}\n% Entries with VERIFY need a check\n")
    out = strip_verify(bib)
    assert "VERIFY" not in out.split("\n", 1)[1]
    assert "doi = {10/1}" in out and "note = {Extended version}" in out
