"""Erasure ledger v1: append-only record of every request's lifecycle.

Entry kinds: received, seen, scheduled (batch id + reason code), erased (via erasure|refresh), unresolved.
Phase 5 adds the hash chain and tamper test (E2); the entry format is kept stable for that.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

KINDS = ("received", "seen", "scheduled", "erased", "unresolved")


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    seq: int
    t: float
    req_id: int
    kind: str
    detail: str


class Ledger:
    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    def append(self, t: float, req_id: int, kind: str, detail: str) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown ledger kind {kind!r}")
        self._entries.append(LedgerEntry(len(self._entries), t, req_id, kind, detail))

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def lifecycle(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = defaultdict(list)
        for e in self._entries:
            out[e.req_id].append(e.kind)
        return dict(out)

    def completeness(self, req_ids=None) -> float:
        """Share of requests (all, or the given ids) with received, seen, scheduled and erased entries (E2 precursor)."""
        lc = self.lifecycle()
        if req_ids is not None:
            lc = {i: lc.get(i, []) for i in req_ids}
        if not lc:
            return 1.0
        need = {"received", "seen", "scheduled", "erased"}
        return sum(need <= set(v) for v in lc.values()) / len(lc)
