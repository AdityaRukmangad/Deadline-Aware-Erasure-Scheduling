"""Tamper-evident erasure ledger (spec E2): append-only, SHA-256 hash-chained.

Entry kinds: received, seen, scheduled (batch id + reason code), erased (via erasure|refresh),
verified (record confirmed absent from every shard after erasure; real-training mode), unresolved.
Each entry stores hash = SHA-256(prev_hash || canonical JSON of (seq, t, req_id, kind, detail)).
Editing, deleting, inserting or reordering any entry breaks `verify()` from that entry on.

Scope note: the chain proves the log was not altered after the fact by someone without the ability to
rewrite the whole chain; anchoring the head hash externally (e.g. publishing it) is what makes rewriting
detectable too. That anchoring is outside this repo.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

KINDS = ("received", "seen", "scheduled", "erased", "verified", "unresolved")
GENESIS = "0" * 64


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    seq: int
    t: float
    req_id: int
    kind: str
    detail: str
    prev_hash: str
    hash: str


def _digest(prev_hash: str, seq: int, t: float, req_id: int, kind: str, detail: str) -> str:
    body = json.dumps([seq, repr(float(t)), int(req_id), kind, detail], separators=(",", ":"))
    return hashlib.sha256((prev_hash + body).encode("utf-8")).hexdigest()


class Ledger:
    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    @property
    def head(self) -> str:
        return self._entries[-1].hash if self._entries else GENESIS

    def append(self, t: float, req_id: int, kind: str, detail: str) -> LedgerEntry:
        if kind not in KINDS:
            raise ValueError(f"unknown ledger kind {kind!r}")
        seq, prev = len(self._entries), self.head
        e = LedgerEntry(seq, float(t), int(req_id), kind, detail, prev, _digest(prev, seq, t, req_id, kind, detail))
        self._entries.append(e)
        return e

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def verify(self) -> tuple[bool, int | None]:
        """Recompute the chain. Returns (ok, index of the first bad entry or None)."""
        prev = GENESIS
        for i, e in enumerate(self._entries):
            if e.seq != i or e.prev_hash != prev or e.hash != _digest(prev, e.seq, e.t, e.req_id, e.kind, e.detail):
                return False, i
            prev = e.hash
        return True, None

    def lifecycle(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = defaultdict(list)
        for e in self._entries:
            out[e.req_id].append(e.kind)
        return dict(out)

    def completeness(self, req_ids=None, require_verified: bool = False) -> float:
        """Share of requests (all, or the given ids) with received, seen, scheduled and erased entries
        (and verified, if required) — E2 audit completeness."""
        lc = self.lifecycle()
        if req_ids is not None:
            lc = {i: lc.get(i, []) for i in req_ids}
        if not lc:
            return 1.0
        need = {"received", "seen", "scheduled", "erased"} | ({"verified"} if require_verified else set())
        return sum(need <= set(v) for v in lc.values()) / len(lc)

    # --- persistence (JSON Lines) -------------------------------------------------------------
    def to_jsonl(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for e in self._entries:
                fh.write(json.dumps(e.__dict__ if hasattr(e, "__dict__") else
                                    {k: getattr(e, k) for k in LedgerEntry.__slots__}) + "\n")

    @classmethod
    def from_jsonl(cls, path) -> "Ledger":
        led = cls()
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                led._entries.append(LedgerEntry(**d))
        return led
