"""Replayable log source: a Trace as JSON Lines, ordered by seen time (arrival order at the controller).

Line 1 is a header {"type": "header", "S", "horizon", "meta"}; then one line per event:
{"type": "request", "req_id", "t_event", "t_seen", "shard", "delta"} or {"type": "refresh", "t_start"}.
The format is Kafka-compatible in spirit (one JSON record per message); reading it back yields an
identical Trace, so simulate() on a replayed log reproduces results exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

from erasure.stream.events import Request, Trace

FORMAT_VERSION = 1


def write_trace(trace: Trace, path: str | Path) -> None:
    events = [(r.t_seen, 1, {"type": "request", "req_id": r.req_id, "t_event": r.t_event, "t_seen": r.t_seen,
                             "shard": r.shard, "delta": r.delta}) for r in trace.requests]
    events += [(t, 0, {"type": "refresh", "t_start": t}) for t in trace.refresh_starts]
    events.sort(key=lambda e: (e[0], e[1], e[2].get("req_id", -1)))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "header", "version": FORMAT_VERSION, "S": trace.S, "horizon": trace.horizon,
                             "meta": trace.meta}) + "\n")
        for _, _, rec in events:
            fh.write(json.dumps(rec) + "\n")


def read_trace(path: str | Path) -> Trace:
    with open(path, encoding="utf-8") as fh:
        header = json.loads(fh.readline())
        if header.get("type") != "header" or header.get("version") != FORMAT_VERSION:
            raise ValueError("not a trace log (bad header or version)")
        reqs, refreshes = [], []
        for line in fh:
            rec = json.loads(line)
            if rec["type"] == "request":
                reqs.append(Request(rec["req_id"], rec["t_event"], rec["t_seen"], rec["shard"], rec["delta"]))
            elif rec["type"] == "refresh":
                refreshes.append(rec["t_start"])
            else:
                raise ValueError(f"unknown record type {rec['type']!r}")
    reqs.sort(key=lambda r: r.req_id)
    return Trace(requests=tuple(reqs), refresh_starts=tuple(sorted(refreshes)), horizon=header["horizon"],
                 S=header["S"], meta=header.get("meta", {}))
