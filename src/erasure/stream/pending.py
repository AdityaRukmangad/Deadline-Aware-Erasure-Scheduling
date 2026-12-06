"""Pending-request store: the controller's keyed state (keyed by shard).

O(log n) access to the earliest deadline and the oldest request via lazy-deletion heaps.
"""

from __future__ import annotations

import heapq

from erasure.stream.events import Request


class PendingSet:
    def __init__(self) -> None:
        self._by_shard: dict[int, dict[int, Request]] = {}
        self._live: set[int] = set()
        self._deadline_heap: list[tuple[float, int, Request]] = []
        self._event_heap: list[tuple[float, int, Request]] = []
        self._sum_t_event = 0.0

    def __len__(self) -> int:
        return len(self._live)

    def add(self, r: Request) -> None:
        if r.req_id in self._live:
            raise ValueError(f"request {r.req_id} already pending")
        self._by_shard.setdefault(r.shard, {})[r.req_id] = r
        self._live.add(r.req_id)
        self._sum_t_event += r.t_event
        heapq.heappush(self._deadline_heap, (r.deadline, r.req_id, r))
        heapq.heappush(self._event_heap, (r.t_event, r.req_id, r))

    def _top(self, heap: list[tuple[float, int, Request]]) -> Request | None:
        while heap and heap[0][1] not in self._live:
            heapq.heappop(heap)
        return heap[0][2] if heap else None

    def earliest_deadline(self) -> float | None:
        r = self._top(self._deadline_heap)
        return None if r is None else r.deadline

    def oldest(self) -> Request | None:
        """Pending request with the smallest event time."""
        return self._top(self._event_heap)

    def sum_t_event(self) -> float:
        """Sum of event times of pending requests (exposure so far = n*now - sum)."""
        return self._sum_t_event if self._live else 0.0

    def shards(self) -> frozenset[int]:
        return frozenset(self._by_shard)

    def shard_stats(self) -> dict[int, tuple[int, float, float]]:
        """Per shard with pending requests: (count, sum of event times, earliest deadline). O(pending)."""
        return {
            s: (len(reqs), sum(r.t_event for r in reqs.values()), min(r.deadline for r in reqs.values()))
            for s, reqs in self._by_shard.items()
        }

    def count_on(self, shard: int) -> int:
        return len(self._by_shard.get(shard, ()))

    def pop_shards(self, shards) -> list[Request]:
        out: list[Request] = []
        for s in shards:
            reqs = self._by_shard.pop(s, None)
            if reqs:
                out.extend(reqs.values())
        for r in out:
            self._live.discard(r.req_id)
            self._sum_t_event -= r.t_event
        out.sort(key=lambda r: r.req_id)
        return out

    def pop_all(self) -> list[Request]:
        return self.pop_shards(list(self._by_shard))

    def pop_where(self, keep_if) -> list[Request]:
        """Remove and return pending requests for which keep_if(request) is True."""
        out: list[Request] = []
        for s in list(self._by_shard):
            reqs = self._by_shard[s]
            take = [r for r in reqs.values() if keep_if(r)]
            for r in take:
                del reqs[r.req_id]
                self._live.discard(r.req_id)
                self._sum_t_event -= r.t_event
            if not reqs:
                del self._by_shard[s]
            out.extend(take)
        out.sort(key=lambda r: r.req_id)
        return out
