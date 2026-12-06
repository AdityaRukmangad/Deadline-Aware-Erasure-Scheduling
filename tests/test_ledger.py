"""E2: hash-chained ledger — verification, tamper detection, persistence."""

import dataclasses

import pytest

from erasure.ledger.ledger import GENESIS, Ledger, LedgerEntry
from erasure.policies.baselines import SizeThreshold
from erasure.stream.engine import EngineParams, simulate
from erasure.traces.generators import TraceConfig, generate_trace


def _ledger():
    tr = generate_trace(TraceConfig(S=5, horizon=20, lam=3.0, refresh_rate=0.3, refresh_until=30, arrivals_until=30), 1)
    return simulate(tr, SizeThreshold(k=3), EngineParams(0.05, 0.2, 5, 1, 30.0)).ledger


def test_fresh_ledger_verifies_and_chains_from_genesis():
    led = _ledger()
    assert len(led) > 50
    assert led.verify() == (True, None)
    assert led.entries()[0].prev_hash == GENESIS


@pytest.mark.parametrize("field,value", [("detail", "batch=999;reason=forged"), ("t", 0.0), ("kind", "verified")])
def test_editing_any_entry_is_detected(field, value):
    led = _ledger()
    i = len(led) // 2
    led._entries[i] = dataclasses.replace(led._entries[i], **{field: value})
    assert led.verify() == (False, i)


def test_deleting_or_reordering_is_detected():
    led = _ledger()
    del led._entries[10]
    assert led.verify()[0] is False
    led2 = _ledger()
    led2._entries[5], led2._entries[6] = led2._entries[6], led2._entries[5]
    assert led2.verify()[0] is False


def test_recomputing_one_hash_is_not_enough():
    """A forger who fixes the edited entry's own hash still breaks the next link."""
    from erasure.ledger.ledger import _digest
    led = _ledger()
    i = 7
    e = led._entries[i]
    forged = dataclasses.replace(e, detail="forged")
    forged = dataclasses.replace(forged, hash=_digest(forged.prev_hash, forged.seq, forged.t, forged.req_id,
                                                      forged.kind, forged.detail))
    led._entries[i] = forged
    assert led.verify() == (False, i + 1)


def test_jsonl_round_trip_keeps_chain(tmp_path):
    led = _ledger()
    p = tmp_path / "ledger.jsonl"
    led.to_jsonl(p)
    back = Ledger.from_jsonl(p)
    assert back.verify() == (True, None) and back.head == led.head and len(back) == len(led)


def test_completeness_with_verified_requirement():
    led = Ledger()
    for k in ("received", "seen", "scheduled", "erased"):
        led.append(1.0, 7, k, "")
    assert led.completeness() == 1.0 and led.completeness(require_verified=True) == 0.0
    led.append(2.0, 7, "verified", "absent from all shards")
    assert led.completeness(require_verified=True) == 1.0


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        Ledger().append(0.0, 1, "deleted", "")
