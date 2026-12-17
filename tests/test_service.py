from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest

from cashout_guard.engine import EntityStore
from cashout_guard.models import Decision, Event, EventType
from cashout_guard.policy import Policy
from cashout_guard.service import DecisionService, IdempotencyConflict
from tests.conftest import T0, account, cashout


class StubScorer:
    """Probability = whatever the test sets for the account."""

    def __init__(self, probs=None, fail=False):
        self.probs, self.fail = probs or {}, fail

    def probability(self, snap):
        if self.fail:
            raise RuntimeError("model blew up")
        return self.probs.get(snap.account_id, 0.1)

    def explain(self, snap, top_k=4):
        return []


def _policy(delay_hours=None, version="v"):
    data = {"version": version, "thresholds": {"review_at": 0.5, "block_at": 0.9}}
    if delay_hours:
        data["group_freeze"] = {"enabled": True, "payout_delay_hours": delay_hours}
    return Policy.model_validate(data)


def _service(scorer=None, **kw):
    svc = DecisionService(EntityStore(), scorer or StubScorer(), kw.pop("policy", _policy()), **kw)
    for i in range(3):
        svc.ingest_account(account(f"a{i}", i, device="shared_phone"))
        svc.ingest_event(Event(event_id=f"b{i}", account_id=f"a{i}", event_type=EventType.BONUS,
                               timestamp=T0 + timedelta(hours=i, minutes=1), amount=100.0))
    return svc


def test_retry_returns_same_decision_and_counts_once():
    svc = _service()
    req = cashout("c1", "a0", 5, wallet="w")
    first, again = svc.decide(req), svc.decide(req)
    assert again is first
    assert svc.store.state["a0"].cashouts == 1 and len(svc.log) == 1


def test_concurrent_retries_are_decided_once():
    svc = _service()
    req = cashout("c1", "a0", 5, wallet="w")
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: svc.decide(req), range(8)))
    assert all(r is results[0] for r in results)
    assert svc.store.state["a0"].cashouts == 1 and len(svc.log) == 1


def test_reused_key_with_different_payload_is_rejected():
    svc = _service()
    svc.decide(cashout("c1", "a0", 5, wallet="w"))
    with pytest.raises(IdempotencyConflict):
        svc.decide(cashout("c1", "a0", 5, wallet="w", amount=99))


def test_bad_requests_are_rejected_before_deciding():
    svc = _service()
    with pytest.raises(KeyError):
        svc.decide(cashout("c1", "ghost", 5, wallet="w"))
    with pytest.raises(ValueError, match="balance"):
        svc.decide(cashout("c2", "a0", 5, wallet="w", amount=1_000_000))
    with pytest.raises(ValueError, match="before the account"):
        svc.decide(cashout("c3", "a0", -10, wallet="w"))
    assert not svc.log and svc.store.state["a0"].balance == 100.0


def test_model_error_fails_safe_to_review():
    rec = _service(StubScorer(fail=True)).decide(cashout("c1", "a0", 5, wallet="w"))
    assert rec.decision is Decision.REVIEW and rec.fail_safe and "RuntimeError" in rec.fail_safe_cause


def test_late_decision_is_downgraded_to_review():
    ticks = iter([0.0, 1.0])  # 1000 ms per call
    svc = _service(StubScorer({"a0": 0.01}), budget_ms=50, clock=lambda: next(ticks))
    rec = svc.decide(cashout("c1", "a0", 5, wallet="w"))
    assert rec.decision is Decision.REVIEW and rec.fail_safe_cause == "over_budget"
    assert rec.probability == 0.01  # the scored result is kept for audit


def test_shadow_is_logged_not_acted_on():
    strict = Policy.model_validate({"version": "strict", "thresholds": {"review_at": 0.05, "block_at": 0.9}})
    svc = _service(shadow_policy=strict)
    rec = svc.decide(cashout("c1", "a0", 5, wallet="w"))
    assert rec.decision is Decision.APPROVE
    assert rec.shadow.policy_version == "strict" and rec.shadow.decision is Decision.REVIEW
    assert svc.shadow_disagreements() == [rec]


def test_block_cancels_group_payouts_still_in_delay():
    svc = _service(StubScorer({"a2": 0.99}), policy=_policy(delay_hours=24))
    early = svc.decide(cashout("c0", "a0", 1, wallet="w"))      # released before the block
    recent = svc.decide(cashout("c1", "a1", 30, wallet="w"))    # still waiting out the delay
    blocked = svc.decide(cashout("c2", "a2", 40, wallet="w"))   # exposes the group
    assert early.decision is recent.decision is Decision.APPROVE
    assert blocked.decision is Decision.BLOCK
    assert set(svc.cancelled) == {"c1"}
    alert = svc.alerts[0]
    assert alert.trigger == "block" and alert.trigger_cashout_id == "c2" and alert.cancelled_amount == 5.0


def test_rejected_review_also_freezes_the_group():
    svc = _service(StubScorer({"a1": 0.6}), policy=_policy(delay_hours=24))
    svc.decide(cashout("c0", "a0", 3, wallet="w"))
    held = svc.decide(cashout("c1", "a1", 4, wallet="w"))
    assert held.decision is Decision.REVIEW and svc.review_queue() == [held]
    outcome = svc.resolve("c1", "reject", reviewer="ops")
    assert outcome.freeze_alert and set(svc.cancelled) == {"c0"}
    assert svc.review_queue() == []
    with pytest.raises(ValueError):
        svc.resolve("c1", "release")
    with pytest.raises(ValueError):
        svc.resolve("c0", "reject")  # approved cashouts are not in review


def test_freeze_off_by_default():
    svc = _service(StubScorer({"a1": 0.99}))
    svc.decide(cashout("c0", "a0", 1, wallet="w"))
    svc.decide(cashout("c1", "a1", 2, wallet="w"))
    assert not svc.cancelled
