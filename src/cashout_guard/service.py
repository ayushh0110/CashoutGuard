"""Decision service behind POST /v1/cashouts/decide.

- deterministic, no LLM or network call
- idempotent on cashout_id; same id with a different payload is rejected
- scoring error or over budget_ms -> REVIEW
- every decision logged; optional shadow policy; reviewer release / reject
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from .engine import EntityStore
from .models import (
    Account,
    CashoutRequest,
    Decision,
    DecisionRecord,
    Event,
    EventType,
    FreezeAlert,
    ReviewOutcome,
    ShadowResult,
)
from .policy import Policy
from .scorer import CashoutScorer


class IdempotencyConflict(Exception):
    """A cashout_id was reused with a different payload."""


class DecisionService:
    def __init__(
        self,
        store: EntityStore,
        scorer: CashoutScorer,
        policy: Policy,
        *,
        shadow_policy: Policy | None = None,
        budget_ms: float | None = 50.0,
        log_path: Path | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.store = store
        self.scorer = scorer
        self.policy = policy
        self.shadow_policy = shadow_policy
        self.budget_ms = budget_ms
        self.log_path = log_path
        self._clock = clock
        self._lock = threading.RLock()
        self._records: dict[str, DecisionRecord] = {}
        self._requests: dict[str, CashoutRequest] = {}
        self._by_account: dict[str, list[DecisionRecord]] = defaultdict(list)
        self.log: list[DecisionRecord] = []
        self.alerts: list[FreezeAlert] = []
        self.cancelled: dict[str, str] = {}  # cashout_id -> alert_id
        self.outcomes: dict[str, ReviewOutcome] = {}

    # Ingest

    def ingest_account(self, account: Account) -> None:
        with self._lock:
            self.store.add_account(account)

    def ingest_event(self, event: Event) -> DecisionRecord | None:
        """Earn / bonus events update the store; a cashout event is decided."""
        if event.event_type is EventType.CASHOUT:
            return self.decide(CashoutRequest.from_event(event))
        with self._lock:
            self.store.add_event(event)
        return None

    # Decide

    def decide(self, req: CashoutRequest) -> DecisionRecord:
        with self._lock:
            previous = self._requests.get(req.cashout_id)
            if previous is not None:
                if previous != req:
                    raise IdempotencyConflict(req.cashout_id)
                return self._records[req.cashout_id]
            self._validate(req)

            start = self._clock()
            try:
                record = self._score(req)
            except Exception as exc:  # any failure on this path must fail safe
                record = self._fail_safe(req, f"error: {type(exc).__name__}")
            record.latency_ms = round((self._clock() - start) * 1000.0, 3)
            late = self.budget_ms is not None and record.latency_ms > self.budget_ms
            if late and not record.fail_safe:
                record.fail_safe = True
                record.fail_safe_cause = "over_budget"
                record.decision = Decision.REVIEW

            # The requested amount leaves the spendable balance either way; on a
            # block it stays frozen until someone looks at it.
            self.store.record_cashout(req)
            record.group_id = self.store.group_id(req.account_id)
            self._requests[req.cashout_id] = req
            self._records[req.cashout_id] = record
            self._by_account[req.account_id].append(record)
            self.log.append(record)
            self._append_log(record.model_dump_json())
            if record.decision is Decision.BLOCK:
                self._freeze_group(req.account_id, req.requested_at, req.cashout_id, "block")
            return record

    def _validate(self, req: CashoutRequest) -> None:
        st = self.store.state.get(req.account_id)
        if st is None:
            raise KeyError(f"unknown account_id: {req.account_id}")
        if req.requested_at < st.account.created_at:
            raise ValueError("requested_at is before the account was created")
        if req.amount > st.balance + 1e-6:
            raise ValueError(f"amount {req.amount:.2f} is more than the balance {st.balance:.2f}")

    def _score(self, req: CashoutRequest) -> DecisionRecord:
        snap = self.store.snapshot(req)
        prob = self.scorer.probability(snap)
        final, model_dec, fired = self.policy.apply(snap, prob)
        shadow = None
        if self.shadow_policy is not None:
            s_final, _, s_fired = self.shadow_policy.apply(snap, prob)
            shadow = ShadowResult(
                policy_version=self.shadow_policy.version, decision=s_final, fired_rules=s_fired
            )
        return DecisionRecord(
            cashout_id=req.cashout_id,
            account_id=req.account_id,
            requested_at=req.requested_at,
            amount=req.amount,
            decision=final,
            policy_version=self.policy.version,
            probability=round(prob, 6),
            model_decision=model_dec,
            fired_rules=fired,
            reasons=self.scorer.explain(snap) if final is not Decision.APPROVE else [],
            shadow=shadow,
            features=snap.as_dict(),
        )

    def _fail_safe(self, req: CashoutRequest, cause: str) -> DecisionRecord:
        return DecisionRecord(
            cashout_id=req.cashout_id,
            account_id=req.account_id,
            requested_at=req.requested_at,
            amount=req.amount,
            decision=Decision.REVIEW,
            policy_version=self.policy.version,
            fail_safe=True,
            fail_safe_cause=cause,
        )

    # Human review

    def resolve(
        self,
        cashout_id: str,
        outcome: Literal["release", "reject"],
        *,
        reviewer: str = "unknown",
        note: str = "",
    ) -> ReviewOutcome:
        """Record a reviewer's call on a held cashout."""
        with self._lock:
            record = self._records.get(cashout_id)
            if record is None:
                raise KeyError(f"unknown cashout_id: {cashout_id}")
            if record.decision is Decision.APPROVE:
                raise ValueError("cashout was approved; nothing to review")
            if cashout_id in self.outcomes:
                raise ValueError("cashout already reviewed")
            now = self.store.clock or record.requested_at
            alert = None
            if outcome == "reject":
                alert = self._freeze_group(record.account_id, now, cashout_id, "review_reject")
            result = ReviewOutcome(
                cashout_id=cashout_id, outcome=outcome, reviewer=reviewer, note=note,
                decided_at=now, freeze_alert=alert.alert_id if alert else None,
            )
            self.outcomes[cashout_id] = result
            self._append_log(result.model_dump_json())
            return result

    def _freeze_group(
        self,
        account_id: str,
        at: datetime,
        trigger_id: str,
        trigger: Literal["block", "review_reject"],
    ) -> FreezeAlert | None:
        if not self.policy.group_freeze.enabled:
            return None
        group = self.store.group_id(account_id)
        if group is None:
            return None
        cutoff = at - timedelta(hours=self.policy.group_freeze.payout_delay_hours)
        members = self.store.group_members(account_id)
        pending = [
            r
            for m in members
            for r in self._by_account.get(m, [])
            if r.decision is Decision.APPROVE
            and r.requested_at >= cutoff
            and r.cashout_id not in self.cancelled
        ]
        if not pending:
            return None
        alert = FreezeAlert(
            alert_id=f"alert_{len(self.alerts) + 1:05d}",
            group_id=group,
            trigger_cashout_id=trigger_id,
            trigger=trigger,
            created_at=at,
            members=members,
            cancelled_cashouts=[r.cashout_id for r in pending],
            cancelled_amount=round(sum(r.amount for r in pending), 2),
        )
        self.alerts.append(alert)
        for r in pending:
            self.cancelled[r.cashout_id] = alert.alert_id
        self._append_log(alert.model_dump_json())
        return alert

    def _append_log(self, line: str) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # Reads

    def get_record(self, cashout_id: str) -> DecisionRecord | None:
        return self._records.get(cashout_id)

    def records_for(self, account_id: str) -> list[DecisionRecord]:
        return list(self._by_account.get(account_id, []))

    def review_queue(self, limit: int = 50) -> list[DecisionRecord]:
        """Held cashouts nobody has reviewed yet, highest risk first."""
        held = [
            r for r in self.log
            if r.decision is not Decision.APPROVE and r.cashout_id not in self.outcomes
        ]
        held.sort(key=lambda r: (r.decision.rank, r.probability or 0.0), reverse=True)
        return held[:limit]

    def shadow_disagreements(self, limit: int = 100) -> list[DecisionRecord]:
        out = [r for r in self.log if r.shadow and r.shadow.decision is not r.decision]
        return out[-limit:]
