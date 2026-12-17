"""Read-only investigation tools for the admin copilot and the MCP server.

Every tool returns plain JSON. None of them can change a decision, release a
payout or see ground-truth labels.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..engine.store import LOW_PLAY_USD
from ..models import Decision
from ..reference import is_disposable
from ..service import DecisionService

if TYPE_CHECKING:
    from .history import CaseHistory

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_decision",
        "description": "The logged decision for a cashout: action, model probability, "
        "policy version, rules fired, reasons and key features.",
        "parameters": {"type": "object", "properties": {"cashout_id": {"type": "string"}},
                       "required": ["cashout_id"]},
    },
    {
        "name": "get_account",
        "description": "Signup signals, balance breakdown (USD) and past cashout decisions for an account.",
        "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}},
                       "required": ["account_id"]},
    },
    {
        "name": "get_linked_accounts",
        "description": "The account's linked group (shared device, payout destination or referral, created "
        "close together): members, links and how their cashouts were decided.",
        "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}},
                       "required": ["account_id"]},
    },
    {
        "name": "get_similar_cases",
        "description": "How past held cashouts like this one turned out: fraud counts for the "
        "same score band and for each of this case's signals (disposable email, young account, "
        "linked accounts). Built from cases with a known outcome.",
        "parameters": {"type": "object", "properties": {"cashout_id": {"type": "string"}},
                       "required": ["cashout_id"]},
    },
    {
        "name": "get_wallet",
        "description": "Every account that has cashed out to a payout destination "
        "(UPI ID, PayPal, gift card), with approved totals.",
        "parameters": {"type": "object", "properties": {"wallet": {"type": "string"}},
                       "required": ["wallet"]},
    },
]

_KEY_FEATURES = (
    "account_age_hours", "bonus_share", "earned_organic", "num_earn_events", "drain_ratio",
    "wallet_shared_count", "device_shared_count", "linked_accounts", "linked_cashouts",
    "signup_burst_count", "referral_children",
)


class InvestigationTools:
    def __init__(self, service: DecisionService, history: CaseHistory | None = None) -> None:
        self.svc = service
        self.history = history

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn: Callable[..., dict[str, Any]] | None = {
            "get_decision": self.get_decision,
            "get_account": self.get_account,
            "get_linked_accounts": self.get_linked_accounts,
            "get_wallet": self.get_wallet,
            "get_similar_cases": self.get_similar_cases,
        }.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (KeyError, TypeError) as exc:
            return {"error": str(exc)}

    def get_decision(self, cashout_id: str) -> dict[str, Any]:
        r = self.svc.get_record(cashout_id)
        if r is None:
            return {"error": f"unknown cashout_id {cashout_id}"}
        return {
            "cashout_id": r.cashout_id,
            "account_id": r.account_id,
            "requested_at": r.requested_at.isoformat(),
            "amount": r.amount,
            "decision": r.decision.value,
            "probability": r.probability,
            "policy_version": r.policy_version,
            "fired_rules": list(r.fired_rules),
            "reasons": [x.message for x in r.reasons],
            "features": {k: round(r.features[k], 3) for k in _KEY_FEATURES if k in r.features},
            "fail_safe": r.fail_safe,
            "cancelled_by_alert": self.svc.cancelled.get(r.cashout_id),
        }

    def get_account(self, account_id: str) -> dict[str, Any]:
        st = self.svc.store.state.get(account_id)
        if st is None:
            return {"error": f"unknown account_id {account_id}"}
        acc = st.account
        credited = st.earned_organic + st.bonus_total
        recs = self.svc.records_for(account_id)
        return {
            "account_id": account_id,
            "created_at": acc.created_at.isoformat(),
            "email_domain": acc.email_domain,
            "signup_device": acc.device_id,
            "signup_ip": acc.ip,
            "referred_by": acc.referred_by,
            "earned_organic": round(st.earned_organic, 2),
            "bonus_total": round(st.bonus_total, 2),
            "bonus_share": round(st.bonus_total / credited, 3) if credited else 0.0,
            "earn_events": st.num_earn_events,
            "account_age_days": round((self.svc.store.clock - acc.created_at).total_seconds() / 86400, 1)
            if self.svc.store.clock else None,
            "cashed_out_total": round(st.cashed_total, 2),
            "balance": round(st.balance, 2),
            "wallets": sorted(st.wallets),
            "cashouts": [
                {"cashout_id": r.cashout_id, "amount": r.amount, "decision": r.decision.value,
                 "at": r.requested_at.isoformat()}
                for r in recs
            ],
        }

    def get_linked_accounts(self, account_id: str) -> dict[str, Any]:
        store = self.svc.store
        if account_id not in store.state:
            return {"error": f"unknown account_id {account_id}"}
        members = store.group_members(account_id)
        others = [m for m in members if m != account_id]
        decisions: Counter[str] = Counter()
        blocked_members = []
        rows = []
        for m in members:
            recs = self.svc.records_for(m)
            n_block = sum(r.decision is Decision.BLOCK for r in recs)
            decisions.update(r.decision.value for r in recs)
            if n_block and m != account_id:
                blocked_members.append(m)
            st = store.state[m]
            rows.append({
                "account_id": m,
                "created_at": st.account.created_at.isoformat(),
                "earned_from_play": round(st.earned_organic, 2),
                "disposable_email": is_disposable(st.account.email_domain),
                "cashouts": len(recs),
                "blocked": n_block,
            })
        edges = store.group_edges(account_id)
        created = [store.state[m].account.created_at for m in members]
        return {
            "account_id": account_id,
            "group_id": store.group_id(account_id),
            "member_count": len(members),
            "other_members": len(others),
            "blocked_members": len(blocked_members),
            "blocked_member_ids": blocked_members,
            "link_signals": dict(Counter(e.signal for e in edges)),
            "max_created_gap_hours": max((e.created_gap_hours for e in edges), default=0.0),
            "signup_spread_hours": round((max(created) - min(created)).total_seconds() / 3600, 1),
            "others_with_little_play": sum(
                store.state[m].earned_organic < LOW_PLAY_USD for m in others),
            "others_with_disposable_email": sum(
                is_disposable(store.state[m].account.email_domain) for m in others),
            "group_decisions": dict(decisions),
            "members": rows[:25],
            "links": [
                {"a": e.a, "b": e.b, "signal": e.signal, "created_gap_hours": e.created_gap_hours}
                for e in edges[:40]
            ],
        }

    def get_similar_cases(self, cashout_id: str) -> dict[str, Any]:
        """How past held cashouts like this one turned out (training split only)."""
        if self.history is None:
            return {"error": "no case history loaded"}
        from .checker import release_blockers
        from .history import case_signals, score_band

        dec = self.get_decision(cashout_id)
        if "error" in dec:
            return dec
        linked = self.get_linked_accounts(dec["account_id"])
        signals = case_signals(dec, linked, self.get_account(dec["account_id"]))
        blockers = release_blockers(dec, linked)
        return {"cashout_id": cashout_id, "hard_blockers": blockers,
                **self.history.lookup(bool(blockers), score_band(dec["probability"]), signals)}

    def get_wallet(self, wallet: str) -> dict[str, Any]:
        users = sorted(self.svc.store.by_wallet.get(wallet, set()))
        total = 0.0
        for u in users:
            total += sum(
                r.amount for r in self.svc.records_for(u) if r.decision is Decision.APPROVE
            )
        return {"wallet": wallet, "accounts": users, "account_count": len(users),
                "approved_payout_total": round(total, 2)}

