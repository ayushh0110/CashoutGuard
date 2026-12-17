"""Outcomes of past held cashouts (train split only), for get_similar_cases.

Gives the copilot base rates a reviewer would have: does a disposable email or a
two-day-old account actually mean fraud here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from ..engine import EntityStore
from ..models import Decision
from ..reference import is_disposable
from ..replay.core import Bootstrapped, replay_paused
from ..service import DecisionService
from .checker import release_blockers

YOUNG_HOURS = 7 * 24
SIGNALS = ("disposable_email", "account_under_7_days", "linked_accounts_with_little_play",
           "has_linked_accounts", "mostly_bonus")


def score_band(p: float | None) -> str:
    if p is None:
        return "fail-safe"
    lo = min(int(p * 10), 9) / 10
    return f"{lo:.1f}-{lo + 0.1:.1f}"


def case_signals(decision: Mapping[str, Any], linked: Mapping[str, Any],
                 account: Mapping[str, Any]) -> dict[str, bool]:
    """Yes/no signals a reviewer tends to read as suspicious, from tool outputs."""
    f = decision["features"]
    return {
        "disposable_email": is_disposable(account["email_domain"]),
        "account_under_7_days": f["account_age_hours"] < YOUNG_HOURS,
        "linked_accounts_with_little_play": linked["others_with_little_play"] > 0,
        "has_linked_accounts": linked["other_members"] > 0,
        "mostly_bonus": f["bonus_share"] > 0.5,
    }


MIN_COMPARABLE = 10
FRAUD_TOLERANCE = 0.1
COMPARISONS = ("same_band_and_signals", "same_signals", "same_score_band")


def closest_comparison(tallies: Mapping[str, Any]) -> dict[str, Any] | None:
    """Most specific comparison with at least MIN_COMPARABLE cases, checked against
    the tolerance here so the model doesn't do the fallback or the arithmetic."""
    for key in COMPARISONS:
        t = tallies[key]
        if t["held"] >= MIN_COMPARABLE:
            return {"basis": key, "held": t["held"], "fraud": t["fraud"],
                    "within_tolerance": t["fraud"] <= FRAUD_TOLERANCE * t["held"]}
    return None


@dataclass(frozen=True)
class _Case:
    hard_blocker: bool
    band: str
    signals: dict[str, bool]
    fraud: bool


@dataclass
class CaseHistory:
    cases: list[_Case] = field(default_factory=list)

    def add(self, hard_blocker: bool, band: str, signals: dict[str, bool], fraud: bool) -> None:
        self.cases.append(_Case(hard_blocker, band, dict(signals), fraud))

    def lookup(self, hard_blocker: bool, band: str, signals: dict[str, bool]) -> dict[str, Any]:
        peers = [c for c in self.cases if c.hard_blocker == hard_blocker]
        same_band = [c for c in peers if c.band == band]
        same_signals = [c for c in peers if c.signals == signals]
        both = [c for c in same_signals if c.band == band]

        def tally(cases: list[_Case]) -> dict[str, int]:
            return {"held": len(cases), "fraud": sum(c.fraud for c in cases)}

        tallies = {"same_band_and_signals": tally(both), "same_signals": tally(same_signals),
                   "same_score_band": tally(same_band)}
        return {
            "hard_blocker": hard_blocker,
            "score_band": band,
            "closest_comparison": closest_comparison(tallies),
            "tolerance": f"release when at most 1 in {round(1 / FRAUD_TOLERANCE)} of those cases "
                         f"were fraud; a comparison needs at least {MIN_COMPARABLE} cases",
            **tallies,
            "by_signal": [
                {"signal": s, "this_case": v,
                 "held": sum(c.signals[s] == v for c in peers),
                 "fraud": sum(c.fraud for c in peers if c.signals[s] == v)}
                for s, v in signals.items()
            ],
            "source": "held cashouts from the training split with a known outcome and the "
                      "same hard-blocker status as this case",
        }

    def summary(self) -> dict[str, int]:
        return {"cases": len(self.cases), "fraud": sum(c.fraud for c in self.cases)}


def evidence_recommendation(similar: Mapping[str, Any]) -> str:
    """Prompt's decision rule applied mechanically; reported next to the LLM."""
    if similar.get("hard_blocker"):
        return "escalate"
    closest = closest_comparison(similar)
    return "release" if closest and closest["within_tolerance"] else "hold"


def build_case_history(boot: Bootstrapped, review_after: timedelta) -> CaseHistory:
    """Replay training-split holds, paused at review time like the eval, and record outcomes."""
    from .tools import InvestigationTools

    labels = boot.dataset.label_map()
    held = [
        r for r in boot.records
        if r.decision is not Decision.APPROVE and not boot.split.is_test(labels[r.account_id])
    ]
    svc = DecisionService(EntityStore(), boot.service.scorer, boot.service.policy, budget_ms=None)
    hist = CaseHistory()
    for r in replay_paused(boot.dataset, svc, [(r.requested_at + review_after, r) for r in held]):
        tools = InvestigationTools(svc)
        dec = tools.get_decision(r.cashout_id)
        linked = tools.get_linked_accounts(r.account_id)
        hist.add(bool(release_blockers(dec, linked)), score_band(dec["probability"]),
                 case_signals(dec, linked, tools.get_account(r.account_id)),
                 labels[r.account_id].is_fraud)
    return hist
