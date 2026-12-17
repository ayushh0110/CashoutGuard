"""Domain types. Labels (AccountLabel) never reach features or scoring.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

# Observed data


class EventType(str, Enum):
    EARN = "earn"  # organic reward: games played, tasks completed
    BONUS = "bonus"  # signup or referral bonus credited by the app
    CASHOUT = "cashout"  # payout request to a wallet / gift card / bank token


class Account(BaseModel):
    """An account as seen at signup."""

    model_config = ConfigDict(frozen=True)

    account_id: str
    created_at: AwareDatetime
    email_domain: str = Field(..., description="Domain only, no address.")
    device_id: str = Field(..., description="Device fingerprint at signup.")
    ip: str = Field(..., description="Signup IP or proxy exit node.")
    referred_by: str | None = Field(default=None, description="Referrer account id.")


class Event(BaseModel):
    """An earn, bonus or cashout event.

    Cashout events also carry the payout destination and the session signals of
    the request, because a ring often signs up on fresh devices and cashes out
    from the operator's own device to the operator's own wallet.
    """

    model_config = ConfigDict(frozen=True)

    event_id: str
    account_id: str
    event_type: EventType
    timestamp: AwareDatetime
    amount: float = Field(..., ge=0.0)
    payout_instrument: str | None = None
    device_id: str | None = None
    ip: str | None = None


class CashoutRequest(BaseModel):
    """What the claim / cashout backend sends to POST /v1/cashouts/decide."""

    model_config = ConfigDict(frozen=True)

    cashout_id: str = Field(..., description="Idempotency key, unique per request.")
    account_id: str
    amount: float = Field(..., gt=0.0)
    payout_instrument: str
    device_id: str
    ip: str
    requested_at: AwareDatetime

    @classmethod
    def from_event(cls, event: Event) -> CashoutRequest:
        if event.event_type is not EventType.CASHOUT or event.payout_instrument is None:
            raise ValueError(f"{event.event_id} is not a cashout event")
        return cls(
            cashout_id=event.event_id,
            account_id=event.account_id,
            amount=event.amount,
            payout_instrument=event.payout_instrument,
            device_id=event.device_id or "",
            ip=event.ip or "",
            requested_at=event.timestamp,
        )


# Ground truth (synthetic data only)


class AccountLabel(BaseModel):
    """Ground truth for one account. Never an input to features or scoring.

    archetype is how the account was planted (naive_shared, stealth,
    household, ...). group_id keeps related accounts together when the
    eval splits train / test, so a ring never straddles the split.
    """

    model_config = ConfigDict(frozen=True)

    account_id: str
    is_fraud: bool
    archetype: str = "honest"
    ring_id: str | None = None
    group_id: str


class Dataset(BaseModel):
    accounts: list[Account]
    events: list[Event]
    labels: list[AccountLabel]

    def label_map(self) -> dict[str, AccountLabel]:
        return {lab.account_id: lab for lab in self.labels}


# Features (point-in-time, one row per cashout request)

# Fixed order shared by the scorer, reasons and saved models. Append only.
FEATURE_NAMES: tuple[str, ...] = (
    "account_age_hours",
    "earned_organic",
    "earn_velocity_per_day",
    "bonus_share",
    "num_earn_events",
    "prior_cashouts",
    "drain_ratio",
    "device_shared_count",
    "wallet_shared_count",
    "ip_shared_count",
    "referral_children",
    "signup_burst_count",
    "linked_accounts",
    "linked_cashouts",
    "new_device_at_cashout",
    "disposable_email",
    "linked_low_play",
)


class FeatureSnapshot(BaseModel):
    """Features for one cashout request, computed from data seen up to as_of."""

    model_config = ConfigDict(frozen=True)

    cashout_id: str
    account_id: str
    as_of: datetime
    amount: float
    account_age_hours: float
    earned_organic: float
    earn_velocity_per_day: float
    bonus_share: float
    num_earn_events: float
    prior_cashouts: float
    drain_ratio: float
    device_shared_count: float
    wallet_shared_count: float
    ip_shared_count: float
    referral_children: float
    signup_burst_count: float
    linked_accounts: float
    linked_cashouts: float
    new_device_at_cashout: float
    disposable_email: float
    linked_low_play: float

    def vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in FEATURE_NAMES}


# Decisions


class Decision(str, Enum):
    APPROVE = "approve"
    REVIEW = "review"
    BLOCK = "block"

    @property
    def rank(self) -> int:
        return _RANK[self]

    @staticmethod
    def strictest(*decisions: Decision) -> Decision:
        return max(decisions, key=lambda d: d.rank)


_RANK = {Decision.APPROVE: 0, Decision.REVIEW: 1, Decision.BLOCK: 2}


class Reason(BaseModel):
    """One driver of a decision. weight is the push toward fraud (log-odds)."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    weight: float


class ShadowResult(BaseModel):
    policy_version: str
    decision: Decision
    fired_rules: list[str] = Field(default_factory=list)


class DecisionRecord(BaseModel):
    """One row of the append-only decision log, and the API response."""

    cashout_id: str
    account_id: str
    requested_at: datetime
    amount: float
    decision: Decision
    policy_version: str
    probability: float | None = Field(default=None, description="Model P(fraud).")
    model_decision: Decision | None = None
    fired_rules: list[str] = Field(default_factory=list)
    reasons: list[Reason] = Field(default_factory=list)
    group_id: str | None = Field(default=None, description="Linked group, if any. Not a verdict.")
    latency_ms: float = 0.0
    fail_safe: bool = Field(
        default=False, description="True if this is the fail-safe REVIEW, not a scored call."
    )
    fail_safe_cause: str | None = None
    shadow: ShadowResult | None = None
    features: dict[str, float] = Field(default_factory=dict)


class FreezeAlert(BaseModel):
    """A linked group's pending payouts were cancelled."""

    alert_id: str
    group_id: str
    trigger_cashout_id: str
    trigger: Literal["block", "review_reject"]
    created_at: datetime
    members: list[str]
    cancelled_cashouts: list[str]
    cancelled_amount: float


class ReviewOutcome(BaseModel):
    """A human decision on a held cashout. Feeds labels and the group freeze."""

    cashout_id: str
    outcome: Literal["release", "reject"]
    reviewer: str = "unknown"
    note: str = ""
    decided_at: datetime
    freeze_alert: str | None = None
