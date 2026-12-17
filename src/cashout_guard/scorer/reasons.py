"""Readable reasons from feature contributions, e.g. "payout destination used by 6
other accounts (typical: 0)". Only features that pushed toward fraud.
"""

from __future__ import annotations

from collections.abc import Callable

from ..models import FeatureSnapshot, Reason

# Direction of risk. The scorer constrains weight signs to match.
RISK_UP = frozenset({
    "bonus_share", "drain_ratio", "device_shared_count", "wallet_shared_count",
    "ip_shared_count", "referral_children", "signup_burst_count", "linked_accounts",
    "linked_cashouts", "new_device_at_cashout", "disposable_email", "linked_low_play",
})
RISK_DOWN = frozenset({"account_age_hours", "earned_organic", "earn_velocity_per_day", "num_earn_events"})

_PERCENT = frozenset({"bonus_share", "drain_ratio"})
_FLAGS = frozenset({"new_device_at_cashout", "disposable_email"})
_INTS = frozenset({
    "num_earn_events", "prior_cashouts", "device_shared_count", "wallet_shared_count",
    "ip_shared_count", "referral_children", "signup_burst_count", "linked_accounts",
    "linked_cashouts", "linked_low_play",
})


def fmt(feature: str, value: float) -> str:
    if feature in _PERCENT:
        return f"{value:.0%}"
    if feature in _INTS:
        return f"{round(value):d}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _n(count: str, word: str) -> str:
    return f"{count} {word}" if count == "1" else f"{count} {word}s"


_PHRASES: dict[str, Callable[[str], str]] = {
    "account_age_hours": lambda v: f"account is {v} hours old",
    "earned_organic": lambda v: f"earned ${v} from play",
    "earn_velocity_per_day": lambda v: f"earning ${v} a day from play",
    "bonus_share": lambda v: f"{v} of the balance came from bonuses",
    "num_earn_events": lambda v: _n(v, "earn event"),
    "prior_cashouts": lambda v: _n(v, "earlier cashout"),
    "drain_ratio": lambda v: f"cashing out {v} of the balance",
    "device_shared_count": lambda v: f"device seen on {_n(v, 'other account')}",
    "wallet_shared_count": lambda v: f"payout destination used by {_n(v, 'other account')}",
    "ip_shared_count": lambda v: f"IP shared with {_n(v, 'other account')}",
    "referral_children": lambda v: f"referred {_n(v, 'account')}",
    "signup_burst_count": lambda v: f"{_n(v, 'linked account')} created within 24h of it",
    "linked_accounts": lambda v: f"linked to {_n(v, 'other account')}",
    "linked_cashouts": lambda v: f"linked accounts already cashed out {v} times",
    "new_device_at_cashout": lambda v: "cashing out from a different device than signup",
    "disposable_email": lambda v: "signed up with a disposable email domain",
    "linked_low_play": lambda v: f"{_n(v, 'linked account')} with almost no real play",
}


def build_reasons(
    snap: FeatureSnapshot,
    contributions: dict[str, float],
    typical: dict[str, float],
    *,
    top_k: int = 4,
    min_weight: float = 0.1,
) -> list[Reason]:
    """Top features that pushed this cashout toward fraud, strongest first."""
    reasons: list[Reason] = []
    for name, weight in sorted(contributions.items(), key=lambda kv: kv[1], reverse=True):
        if weight < min_weight or len(reasons) >= top_k:
            break
        value = float(getattr(snap, name))
        shown, base = fmt(name, value), fmt(name, typical.get(name, 0.0))
        if name in _FLAGS:
            if value < 0.5:
                continue
            text = _PHRASES[name](shown)
        else:
            if shown == base:
                continue
            text = f"{_PHRASES[name](shown)} (typical: {base})"
        reasons.append(Reason(code=name, message=text, weight=round(weight, 3)))
    return reasons
