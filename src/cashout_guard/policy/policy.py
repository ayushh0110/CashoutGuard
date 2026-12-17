"""Decision policy: model thresholds plus rules, versioned in policies/*.yaml.
Rules only escalate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..config import load_yaml
from ..models import FEATURE_NAMES, Decision, FeatureSnapshot


class Condition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    gte: float | None = None
    gt: float | None = None
    lte: float | None = None
    lt: float | None = None

    def holds(self, value: float) -> bool:
        return (
            (self.gte is None or value >= self.gte)
            and (self.gt is None or value > self.gt)
            and (self.lte is None or value <= self.lte)
            and (self.lt is None or value < self.lt)
        )


class Rule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    description: str = ""
    when: dict[str, Condition]
    action: Literal["review", "block"]

    @field_validator("when")
    @classmethod
    def _known_features(cls, v: dict[str, Condition]) -> dict[str, Condition]:
        allowed = set(FEATURE_NAMES) | {"amount", "probability"}
        unknown = set(v) - allowed
        if unknown:
            raise ValueError(f"unknown feature(s) in rule: {sorted(unknown)}")
        return v

    def fires(self, snap: FeatureSnapshot, probability: float) -> bool:
        for feature, cond in self.when.items():
            value = probability if feature == "probability" else float(getattr(snap, feature))
            if not cond.holds(value):
                return False
        return True


class Thresholds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    review_at: float = Field(..., ge=0.0, le=1.0)
    block_at: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Thresholds:
        if self.review_at > self.block_at:
            raise ValueError("review_at must be <= block_at")
        return self


class GroupFreeze(BaseModel):
    """On a block or reviewer reject, cancel the linked group's approved payouts still
    inside payout_delay_hours. Catches a ring's first cashout, approved before any
    link existed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    payout_delay_hours: float = Field(24.0, gt=0)


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    description: str = ""
    thresholds: Thresholds
    rules: list[Rule] = Field(default_factory=list)
    group_freeze: GroupFreeze = Field(default_factory=lambda: GroupFreeze(payout_delay_hours=24.0))

    def model_decision(self, probability: float) -> Decision:
        if probability >= self.thresholds.block_at:
            return Decision.BLOCK
        if probability >= self.thresholds.review_at:
            return Decision.REVIEW
        return Decision.APPROVE

    def apply(
        self, snap: FeatureSnapshot, probability: float
    ) -> tuple[Decision, Decision, list[str]]:
        """Return (final decision, model-only decision, ids of rules that fired)."""
        model_dec = self.model_decision(probability)
        fired = [r for r in self.rules if r.fires(snap, probability)]
        final = Decision.strictest(model_dec, *(Decision(r.action) for r in fired))
        return final, model_dec, [r.id for r in fired]


def load_policy(path: Path) -> Policy:
    return Policy.model_validate(load_yaml(path))


