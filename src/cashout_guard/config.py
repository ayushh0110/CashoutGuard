"""Typed configuration. A typo in a YAML key fails at load time, not silently."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from . import paths


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RingArchetype(_Frozen):
    count: int = Field(..., ge=0)
    size: tuple[int, int]
    burst_hours: float = Field(..., gt=0)
    share_device: float = Field(..., ge=0.0, le=1.0)
    share_ip: float = Field(..., ge=0.0, le=1.0)
    share_wallet: float = Field(..., ge=0.0, le=1.0)
    referral_chain: float = Field(..., ge=0.0, le=1.0)
    earn_rate_mult: tuple[float, float]
    disposable_email: float = Field(..., ge=0.0, le=1.0)
    cashout_after_hours: tuple[float, float]
    cashout_on_operator_device: float = Field(default=0.0, ge=0.0, le=1.0)


class LegitConfig(_Frozen):
    honest: int = Field(..., ge=0)
    honest_earn_rate_per_day: tuple[float, float]
    honest_cashout_drain: tuple[float, float]
    quick_starters: int = Field(..., ge=0)
    quick_start_boost: tuple[float, float]
    low_engagement: int = Field(..., ge=0)
    low_engagement_rate: tuple[float, float]
    power_users: int = Field(..., ge=0)
    power_user_rate_mult: tuple[float, float]
    households: int = Field(..., ge=0)
    household_size: tuple[int, int]
    household_shared_wallet_prob: float = Field(..., ge=0.0, le=1.0)
    household_same_week_prob: float = Field(..., ge=0.0, le=1.0)
    office_ips: int = Field(..., ge=0)
    office_ip_users: tuple[int, int]
    referral_pairs: int = Field(..., ge=0)
    referral_gap_days: tuple[float, float]


class SplitConfig(_Frozen):
    test_fraction: float = Field(..., gt=0.0, lt=1.0)


class GeneratorConfig(_Frozen):
    seed: int
    days: int = Field(..., ge=1)
    min_cashout: float = Field(..., gt=0)
    signup_bonus: float = Field(..., ge=0)
    referral_bonus: float = Field(..., ge=0)
    referral_qualify: float = Field(..., ge=0)
    legit: LegitConfig
    ring_archetypes: dict[str, RingArchetype]
    split: SplitConfig


def load_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping at the top of {path}")
    return data


@cache
def load_generator_config(path: Path = paths.GENERATOR_CONFIG) -> GeneratorConfig:
    return GeneratorConfig.model_validate(load_yaml(path))

