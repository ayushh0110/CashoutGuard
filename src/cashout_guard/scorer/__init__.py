"""Payout-risk model: probability + reasons. Thresholds live in the policy."""

from .model import CashoutScorer
from .reasons import RISK_DOWN, RISK_UP, build_reasons, fmt

__all__ = ["CashoutScorer", "build_reasons", "fmt", "RISK_UP", "RISK_DOWN"]
