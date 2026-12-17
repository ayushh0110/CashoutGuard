"""Logistic regression with sign-constrained weights (scipy L-BFGS-B bounds).

Risk features (shared device / destination, links, bonus share) can only raise the
score; age and real play can only lower it. Unconstrained, the fit gave several of
them the wrong sign on this data. Reasons are per-feature contributions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from ..models import FEATURE_NAMES, FeatureSnapshot, Reason
from .reasons import RISK_DOWN, RISK_UP, build_reasons

# Ratios and flags stay on their natural scale; everything else is log1p.
_LINEAR = frozenset({"bonus_share", "drain_ratio", "new_device_at_cashout", "disposable_email"})
_LOG_MASK = np.array([name not in _LINEAR for name in FEATURE_NAMES])
_BOUNDS = [
    (0.0, None) if n in RISK_UP else (None, 0.0) if n in RISK_DOWN else (None, None)
    for n in FEATURE_NAMES
]


def _transform(x: np.ndarray) -> np.ndarray:
    out = x.astype(float).copy()
    out[:, _LOG_MASK] = np.log1p(np.clip(out[:, _LOG_MASK], 0.0, None))
    return out


class CashoutScorer:
    def __init__(self, *, l2: float = 0.01) -> None:
        self.l2 = l2
        self._scaler: StandardScaler | None = None
        self._coef: np.ndarray | None = None
        self._intercept = 0.0
        self.typical: dict[str, float] = {}

    def fit(self, snapshots: list[FeatureSnapshot], labels: list[bool]) -> CashoutScorer:
        if len(snapshots) != len(labels):
            raise ValueError("snapshots and labels must be the same length")
        if len(set(labels)) < 2:
            raise ValueError("training data needs both fraud and legit cashouts")
        x = _transform(np.asarray([s.vector() for s in snapshots]))
        y = np.asarray(labels, dtype=float)
        scaler = StandardScaler().fit(x)
        z = scaler.transform(x)
        # Balanced class weights: fraud is ~1.5% of cashouts.
        w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (1 - y).sum())

        def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b, c = theta[:-1], theta[-1]
            logits = z @ b + c
            value = float(np.sum(w * (np.logaddexp(0, logits) - y * logits)) + self.l2 / 2 * b @ b)
            g = w * (expit(logits) - y)
            return value, np.append(z.T @ g + self.l2 * b, g.sum())

        res = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B",
                       bounds=[*_BOUNDS, (None, None)])
        if not res.success:
            raise RuntimeError(f"scorer did not converge: {res.message}")
        self._scaler, self._coef, self._intercept = scaler, res.x[:-1], float(res.x[-1])
        # "Typical" = mean over LEGIT training cashouts, back on the raw scale
        # (a geometric mean for log1p features). Shown next to each reason.
        means = x[y == 0].mean(axis=0)
        self.typical = {
            name: float(math.expm1(m)) if _LOG_MASK[i] else float(m)
            for i, (name, m) in enumerate(zip(FEATURE_NAMES, means, strict=True))
        }
        return self

    def _parts(self) -> tuple[StandardScaler, np.ndarray]:
        if self._scaler is None or self._coef is None:
            raise RuntimeError("scorer is not fitted")
        return self._scaler, self._coef

    def _z(self, snapshots: list[FeatureSnapshot]) -> np.ndarray:
        scaler, _ = self._parts()
        return scaler.transform(_transform(np.asarray([s.vector() for s in snapshots])))

    def probability(self, snap: FeatureSnapshot) -> float:
        return self.probabilities([snap])[0]

    def probabilities(self, snapshots: list[FeatureSnapshot]) -> list[float]:
        if not snapshots:
            return []
        _, coef = self._parts()
        return [float(p) for p in expit(self._z(snapshots) @ coef + self._intercept)]

    def contributions(self, snap: FeatureSnapshot) -> dict[str, float]:
        _, coef = self._parts()
        z = self._z([snap])[0]
        return {name: float(coef[i] * z[i]) for i, name in enumerate(FEATURE_NAMES)}

    def explain(self, snap: FeatureSnapshot, top_k: int = 4) -> list[Reason]:
        return build_reasons(snap, self.contributions(snap), self.typical, top_k=top_k)

    def coefficients(self) -> dict[str, float]:
        _, coef = self._parts()
        return {name: float(coef[i]) for i, name in enumerate(FEATURE_NAMES)}
