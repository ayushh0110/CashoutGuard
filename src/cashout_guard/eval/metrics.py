"""Metrics shared by the eval report and the policy replay diff."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..engine import EntityStore
from ..models import AccountLabel, Decision, DecisionRecord

LEGIT_SEGMENTS: tuple[str, ...] = (
    "honest",
    "quick_starter",
    "low_engagement",
    "power_user",
    "household",
    "office_ip",
    "referral_pair",
)


@dataclass
class Bucket:
    """Decision counts and money for one slice of cashouts."""

    n: int = 0
    approve: int = 0
    review: int = 0
    block: int = 0
    amount: float = 0.0
    amount_held: float = 0.0
    amount_blocked: float = 0.0
    cancelled: int = 0
    amount_cancelled: float = 0.0

    def add(self, r: DecisionRecord, cancelled: bool = False) -> None:
        self.n += 1
        self.amount += r.amount
        if r.decision is Decision.APPROVE:
            self.approve += 1
            if cancelled:
                self.cancelled += 1
                self.amount_cancelled += r.amount
        elif r.decision is Decision.REVIEW:
            self.review += 1
            self.amount_held += r.amount
        else:
            self.block += 1
            self.amount_held += r.amount
            self.amount_blocked += r.amount

    @property
    def held(self) -> int:
        return self.review + self.block

    @property
    def stopped(self) -> int:
        """Held at decision time, or approved and then cancelled by a group freeze."""
        return self.held + self.cancelled

    @property
    def amount_paid_out(self) -> float:
        return self.amount - self.amount_held - self.amount_cancelled

    def rate(self, k: int) -> float:
        return k / self.n if self.n else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "cashouts": self.n,
            "approve_rate": round(self.rate(self.approve), 4),
            "review_rate": round(self.rate(self.review), 4),
            "block_rate": round(self.rate(self.block), 4),
            "held_rate": round(self.rate(self.held), 4),
            "cancelled_rate": round(self.rate(self.cancelled), 4),
            "stopped_rate": round(self.rate(self.stopped), 4),
            "amount": round(self.amount, 2),
            "amount_held": round(self.amount_held, 2),
            "amount_blocked": round(self.amount_blocked, 2),
            "amount_cancelled": round(self.amount_cancelled, 2),
            "amount_paid_out": round(self.amount_paid_out, 2),
        }


@dataclass
class DecisionSummary:
    fraud: Bucket = field(default_factory=Bucket)
    legit: Bucket = field(default_factory=Bucket)
    by_archetype: dict[str, Bucket] = field(default_factory=lambda: defaultdict(Bucket))

    @property
    def total(self) -> int:
        return self.fraud.n + self.legit.n

    def per_1k(self, k: int) -> float:
        return 1000.0 * k / self.total if self.total else 0.0

    def as_dict(self) -> dict[str, object]:
        reviews = self.fraud.review + self.legit.review
        blocks = self.fraud.block + self.legit.block
        return {
            "cashouts": self.total,
            "fraud": self.fraud.as_dict(),
            "legit": self.legit.as_dict(),
            "reviews_per_1k": round(self.per_1k(reviews), 2),
            "blocks_per_1k": round(self.per_1k(blocks), 2),
            "by_archetype": {k: v.as_dict() for k, v in sorted(self.by_archetype.items())},
        }


def summarize(
    records: list[DecisionRecord],
    labels: dict[str, AccountLabel],
    cancelled: set[str] | frozenset[str] = frozenset(),
) -> DecisionSummary:
    out = DecisionSummary()
    for r in records:
        lab = labels[r.account_id]
        was_cancelled = r.cashout_id in cancelled
        (out.fraud if lab.is_fraud else out.legit).add(r, was_cancelled)
        out.by_archetype[lab.archetype].add(r, was_cancelled)
    return out


def ring_bootstrap_ci(
    records: list[DecisionRecord],
    labels: dict[str, AccountLabel],
    *,
    cancelled: set[str] | frozenset[str] = frozenset(),
    count_cancelled: bool = False,
    iters: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """90% CI for the fraud held (or stopped) rate, resampling whole RINGS:
    cashouts in a ring are correlated, so resampling single cashouts would
    understate the spread."""
    per_ring: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in records:
        lab = labels[r.account_id]
        if lab.is_fraud and lab.ring_id:
            stopped = r.decision is not Decision.APPROVE or (
                count_cancelled and r.cashout_id in cancelled
            )
            per_ring[lab.ring_id][0] += int(stopped)
            per_ring[lab.ring_id][1] += 1
    if not per_ring:
        return (0.0, 0.0)
    held = np.array([v[0] for v in per_ring.values()], dtype=float)
    total = np.array([v[1] for v in per_ring.values()], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(held), size=(iters, len(held)))
    rates = held[idx].sum(axis=1) / total[idx].sum(axis=1)
    return (float(np.quantile(rates, 0.05)), float(np.quantile(rates, 0.95)))


def latency(records: list[DecisionRecord]) -> dict[str, float]:
    lat = np.array([r.latency_ms for r in records if not r.fail_safe], dtype=float)
    if lat.size == 0:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "p50_ms": round(float(np.quantile(lat, 0.50)), 3),
        "p95_ms": round(float(np.quantile(lat, 0.95)), 3),
        "p99_ms": round(float(np.quantile(lat, 0.99)), 3),
    }


def ring_detection(
    store: EntityStore,
    labels: dict[str, AccountLabel],
    *,
    groups: set[str] | None = None,
) -> dict[str, object]:
    """Compare linked groups in the store with planted rings.

    A planted ring counts as found when at least half its members sit in one
    linked group. Precision: of the linked groups (size >= 2), how many are
    mostly fraud. groups restricts both sides to the given split.
    """

    def in_scope(acc: str) -> bool:
        return groups is None or labels[acc].group_id in groups

    linked = [g for g in store.linked_groups(min_size=2) if any(in_scope(a) for a in g)]
    where: dict[str, int] = {}
    for i, g in enumerate(linked):
        for a in g:
            where[a] = i

    planted: dict[str, list[str]] = defaultdict(list)
    for acc, lab in labels.items():
        if lab.is_fraud and lab.ring_id and in_scope(acc):
            planted[lab.ring_id].append(acc)

    by_arch: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    missed: list[dict[str, object]] = []
    found = 0
    for ring_id, members in sorted(planted.items()):
        arch = labels[members[0]].archetype
        counts: dict[int, int] = defaultdict(int)
        for a in members:
            if a in where:
                counts[where[a]] += 1
        best = max(counts.values(), default=0)
        hit = best * 2 >= len(members) and best >= 2
        found += int(hit)
        by_arch[arch][0] += int(hit)
        by_arch[arch][1] += 1
        if not hit:
            missed.append({"ring_id": ring_id, "archetype": arch, "size": len(members),
                           "largest_linked_share": f"{best}/{len(members)}"})

    mostly_fraud = sum(
        1 for g in linked if sum(labels[a].is_fraud for a in g) * 2 > len(g)
    )
    legit_groups = [g for g in linked if sum(labels[a].is_fraud for a in g) * 2 <= len(g)]
    legit_kinds: dict[str, int] = defaultdict(int)
    for g in legit_groups:
        legit_kinds[labels[g[0]].archetype] += 1
    return {
        "planted_rings": len(planted),
        "rings_found": found,
        "ring_recall": round(found / len(planted), 4) if planted else 0.0,
        "linked_groups": len(linked),
        "linked_groups_mostly_fraud": mostly_fraud,
        "ring_precision": round(mostly_fraud / len(linked), 4) if linked else 0.0,
        "legit_linked_groups_by_kind": dict(sorted(legit_kinds.items())),
        "by_archetype": {k: {"found": v[0], "planted": v[1]} for k, v in sorted(by_arch.items())},
        "missed": missed,
    }
