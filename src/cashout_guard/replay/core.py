"""Replay history through the same engine the API uses: training, eval, policy diffs
and the API warm start.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import TypeVar

from ..config import GeneratorConfig, load_generator_config
from ..engine import EntityStore
from ..models import (
    Account,
    AccountLabel,
    CashoutRequest,
    Dataset,
    DecisionRecord,
    Event,
    EventType,
    FeatureSnapshot,
)
from ..policy import Policy
from ..scorer import CashoutScorer
from ..service import DecisionService


def timeline(dataset: Dataset) -> Iterator[Account | Event]:
    """Signups and events in time order (a signup sorts before events at the same instant)."""
    items: list[tuple[object, int, str, Account | Event]] = [
        (a.created_at, 0, a.account_id, a) for a in dataset.accounts
    ]
    items += [(e.timestamp, 1, e.event_id, e) for e in dataset.events]
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    for *_, item in items:
        yield item


def collect_snapshots(dataset: Dataset, store: EntityStore | None = None) -> list[FeatureSnapshot]:
    """Point-in-time features for every cashout in the dataset."""
    store = store or EntityStore()
    snaps: list[FeatureSnapshot] = []
    for item in timeline(dataset):
        if isinstance(item, Account):
            store.add_account(item)
        elif item.event_type is EventType.CASHOUT:
            req = CashoutRequest.from_event(item)
            snaps.append(store.snapshot(req))
            store.record_cashout(req)
        else:
            store.add_event(item)
    return snaps


def replay(dataset: Dataset, service: DecisionService) -> list[DecisionRecord]:
    """Feed history through a live service; returns the decision for every cashout."""
    out: list[DecisionRecord] = []
    for item in timeline(dataset):
        if isinstance(item, Account):
            service.ingest_account(item)
        else:
            rec = service.ingest_event(item)
            if rec is not None:
                out.append(rec)
    return out


T = TypeVar("T")


def replay_paused(
    dataset: Dataset, service: DecisionService, pauses: list[tuple[datetime, T]]
) -> Iterator[T]:
    """Feed history through service, stopping at each pause time.

    Yields each pause's payload once everything up to its time has been ingested and
    nothing after it has, so whatever runs at the pause sees only the past.
    """
    pending = sorted(pauses, key=lambda p: p[0])
    i = 0
    for item in timeline(dataset):
        t = item.created_at if isinstance(item, Account) else item.timestamp
        while i < len(pending) and pending[i][0] < t:
            yield pending[i][1]
            i += 1
        if isinstance(item, Account):
            service.ingest_account(item)
        else:
            service.ingest_event(item)
    for _, payload in pending[i:]:
        yield payload


# Train / test split by group


@dataclass(frozen=True)
class Split:
    test_groups: frozenset[str]

    def is_test(self, label: AccountLabel) -> bool:
        return label.group_id in self.test_groups


def split_by_group(labels: list[AccountLabel], cfg: GeneratorConfig | None = None) -> Split:
    """Hold out whole groups: a ring, a household or a referral pair is never split.

    Rings are held out per archetype so every attack type appears in the test set.
    """
    cfg = cfg or load_generator_config()
    rng = random.Random(cfg.seed + 1)
    frac = cfg.split.test_fraction
    rings: dict[str, set[str]] = {}
    legit_groups: set[str] = set()
    for lab in labels:
        if lab.is_fraud:
            rings.setdefault(lab.archetype, set()).add(lab.group_id)
        else:
            legit_groups.add(lab.group_id)
    test: set[str] = set()
    for archetype in sorted(rings):
        groups = sorted(rings[archetype])
        rng.shuffle(groups)
        test.update(groups[: max(1, round(len(groups) * frac))])
    legit = sorted(legit_groups)
    rng.shuffle(legit)
    test.update(legit[: round(len(legit) * frac)])
    return Split(test_groups=frozenset(test))


def train_scorer(
    snapshots: list[FeatureSnapshot],
    labels: dict[str, AccountLabel],
    *,
    include: set[str] | None = None,
    exclude_archetypes: set[str] | None = None,
) -> CashoutScorer:
    """Fit on cashouts from accounts in include (default: all)."""
    rows, ys = [], []
    for s in snapshots:
        lab = labels[s.account_id]
        if include is not None and s.account_id not in include:
            continue
        if exclude_archetypes and lab.archetype in exclude_archetypes:
            continue
        rows.append(s)
        ys.append(lab.is_fraud)
    return CashoutScorer().fit(rows, ys)


# Service bootstrap (used by the API, MCP server and copilot eval)


@dataclass
class Bootstrapped:
    service: DecisionService
    dataset: Dataset
    split: Split
    records: list[DecisionRecord]


def bootstrap(
    dataset: Dataset,
    policy: Policy,
    *,
    shadow_policy: Policy | None = None,
    budget_ms: float | None = None,
    scorer: CashoutScorer | None = None,
) -> Bootstrapped:
    """Train on the train split (unless a scorer is given), then replay all
    history through a fresh service.

    budget_ms defaults to None during replay: a wall-clock deadline would
    make results depend on machine load. The live API sets it.
    """
    labels = dataset.label_map()
    split = split_by_group(dataset.labels)
    if scorer is None:
        train_ids = {a for a, lab in labels.items() if not split.is_test(lab)}
        scorer = train_scorer(collect_snapshots(dataset), labels, include=train_ids)
    service = DecisionService(
        EntityStore(), scorer, policy, shadow_policy=shadow_policy, budget_ms=budget_ms
    )
    records = replay(dataset, service)
    return Bootstrapped(service=service, dataset=dataset, split=split, records=records)
