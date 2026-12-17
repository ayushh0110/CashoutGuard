"""Synthetic population for a rewards app: honest users, look-alikes and planted
rings. Cashouts never exceed the balance at that moment. Amounts in USD.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .. import paths
from ..config import GeneratorConfig, RingArchetype, load_generator_config
from ..datasets import save_dataset
from ..models import Account, AccountLabel, Dataset, Event, EventType
from ..reference import DISPOSABLE_EMAIL_DOMAINS, LEGIT_EMAIL_DOMAINS

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
_DISPOSABLE = tuple(sorted(DISPOSABLE_EMAIL_DOMAINS))


@dataclass
class _Plan:
    """How one account behaves, before its events are written."""

    account: Account
    label: AccountLabel
    wallet: str
    earn_rate: float  # USD earned from play per day
    events_per_day: float
    active_until: datetime
    cashout_prob: float  # chance of cashing out each time balance is eligible
    drain: tuple[float, float]
    first_cashout_after_h: tuple[float, float] | None = None  # fraud: rush to cash out
    cashout_device: str | None = None
    cashout_ip: str | None = None
    onboarding_boost: float = 0.0
    credits: list[tuple[datetime, EventType, float]] = field(default_factory=list)


class _Builder:
    def __init__(self, cfg: GeneratorConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.plans: list[_Plan] = []
        self.by_id: dict[str, _Plan] = {}
        self.now = EPOCH + timedelta(days=cfg.days + 14)
        self._n: dict[str, int] = defaultdict(int)


    def _id(self, kind: str, width: int = 5) -> str:
        self._n[kind] += 1
        return f"{kind}_{self._n[kind]:0{width}d}"

    def new_ip(self) -> str:
        self._n["ip"] += 1
        n = self._n["ip"]
        return f"10.{n // 65536 % 256}.{n // 256 % 256}.{n % 256}"

    def signup_time(self) -> datetime:
        return EPOCH + timedelta(seconds=self.rng.uniform(0, self.cfg.days * 86400))

    def email(self, disposable_prob: float = 0.0) -> str:
        if self.rng.random() < disposable_prob:
            return self.rng.choice(_DISPOSABLE)
        return self.rng.choice(LEGIT_EMAIL_DOMAINS)


    def _plan(
        self,
        *,
        created: datetime,
        device: str,
        ip: str,
        wallet: str,
        email: str,
        label: dict[str, object],
        earn_rate: float,
        active_days: float,
        cashout_prob: float,
        drain: tuple[float, float],
        referred_by: str | None = None,
        first_cashout_after_h: tuple[float, float] | None = None,
        cashout_device: str | None = None,
        cashout_ip: str | None = None,
    ) -> _Plan:
        acc = Account(
            account_id=self._id("acc"),
            created_at=created,
            email_domain=email,
            device_id=device,
            ip=ip,
            referred_by=referred_by,
        )
        label = {"group_id": acc.account_id, **label}
        plan = _Plan(
            account=acc,
            label=AccountLabel(account_id=acc.account_id, **label),  # type: ignore[arg-type]
            wallet=wallet,
            earn_rate=earn_rate,
            events_per_day=self.rng.uniform(0.15, 0.8),
            active_until=min(created + timedelta(days=active_days), self.now),
            cashout_prob=cashout_prob,
            drain=drain,
            first_cashout_after_h=first_cashout_after_h,
            cashout_device=cashout_device or device,
            cashout_ip=cashout_ip or ip,
        )
        self.plans.append(plan)
        self.by_id[acc.account_id] = plan
        return plan

    def _honest_kwargs(self, rate_mult: float = 1.0) -> dict[str, object]:
        lo, hi = self.cfg.legit.honest_earn_rate_per_day
        return {
            "earn_rate": self.rng.uniform(lo, hi) * rate_mult,
            "cashout_prob": 0.15,
            "drain": self.cfg.legit.honest_cashout_drain,
        }

    def _active_days(self, created: datetime) -> float:
        left = max((self.now - created).total_seconds() / 86400.0, 1.0)
        return self.rng.uniform(min(5.0, left), left)

    def add_honest(self) -> None:
        for _ in range(self.cfg.legit.honest):
            created = self.signup_time()
            self._plan(
                created=created,
                device=self._id("dev"),
                ip=self.new_ip(),
                wallet=self._id("wal"),
                email=self.email(0.02),  # a few honest users do use throwaway mail
                label={"is_fraud": False, "archetype": "honest"},
                active_days=self._active_days(created),
                **self._honest_kwargs(),  # type: ignore[arg-type]
            )

    def add_quick_starters(self) -> None:
        """New users who take a big onboarding offer and cash out within hours."""
        lg = self.cfg.legit
        for _ in range(lg.quick_starters):
            created = self.signup_time()
            plan = self._plan(
                created=created,
                device=self._id("dev"),
                ip=self.new_ip(),
                wallet=self._id("wal"),
                email=self.email(0.02),
                label={"is_fraud": False, "archetype": "quick_starter"},
                active_days=self._active_days(created),
                first_cashout_after_h=(1.0, 24.0),
                **self._honest_kwargs(),  # type: ignore[arg-type]
            )
            plan.onboarding_boost = self.rng.uniform(*lg.quick_start_boost)

    def add_low_engagement(self) -> None:
        """Honest users who look like bonus farmers: bonus-heavy balance, little
        play, cash out the minimum as soon as they can. No links to anyone."""
        lg = self.cfg.legit
        for _ in range(lg.low_engagement):
            created = self.signup_time()
            self._plan(
                created=created,
                device=self._id("dev"),
                ip=self.new_ip(),
                wallet=self._id("wal"),
                email=self.email(0.1),
                label={"is_fraud": False, "archetype": "low_engagement"},
                earn_rate=self.rng.uniform(*lg.low_engagement_rate),
                active_days=self._active_days(created),
                cashout_prob=0.3,
                drain=(0.95, 1.0),
                first_cashout_after_h=(1.0, 72.0),
            )

    def add_power_users(self) -> None:
        lo, hi = self.cfg.legit.power_user_rate_mult
        for _ in range(self.cfg.legit.power_users):
            created = self.signup_time()
            kw = self._honest_kwargs(self.rng.uniform(lo, hi))
            kw["cashout_prob"] = 0.6
            kw["drain"] = (0.85, 1.0)
            self._plan(
                created=created,
                device=self._id("dev"),
                ip=self.new_ip(),
                wallet=self._id("wal"),
                email=self.email(),
                label={"is_fraud": False, "archetype": "power_user"},
                active_days=self._active_days(created),
                first_cashout_after_h=(2.0, 30.0),
                **kw,  # type: ignore[arg-type]
            )

    def add_households(self) -> None:
        lg = self.cfg.legit
        for h in range(lg.households):
            device, home_ip = self._id("dev"), self.new_ip()
            shared_wallet = self._id("wal") if self.rng.random() < lg.household_shared_wallet_prob else None
            same_week = self.rng.random() < lg.household_same_week_prob
            first = self.signup_time()
            for _ in range(self.rng.randint(*lg.household_size)):
                created = (
                    first + timedelta(hours=self.rng.uniform(0, 72))
                    if same_week
                    else self.signup_time()
                )
                self._plan(
                    created=created,
                    device=device,
                    ip=home_ip,
                    wallet=shared_wallet or self._id("wal"),
                    email=self.email(),
                    label={"is_fraud": False, "archetype": "household", "group_id": f"hh_{h:03d}"},
                    active_days=self._active_days(created),
                    **self._honest_kwargs(),  # type: ignore[arg-type]
                )

    def add_office_ips(self) -> None:
        lg = self.cfg.legit
        for o in range(lg.office_ips):
            office_ip = self.new_ip()
            for _ in range(self.rng.randint(*lg.office_ip_users)):
                created = self.signup_time()
                self._plan(
                    created=created,
                    device=self._id("dev"),
                    ip=office_ip,
                    wallet=self._id("wal"),
                    email=self.email(),
                    label={"is_fraud": False, "archetype": "office_ip", "group_id": f"office_{o:03d}"},
                    active_days=self._active_days(created),
                    cashout_ip=office_ip,
                    **self._honest_kwargs(),  # type: ignore[arg-type]
                )

    def add_referral_pairs(self) -> None:
        lg = self.cfg.legit
        for r in range(lg.referral_pairs):
            label = {"is_fraud": False, "archetype": "referral_pair", "group_id": f"ref_{r:03d}"}
            created = self.signup_time()
            referrer = self._plan(
                created=created,
                device=self._id("dev"),
                ip=self.new_ip(),
                wallet=self._id("wal"),
                email=self.email(),
                label=label,
                active_days=self._active_days(created),
                **self._honest_kwargs(),  # type: ignore[arg-type]
            )
            friend_created = min(
                created + timedelta(days=self.rng.uniform(*lg.referral_gap_days)),
                self.now - timedelta(days=1),
            )
            self._plan(
                created=friend_created,
                device=self._id("dev"),
                ip=self.new_ip(),
                wallet=self._id("wal"),
                email=self.email(),
                label=label,
                active_days=self._active_days(friend_created),
                referred_by=referrer.account.account_id,
                **self._honest_kwargs(),  # type: ignore[arg-type]
            )

    def add_rings(self) -> None:
        ring_n = 0
        for name, spec in sorted(self.cfg.ring_archetypes.items()):
            for _ in range(spec.count):
                ring_n += 1
                self._add_ring(f"ring_{ring_n:03d}_{name}", name, spec)

    def _add_ring(self, ring_id: str, archetype: str, spec: RingArchetype) -> None:
        base = EPOCH + timedelta(seconds=self.rng.uniform(0, (self.cfg.days - 14) * 86400))
        op_device, op_ip, op_wallet = self._id("dev"), self.new_ip(), self._id("wal")
        lo, hi = self.cfg.legit.honest_earn_rate_per_day
        honest_mid = (lo + hi) / 2
        size = self.rng.randint(*spec.size)
        times = sorted(base + timedelta(hours=self.rng.uniform(0, spec.burst_hours)) for _ in range(size))
        prev: str | None = None
        for created in times:
            device = op_device if self.rng.random() < spec.share_device else self._id("dev")
            cash_device = (
                op_device if self.rng.random() < spec.cashout_on_operator_device else device
            )
            ip = op_ip if self.rng.random() < spec.share_ip else self.new_ip()
            plan = self._plan(
                created=created,
                device=device,
                ip=ip,
                wallet=op_wallet if self.rng.random() < spec.share_wallet else self._id("wal"),
                email=self.email(spec.disposable_email),
                label={"is_fraud": True, "archetype": archetype, "ring_id": ring_id, "group_id": ring_id},
                earn_rate=honest_mid * self.rng.uniform(*spec.earn_rate_mult),
                active_days=self.rng.uniform(2.0, 12.0),
                cashout_prob=0.5,
                drain=(0.9, 1.0),
                referred_by=prev if (prev and self.rng.random() < spec.referral_chain) else None,
                first_cashout_after_h=spec.cashout_after_hours,
                cashout_device=cash_device,
                cashout_ip=ip,
            )
            prev = plan.account.account_id


    def write_credits(self) -> None:
        cfg = self.cfg
        for plan in self.plans:
            acc = plan.account
            plan.credits.append((acc.created_at + timedelta(minutes=1), EventType.BONUS, cfg.signup_bonus))
            if plan.onboarding_boost > 0:
                parts = self.rng.randint(2, 4)
                for _ in range(parts):
                    t = acc.created_at + timedelta(minutes=self.rng.uniform(10, 360))
                    plan.credits.append((t, EventType.EARN, round(plan.onboarding_boost / parts, 2)))
            span_days = max((plan.active_until - acc.created_at).total_seconds() / 86400.0, 0.05)
            n = max(1, round(span_days * plan.events_per_day))
            per_event = plan.earn_rate / plan.events_per_day
            for _ in range(n):
                t = acc.created_at + timedelta(seconds=self.rng.uniform(600, span_days * 86400))
                amt = round(per_event * self.rng.uniform(0.5, 1.5), 2)
                plan.credits.append((t, EventType.EARN, amt))

        # The referrer is paid once the referred account has earned
        # referral_qualify from play, the qualifying action most apps use.
        for plan in self.plans:
            parent_id = plan.account.referred_by
            if not parent_id:
                continue
            earned = 0.0
            for t, kind, amt in sorted(plan.credits, key=lambda c: c[0]):
                if kind is EventType.EARN:
                    earned += amt
                    if earned >= cfg.referral_qualify:
                        paid_at = t + timedelta(minutes=self.rng.uniform(5, 120))
                        self.by_id[parent_id].credits.append((paid_at, EventType.BONUS, cfg.referral_bonus))
                        break

    def build_events(self) -> list[Event]:
        """Turn each plan's credits into a timeline with cashouts.

        Cashouts are only ever computed from the balance at that moment. Accounts
        with a rush window (rings, power users) cash out as soon as they can after
        it opens; everyone else cashes out now and then once the balance passes
        the minimum.
        """
        min_cash = self.cfg.min_cashout
        events: list[Event] = []
        for plan in self.plans:
            plan.credits.sort(key=lambda c: c[0])
            balance = 0.0
            last_cash: datetime | None = None
            rush_at: datetime | None = None
            if plan.first_cashout_after_h is not None:
                rush_at = plan.account.created_at + timedelta(
                    hours=self.rng.uniform(*plan.first_cashout_after_h)
                )


            for t, kind, amt in plan.credits:
                if t > self.now:
                    break
                if rush_at is not None and rush_at <= t:
                    if self._can_cash(rush_at, last_cash, balance, min_cash):
                        balance = self._cashout(events, plan, rush_at, balance)
                        last_cash, rush_at = rush_at, None
                    else:
                        # not enough yet: cash out right after the next credit lands
                        rush_at = t + timedelta(minutes=self.rng.uniform(1, 45))
                events.append(self._credit(plan, t, kind, amt))
                balance += amt
                if rush_at is None and self.rng.random() < plan.cashout_prob:
                    when = t + timedelta(hours=self.rng.uniform(0.1, 36))
                    if self._can_cash(when, last_cash, balance, min_cash):
                        balance = self._cashout(events, plan, when, balance)
                        last_cash = when
            if rush_at is not None and self._can_cash(rush_at, last_cash, balance, min_cash):
                self._cashout(events, plan, rush_at, balance)
        events.sort(key=lambda e: (e.timestamp, e.event_id))
        return events

    def _can_cash(
        self, t: datetime, last_cash: datetime | None, balance: float, min_cash: float
    ) -> bool:
        gap_ok = last_cash is None or t >= last_cash + timedelta(minutes=30)
        return gap_ok and t <= self.now and balance >= min_cash

    def _credit(self, plan: _Plan, t: datetime, kind: EventType, amt: float) -> Event:
        return Event(
            event_id=self._id("evt", 7),
            account_id=plan.account.account_id,
            event_type=kind,
            timestamp=t,
            amount=amt,
        )

    def _cashout(self, events: list[Event], plan: _Plan, when: datetime, balance: float) -> float:
        amount = round(balance * self.rng.uniform(*plan.drain), 2)
        amount = max(min(amount, balance), 0.01)
        events.append(
            Event(
                event_id=self._id("cash", 6),
                account_id=plan.account.account_id,
                event_type=EventType.CASHOUT,
                timestamp=when,
                amount=amount,
                payout_instrument=plan.wallet,
                device_id=plan.cashout_device,
                ip=plan.cashout_ip,
            )
        )
        return balance - amount

    def build(self) -> Dataset:
        self.add_honest()
        self.add_quick_starters()
        self.add_low_engagement()
        self.add_power_users()
        self.add_households()
        self.add_office_ips()
        self.add_referral_pairs()
        self.add_rings()
        self.write_credits()
        events = self.build_events()
        plans = sorted(self.plans, key=lambda p: p.account.account_id)
        return Dataset(
            accounts=[p.account for p in plans],
            events=events,
            labels=[p.label for p in plans],
        )


def generate(cfg: GeneratorConfig | None = None) -> Dataset:
    """Build the dataset. Same config and seed -> identical output."""
    return _Builder(cfg or load_generator_config()).build()


def summarize(dataset: Dataset) -> str:
    labels = dataset.label_map()
    cash = [e for e in dataset.events if e.event_type is EventType.CASHOUT]
    fraud_cash = sum(1 for e in cash if labels[e.account_id].is_fraud)
    rings = {lab.ring_id for lab in dataset.labels if lab.ring_id}
    fraud_acc = sum(1 for lab in dataset.labels if lab.is_fraud)
    return (
        f"{len(dataset.accounts)} accounts ({fraud_acc} fraud in {len(rings)} rings), "
        f"{len(dataset.events)} events, {len(cash)} cashouts "
        f"({fraud_cash} fraud, {fraud_cash / max(len(cash), 1):.2%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic dataset.")
    parser.add_argument("--out", default=str(paths.SYNTHETIC_DIR))
    args = parser.parse_args()
    dataset = generate()
    save_dataset(dataset, Path(args.out))
    print(f"Wrote {args.out}: {summarize(dataset)}")



if __name__ == "__main__":
    main()
