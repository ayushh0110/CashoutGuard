"""In-memory point-in-time store: accounts, signals, links, groups.

Accounts link when they share a device or payout destination, or one referred the
other, and were created within link_window_hours of each other. IP never links.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from ..models import Account, CashoutRequest, Event, EventType, FeatureSnapshot
from ..reference import is_disposable

LOW_PLAY_USD = 10.0  # earned from play; below this a linked account "barely plays"


class UnionFind:
    """Union-find with path halving; tracks member lists and cashout counts per root."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._members: dict[str, list[str]] = {}
        self._cashouts: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self._parent:
            self._parent[x] = x
            self._members[x] = [x]
            self._cashouts[x] = 0

    def find(self, x: str) -> str:
        parent = self._parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if len(self._members[ra]) < len(self._members[rb]):
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._members[ra].extend(self._members.pop(rb))
        self._cashouts[ra] += self._cashouts.pop(rb)
        return True

    def members(self, x: str) -> list[str]:
        return self._members[self.find(x)]

    def add_cashout(self, x: str) -> None:
        self._cashouts[self.find(x)] += 1

    def cashouts(self, x: str) -> int:
        return self._cashouts[self.find(x)]

    def roots(self) -> list[str]:
        return list(self._members)


@dataclass
class AccountState:
    """Running totals for one account."""

    account: Account
    earned_organic: float = 0.0
    bonus_total: float = 0.0
    num_earn_events: int = 0
    cashouts: int = 0
    cashed_total: float = 0.0
    wallets: set[str] = field(default_factory=set)

    @property
    def balance(self) -> float:
        return self.earned_organic + self.bonus_total - self.cashed_total


@dataclass(frozen=True)
class LinkEdge:
    a: str
    b: str
    signal: str
    value: str
    created_gap_hours: float


class EntityStore:
    """In-memory, point-in-time store of accounts, signals and links."""

    def __init__(
        self,
        *,
        link_window_hours: float = 72.0,
        burst_window_hours: float = 24.0,
    ) -> None:
        self.link_window_hours = link_window_hours
        self.burst_window_hours = burst_window_hours
        self.state: dict[str, AccountState] = {}
        self.by_device: dict[str, set[str]] = defaultdict(set)
        self.by_ip: dict[str, set[str]] = defaultdict(set)
        self.by_wallet: dict[str, set[str]] = defaultdict(set)
        self.children: dict[str, set[str]] = defaultdict(set)
        self.edges: dict[str, list[LinkEdge]] = defaultdict(list)
        self.groups = UnionFind()
        self.clock: datetime | None = None

    # Ingest

    def add_account(self, account: Account) -> None:
        if account.account_id in self.state:
            return
        self._tick(account.created_at)
        acc_id = account.account_id
        self.state[acc_id] = AccountState(account=account)
        self.groups.add(acc_id)
        for other in self.by_device[account.device_id]:
            self._maybe_link(acc_id, other, "device", account.device_id)
        self.by_device[account.device_id].add(acc_id)
        self.by_ip[account.ip].add(acc_id)
        parent = account.referred_by
        if parent and parent in self.state:
            self.children[parent].add(acc_id)
            self._maybe_link(acc_id, parent, "referral", parent)

    def add_event(self, event: Event) -> None:
        """Apply an earn / bonus / cashout event that has already happened."""
        self._tick(event.timestamp)
        st = self._require(event.account_id)
        if event.event_type is EventType.EARN:
            st.earned_organic += event.amount
            st.num_earn_events += 1
        elif event.event_type is EventType.BONUS:
            st.bonus_total += event.amount
        else:
            self.record_cashout(CashoutRequest.from_event(event))

    def record_cashout(self, req: CashoutRequest) -> None:
        """Register a cashout request. Call after deciding on it."""
        self._tick(req.requested_at)
        acc_id = req.account_id
        st = self._require(acc_id)
        st.cashouts += 1
        st.cashed_total += req.amount
        st.wallets.add(req.payout_instrument)
        for other in self.by_wallet[req.payout_instrument]:
            if other != acc_id:
                self._maybe_link(acc_id, other, "wallet", req.payout_instrument)
        self.by_wallet[req.payout_instrument].add(acc_id)
        if req.device_id:
            for other in self.by_device[req.device_id]:
                if other != acc_id:
                    self._maybe_link(acc_id, other, "device", req.device_id)
            self.by_device[req.device_id].add(acc_id)
        if req.ip:
            self.by_ip[req.ip].add(acc_id)
        self.groups.add_cashout(acc_id)

    # Features

    def snapshot(self, req: CashoutRequest) -> FeatureSnapshot:
        """Features for req from what the store knows now. Call before
        record_cashout for the same request, so it does not count itself."""
        st = self._require(req.account_id)
        acc = st.account
        acc_id = acc.account_id
        age_h = max((req.requested_at - acc.created_at).total_seconds() / 3600.0, 0.0)
        age_days = max(age_h / 24.0, 1.0 / 24.0)
        credited = st.earned_organic + st.bonus_total

        wallet_users = self.by_wallet.get(req.payout_instrument, set())
        device_users = self.by_device.get(req.device_id, set()) | self.by_device.get(
            acc.device_id, set()
        )
        ip_users = self.by_ip.get(req.ip, set()) | self.by_ip.get(acc.ip, set())

        # Links the request's own payout destination and device would create are
        # already known, so they count here (without mutating the store).
        roots = {self.groups.find(acc_id)}
        for other in wallet_users | self.by_device.get(req.device_id, set()):
            if other != acc_id and self._within_window(acc_id, other):
                roots.add(self.groups.find(other))
        group_size = sum(len(self.groups.members(r)) for r in roots)
        # Farms barely play; siblings on a shared tablet do. Count linked accounts
        # that have earned almost nothing from play so far.
        low_play = sum(
            1
            for r in roots
            for m in self.groups.members(r)
            if m != acc_id and self.state[m].earned_organic < LOW_PLAY_USD
        )
        own_cashouts = st.cashouts
        group_cashouts = sum(self.groups.cashouts(r) for r in roots)

        return FeatureSnapshot(
            cashout_id=req.cashout_id,
            account_id=acc_id,
            as_of=req.requested_at,
            amount=req.amount,
            account_age_hours=age_h,
            earned_organic=st.earned_organic,
            earn_velocity_per_day=st.earned_organic / age_days,
            bonus_share=st.bonus_total / credited if credited > 0 else 0.0,
            num_earn_events=float(st.num_earn_events),
            prior_cashouts=float(own_cashouts),
            drain_ratio=min(req.amount / st.balance, 5.0) if st.balance > 0 else 5.0,
            device_shared_count=float(len(device_users - {acc_id})),
            wallet_shared_count=float(len(wallet_users - {acc_id})),
            ip_shared_count=float(len(ip_users - {acc_id})),
            referral_children=float(len(self.children.get(acc_id, ()))),
            signup_burst_count=float(self._burst_count(acc_id, req)),
            linked_accounts=float(group_size - 1),
            linked_cashouts=float(group_cashouts - own_cashouts),
            new_device_at_cashout=1.0 if req.device_id and req.device_id != acc.device_id else 0.0,
            disposable_email=1.0 if is_disposable(acc.email_domain) else 0.0,
            linked_low_play=float(low_play),
        )

    # Investigation

    def group_id(self, account_id: str) -> str | None:
        """Id of the account's linked group (None if unlinked). Changes when groups merge."""
        if account_id not in self.state or len(self.groups.members(account_id)) < 2:
            return None
        return "grp_" + min(self.groups.members(account_id))

    def group_members(self, account_id: str) -> list[str]:
        return sorted(self.groups.members(account_id))

    def group_edges(self, account_id: str) -> list[LinkEdge]:
        members = set(self.groups.members(account_id))
        seen: set[tuple[str, str, str]] = set()
        out: list[LinkEdge] = []
        for m in sorted(members):
            for e in self.edges.get(m, []):
                key = (min(e.a, e.b), max(e.a, e.b), e.signal)
                if key not in seen:
                    seen.add(key)
                    out.append(e)
        return out

    def linked_groups(self, min_size: int = 2) -> list[list[str]]:
        return [
            sorted(self.groups.members(r))
            for r in self.groups.roots()
            if len(self.groups.members(r)) >= min_size
        ]

    # Internals

    def _require(self, account_id: str) -> AccountState:
        try:
            return self.state[account_id]
        except KeyError:
            raise KeyError(f"unknown account_id: {account_id}") from None

    def _tick(self, t: datetime) -> None:
        if self.clock is None or t > self.clock:
            self.clock = t

    def _gap_hours(self, a: str, b: str) -> float:
        ca = self.state[a].account.created_at
        cb = self.state[b].account.created_at
        return abs((ca - cb).total_seconds()) / 3600.0

    def _within_window(self, a: str, b: str) -> bool:
        return self._gap_hours(a, b) <= self.link_window_hours

    def _maybe_link(self, a: str, b: str, signal: str, value: str) -> None:
        gap_h = self._gap_hours(a, b)
        if gap_h > self.link_window_hours:
            return
        edge = LinkEdge(a=a, b=b, signal=signal, value=value, created_gap_hours=round(gap_h, 2))
        if not any(e.b == b and e.signal == signal for e in self.edges[a]):
            self.edges[a].append(edge)
            self.edges[b].append(LinkEdge(b, a, signal, value, edge.created_gap_hours))
        self.groups.union(a, b)

    def _burst_count(self, acc_id: str, req: CashoutRequest) -> int:
        """Accounts sharing a device, payout destination or referral with this one and
        created within burst_window_hours of it."""
        acc = self.state[acc_id].account
        related: set[str] = set()
        related |= self.by_device.get(acc.device_id, set())
        related |= self.by_device.get(req.device_id, set())
        related |= self.by_wallet.get(req.payout_instrument, set())
        for w in self.state[acc_id].wallets:
            related |= self.by_wallet.get(w, set())
        related |= self.children.get(acc_id, set())
        if acc.referred_by:
            related.add(acc.referred_by)
        related.discard(acc_id)
        window_s = self.burst_window_hours * 3600.0
        count = 0
        for other in related:
            other_st = self.state.get(other)
            if other_st is None:
                continue
            gap = abs((other_st.account.created_at - acc.created_at).total_seconds())
            if gap <= window_s:
                count += 1
        return count
