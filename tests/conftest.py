"""Shared fixtures: a small, deterministic population so the suite runs in seconds."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cashout_guard import paths
from cashout_guard.config import GeneratorConfig, load_generator_config
from cashout_guard.engine import EntityStore
from cashout_guard.generator.synthetic import generate
from cashout_guard.models import Account, CashoutRequest, Dataset
from cashout_guard.policy import Policy, load_policy
from cashout_guard.replay import Bootstrapped, bootstrap

T0 = datetime(2026, 3, 1, tzinfo=UTC)


def small_config() -> GeneratorConfig:
    cfg = load_generator_config()
    legit = cfg.legit.model_copy(update={
        "honest": 700, "quick_starters": 120, "low_engagement": 120, "power_users": 30,
        "households": 15, "office_ips": 3, "referral_pairs": 30,
    })
    rings = {k: v.model_copy(update={"count": 3}) for k, v in cfg.ring_archetypes.items()}
    return cfg.model_copy(update={"legit": legit, "ring_archetypes": rings})


@pytest.fixture(scope="session")
def cfg() -> GeneratorConfig:
    return small_config()


@pytest.fixture(scope="session")
def dataset(cfg: GeneratorConfig) -> Dataset:
    return generate(cfg)


@pytest.fixture(scope="session")
def live_policy() -> Policy:
    return load_policy(paths.LIVE_POLICY)


@pytest.fixture(scope="session")
def boot(dataset: Dataset, live_policy: Policy) -> Bootstrapped:
    return bootstrap(dataset, live_policy)


def account(acc_id: str, hours: float, device: str, ip: str = "", referred_by: str | None = None,
            email: str = "gmail.com") -> Account:
    return Account(account_id=acc_id, created_at=T0 + timedelta(hours=hours), email_domain=email,
                   device_id=device, ip=ip or f"ip_{acc_id}", referred_by=referred_by)


def cashout(cid: str, acc_id: str, hours: float, wallet: str, amount: float = 5.0,
            device: str = "", ip: str = "") -> CashoutRequest:
    return CashoutRequest(cashout_id=cid, account_id=acc_id, amount=amount, payout_instrument=wallet,
                          device_id=device or f"dev_{acc_id}", ip=ip or f"ip_{acc_id}",
                          requested_at=T0 + timedelta(hours=hours))


@pytest.fixture
def store() -> EntityStore:
    return EntityStore(link_window_hours=72, burst_window_hours=24)
