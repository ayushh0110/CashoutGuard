from collections import defaultdict

from cashout_guard.generator.synthetic import generate
from cashout_guard.models import Account, EventType
from cashout_guard.replay import timeline


def test_same_seed_same_data(cfg, dataset):
    again = generate(cfg)
    assert again == dataset


def test_cashouts_never_exceed_balance(dataset):
    balance = defaultdict(float)
    for item in timeline(dataset):
        if isinstance(item, Account):
            continue
        if item.event_type is EventType.CASHOUT:
            assert item.amount <= balance[item.account_id] + 1e-6, item
            balance[item.account_id] -= item.amount
        else:
            balance[item.account_id] += item.amount


def test_no_event_before_signup(dataset):
    created = {a.account_id: a.created_at for a in dataset.accounts}
    assert all(e.timestamp >= created[e.account_id] for e in dataset.events)


def test_every_ring_has_members_and_a_group(dataset):
    rings = defaultdict(list)
    for lab in dataset.labels:
        if lab.is_fraud:
            assert lab.ring_id and lab.group_id == lab.ring_id
            rings[lab.ring_id].append(lab.account_id)
    assert rings and all(len(m) >= 3 for m in rings.values())


def test_realistic_base_rate(dataset):
    labels = dataset.label_map()
    cash = [e for e in dataset.events if e.event_type is EventType.CASHOUT]
    rate = sum(labels[e.account_id].is_fraud for e in cash) / len(cash)
    assert 0.005 < rate < 0.06
