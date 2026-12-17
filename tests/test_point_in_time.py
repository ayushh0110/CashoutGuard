"""A decision only sees the past: truncating history must not change any feature."""

from cashout_guard.models import Dataset, EventType
from cashout_guard.replay import collect_snapshots


def test_features_ignore_the_future(dataset):
    cash = [e for e in dataset.events if e.event_type is EventType.CASHOUT]
    cutoff = cash[len(cash) // 2].timestamp
    truncated = Dataset(
        accounts=[a for a in dataset.accounts if a.created_at <= cutoff],
        events=[e for e in dataset.events if e.timestamp <= cutoff],
        labels=dataset.labels,
    )
    full = {s.cashout_id: s for s in collect_snapshots(dataset)}
    part = {s.cashout_id: s for s in collect_snapshots(truncated)}
    assert len(part) > 100
    for cid, snap in part.items():
        assert snap == full[cid], cid
