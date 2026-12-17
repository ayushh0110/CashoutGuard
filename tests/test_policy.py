import pytest
from pydantic import ValidationError

from cashout_guard.models import Decision
from cashout_guard.policy import Policy
from tests.conftest import account, cashout


def _policy(rules=()):
    return Policy.model_validate({"version": "t", "thresholds": {"review_at": 0.5, "block_at": 0.9},
                                  "rules": list(rules)})


def _snap(store):
    store.add_account(account("a", 0, device="d"))
    return store.snapshot(cashout("c", "a", 2, wallet="w"))


def test_thresholds(store):
    p, s = _policy(), _snap(store)
    assert p.apply(s, 0.1)[0] is Decision.APPROVE
    assert p.apply(s, 0.6)[0] is Decision.REVIEW
    assert p.apply(s, 0.95)[0] is Decision.BLOCK


def test_rules_only_escalate(store):
    rule = {"id": "young", "when": {"account_age_hours": {"lte": 24}}, "action": "review"}
    p, s = _policy([rule]), _snap(store)
    final, model, fired = p.apply(s, 0.95)
    assert final is Decision.BLOCK and model is Decision.BLOCK and fired == ["young"]
    final, _, fired = p.apply(s, 0.1)
    assert final is Decision.REVIEW and fired == ["young"]


def test_unknown_feature_is_rejected():
    with pytest.raises(ValidationError):
        _policy([{"id": "x", "when": {"no_such_feature": {"gte": 1}}, "action": "block"}])


def test_thresholds_must_be_ordered():
    with pytest.raises(ValidationError):
        Policy.model_validate({"version": "t", "thresholds": {"review_at": 0.9, "block_at": 0.5}})
