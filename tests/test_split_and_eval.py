from cashout_guard.eval.metrics import ring_detection, summarize
from cashout_guard.replay import split_by_group


def test_no_group_straddles_the_split(dataset):
    split = split_by_group(dataset.labels)
    sides = {}
    for lab in dataset.labels:
        sides.setdefault(lab.group_id, set()).add(split.is_test(lab))
    assert all(len(s) == 1 for s in sides.values())


def test_every_archetype_has_test_rings(dataset):
    split = split_by_group(dataset.labels)
    test_arch = {lab.archetype for lab in dataset.labels if lab.is_fraud and split.is_test(lab)}
    train_arch = {lab.archetype for lab in dataset.labels if lab.is_fraud and not split.is_test(lab)}
    expected = {"naive_shared", "proxy_rotated", "referral_farm", "fresh_device", "stealth"}
    assert test_arch == train_arch == expected


def test_live_policy_end_to_end(boot):
    labels = boot.dataset.label_map()
    test = [r for r in boot.records if boot.split.is_test(labels[r.account_id])]
    s = summarize(test, labels, set(boot.service.cancelled))
    assert s.fraud.rate(s.fraud.stopped) > 0.7
    assert s.legit.rate(s.legit.held) < 0.05
    rings = ring_detection(boot.service.store, labels)
    assert rings["ring_recall"] > 0.6


def test_reasons_point_toward_fraud_and_read_cleanly(boot):
    reasons = [x for r in boot.records for x in r.reasons]
    assert reasons
    assert all(x.weight > 0 for x in reasons)
    for x in reasons:
        assert " 1 accounts" not in x.message and "1 earn events" not in x.message
        if "(typical: " in x.message:
            value, typical = x.message.split("(typical: ")
            assert typical.rstrip(")") not in value.split()  # never "0 (typical: 0)"


def test_model_weights_follow_domain_direction(boot):
    from cashout_guard.scorer import RISK_DOWN, RISK_UP
    coef = boot.service.scorer.coefficients()
    assert all(coef[f] >= 0 for f in RISK_UP)
    assert all(coef[f] <= 0 for f in RISK_DOWN)
