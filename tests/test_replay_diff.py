from cashout_guard import paths
from cashout_guard.config import load_yaml
from cashout_guard.policy import load_policy
from cashout_guard.replay.diff import Guardrails, _limit, compare


def test_limit_semantics():
    assert _limit("x", base=0.01, cand=0.01, limit=0.02).status == "pass"
    assert _limit("x", base=0.06, cand=0.06, limit=0.05).status == "warn"   # known issue
    assert _limit("x", base=0.06, cand=0.07, limit=0.05).status == "FAIL"   # made it worse
    assert _limit("x", base=0.01, cand=0.07, limit=0.05).status == "FAIL"


def _guardrails():
    return Guardrails.model_validate(load_yaml(paths.POLICIES_DIR / "guardrails.yaml"))


def test_same_policy_changes_nothing(dataset, live_policy):
    rep = compare(dataset, live_policy, live_policy, _guardrails(), split="all")
    assert rep["decisions_changed"] == 0 and rep["passed"]


def test_device_sweep_is_blocked_by_guardrails(dataset, live_policy):
    cand = load_policy(paths.POLICIES_DIR / "v2_device_sweep.yaml")
    rep = compare(dataset, live_policy, cand, _guardrails(), split="all")
    failed = {g["name"] for g in rep["guardrails"] if g["status"] == "FAIL"}
    assert not rep["passed"] and "segment held: household" in failed


def test_policy_files_load():
    files = list(paths.POLICIES_DIR.glob("v*.yaml"))
    assert len(files) >= 4
    for p in files:
        assert load_policy(p).version == p.stem


def test_replay_paused_sees_only_the_past(boot):
    from datetime import timedelta

    from cashout_guard.engine import EntityStore
    from cashout_guard.replay.core import replay_paused
    from cashout_guard.service import DecisionService

    picks = boot.records[100:103]
    svc = DecisionService(EntityStore(), boot.service.scorer, boot.service.policy, budget_ms=None)
    seen = []
    for r in replay_paused(boot.dataset, svc, [(r.requested_at + timedelta(hours=1), r) for r in picks]):
        assert svc.store.clock is not None
        assert svc.store.clock <= r.requested_at + timedelta(hours=1)
        assert svc.get_record(r.cashout_id).decision is r.decision
        seen.append(r.cashout_id)
    assert sorted(seen) == sorted(r.cashout_id for r in picks)
