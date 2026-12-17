import json
from types import SimpleNamespace

from cashout_guard.copilot import CaseNote, Citation, Claim, draft_llm, draft_template, verify
from cashout_guard.copilot.checker import check_claim, resolve
from cashout_guard.models import Decision

OUT = {"t1": {"decision": "block", "probability": 0.9712, "fired_rules": ["wallet_farm"],
              "reasons": ["wallet used by 6 other accounts (typical: 0)"],
              "features": {"bonus_share": 0.81}}}


def test_resolve_paths():
    assert resolve(OUT["t1"], "reasons[0]").startswith("wallet")
    assert resolve(OUT["t1"], "features.bonus_share") == 0.81


def _probe(text, path):
    return check_claim(Claim(text=text, cites=[Citation(call_id="t", path=path)]), PROBE)


PROBE = {"t": {"probability": 0.62, "at": "2026-01-14T09:30:00+00:00", "who": "acc_00042",
               "count": 3, "reasons": ["payout destination used by 6 other accounts (typical: 0)"],
               "features": {f"f{i}": i for i in range(20)}}}


def test_checker_rejects_loose_matches():
    assert _probe("P(fraud) 1.", "probability")              # 1 must not match 0.62
    assert _probe("Shared with 62 accounts.", "probability")  # no silent x100 without %
    assert _probe("14 days old, 30 others.", "at")            # numbers inside timestamps
    assert _probe("Linked to 42 accounts.", "who")            # numbers inside ids
    assert _probe("12x the usual.", "count")                  # number glued to a letter
    assert _probe("3 things.", "features")                    # citing a whole object
    assert _probe("3 things.", "")
    assert _probe("Used by 6 other accounts.", "reasons[0]") is None
    assert _probe("62% likely.", "probability") is None
    assert _probe("3 cashouts.", "count") is None


def test_unsupported_summary_is_replaced():
    note = CaseNote(cashout_id="c", recommendation="hold", summary="Ring of 40 accounts.",
                    claims=[Claim(text="Rules fired: wallet_farm.",
                                  cites=[Citation(call_id="t1", path="fired_rules")])])
    out = verify(note, OUT, {"decision": "review"}, {"blocked_members": 0})
    assert "40" not in out.summary and not out.verified


def test_numbers_must_match_cited_evidence():
    ok = Claim(text="P(fraud) 0.97, 81% bonus.",
               cites=[Citation(call_id="t1", path="probability"),
                      Citation(call_id="t1", path="features.bonus_share")])
    assert check_claim(ok, OUT) is None
    made_up = Claim(text="Wallet used by 9 accounts.",
                    cites=[Citation(call_id="t1", path="reasons[0]")])
    assert "9" in check_claim(made_up, OUT)
    no_cite = Claim(text="Looks like a ring.")
    assert check_claim(no_cite, OUT) == "no citation"
    bad_path = Claim(text="x", cites=[Citation(call_id="t1", path="features.nope")])
    assert "does not exist" in check_claim(bad_path, OUT)


def test_release_on_a_block_becomes_escalate():
    note = CaseNote(cashout_id="c", recommendation="release", summary="",
                    claims=[Claim(text="Rules fired: wallet_farm.",
                                  cites=[Citation(call_id="t1", path="fired_rules")])])
    out = verify(note, OUT, OUT["t1"], {"blocked_members": 0})
    assert out.recommendation == "escalate" and out.verified


def test_template_notes_pass_the_checker(boot):
    held = [r for r in boot.records if r.decision is not Decision.APPROVE][:20]
    for r in held:
        note = draft_template(boot.service, r.cashout_id)
        assert note.verified, note.issues
        assert note.recommendation in {"release", "hold", "escalate"}


def _reply(content="", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _fake_llm(account_id, final_json):
    """A scripted model: one tool call, then a final answer."""
    calls = {"n": 0}

    def completion(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            fn = SimpleNamespace(name="get_account", arguments=json.dumps({"account_id": account_id}))
            tc = SimpleNamespace(id="x1", function=fn, model_dump=lambda: {"id": "x1"})
            return _reply(tool_calls=[tc])
        return _reply(content=final_json)
    return completion


def test_llm_note_with_invented_number_is_caught(boot):
    r = next(r for r in boot.records if r.decision is Decision.BLOCK)
    final = json.dumps({
        "recommendation": "release",
        "summary": "s",
        "claims": [
            {"text": f"Decided {r.decision.value}.", "cites": [{"call_id": "t1", "path": "decision"}]},
            {"text": "The wallet is shared by 4242 accounts.",
             "cites": [{"call_id": "t1", "path": "features"}]},
        ],
    })
    note = draft_llm(boot.service, r.cashout_id, model="fake",
                     completion=_fake_llm(r.account_id, final))
    assert note.recommendation == "escalate"               # release on a block is not allowed
    assert note.dropped_claims == ["The wallet is shared by 4242 accounts."]
    assert not note.verified
    assert [c["tool"] for c in note.tool_calls][:3] == ["get_decision", "get_linked_accounts", "get_account"]
    assert note.raw_recommendation == "release"


def test_repair_round_fixes_a_rejected_claim(boot):
    r = next(r for r in boot.records if r.decision is Decision.REVIEW and not r.fired_rules)
    bad = json.dumps({"recommendation": "release", "summary": "s",
                      "claims": [{"text": "Wallet shared by 4242 accounts.",
                                  "cites": [{"call_id": "t1", "path": "probability"}]}]})
    good = json.dumps({"recommendation": "release", "summary": "s",
                       "claims": [{"text": f"Policy {r.policy_version} sent it to review.",
                                   "cites": [{"call_id": "t1", "path": "policy_version"}]}]})
    replies = iter([bad, good])

    def completion(**kw):
        return _reply(content=next(replies))

    note = draft_llm(boot.service, r.cashout_id, model="fake", completion=completion)
    assert note.repaired and note.verified and not note.dropped_claims
    assert note.raw_recommendation == "release"


def test_case_history_uses_training_split_only(boot):
    from datetime import timedelta

    from cashout_guard.copilot.history import build_case_history

    hist = build_case_history(boot, timedelta(hours=24))
    labels = boot.dataset.label_map()
    train_held = sum(
        1 for r in boot.records
        if r.decision is not Decision.APPROVE and not boot.split.is_test(labels[r.account_id])
    )
    assert len(hist.cases) == train_held
    look = hist.lookup(False, "0.7-0.8", hist.cases[0].signals)
    for key in ("same_band_and_signals", "same_signals", "same_score_band"):
        assert 0 <= look[key]["fraud"] <= look[key]["held"]


def test_evidence_rule_uses_closest_comparison_with_enough_cases():
    from cashout_guard.copilot.history import evidence_recommendation

    def look(*tallies):
        keys = ("same_band_and_signals", "same_signals", "same_score_band")
        counts = {k: {"held": h, "fraud": f} for k, (h, f) in zip(keys, tallies, strict=True)}
        return {"hard_blocker": False, **counts}

    assert evidence_recommendation(look((20, 1), (50, 20), (50, 20))) == "release"
    assert evidence_recommendation(look((4, 0), (30, 6), (50, 0))) == "hold"   # too few, next one
    assert evidence_recommendation(look((4, 0), (5, 0), (6, 0))) == "hold"     # nothing reaches 10
    assert evidence_recommendation({"hard_blocker": True}) == "escalate"


def test_llm_gets_similar_cases_when_history_is_loaded(boot):
    from datetime import timedelta

    from cashout_guard.copilot.history import build_case_history

    hist = build_case_history(boot, timedelta(hours=24))
    r = next(r for r in boot.records if r.decision is Decision.REVIEW)
    seen: list[dict] = []

    def completion(**kw):
        seen.append(kw)
        return _reply(content=json.dumps({"recommendation": "Hold ", "summary": "s", "claims": []}))

    note = draft_llm(boot.service, r.cashout_id, model="fake", completion=completion, history=hist)
    assert "get_similar_cases" in seen[0]["messages"][1]["content"]
    assert "get_similar_cases" in {t["function"]["name"] for t in seen[0]["tools"]}
    assert note.recommendation == "hold"   # case and whitespace normalised
    assert [c["tool"] for c in note.tool_calls][:4] == [
        "get_decision", "get_linked_accounts", "get_account", "get_similar_cases"]


def test_without_history_the_tool_is_not_offered(boot):
    r = next(r for r in boot.records if r.decision is Decision.REVIEW)
    seen: list[dict] = []

    def completion(**kw):
        seen.append(kw)
        return _reply(content=json.dumps({"recommendation": "hold", "summary": "s", "claims": []}))

    draft_llm(boot.service, r.cashout_id, model="fake", completion=completion)
    assert "get_similar_cases" not in {t["function"]["name"] for t in seen[0]["tools"]}


def test_closest_comparison_skips_groups_that_are_too_small():
    from cashout_guard.copilot.history import closest_comparison

    tallies = {"same_band_and_signals": {"held": 6, "fraud": 0},
               "same_signals": {"held": 11, "fraud": 0},
               "same_score_band": {"held": 24, "fraud": 4}}
    picked = closest_comparison(tallies)
    assert picked == {"basis": "same_signals", "held": 11, "fraud": 0, "within_tolerance": True}
    assert closest_comparison({k: {"held": 3, "fraud": 0} for k in tallies}) is None
