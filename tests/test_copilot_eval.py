"""The LLM eval end to end, with stand-in models instead of a provider."""

import json
import re
from types import SimpleNamespace

import pytest

from cashout_guard.copilot.evaluate import EvalConfig, render, run_eval
from cashout_guard.copilot.history import evidence_recommendation


def _reply(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _faithful(**kw):
    """Reads get_similar_cases from the prompt and follows the evidence rule, citing its counts."""
    prompt = kw["messages"][1]["content"]
    m = re.search(r"^(t\d+) get_similar_cases -> (.*)$", prompt, re.M)
    d = re.search(r"^(t\d+) get_decision -> ", prompt, re.M)
    sim_id, similar = m.group(1), json.loads(m.group(2))
    rec = evidence_recommendation(similar)
    band = similar["same_score_band"]
    return _reply(json.dumps({
        "recommendation": rec,
        "summary": "Recommendation follows how similar past cases turned out.",
        "claims": [
            {"text": f"{band['fraud']} of {band['held']} past cases in this score band were fraud.",
             "cites": [{"call_id": sim_id, "path": "same_score_band.fraud"},
                       {"call_id": sim_id, "path": "same_score_band.held"}]},
            {"text": "The cashout was held by the policy.",
             "cites": [{"call_id": d.group(1), "path": "decision"}]},
        ],
    }))


class RateLimitError(Exception):
    pass


class NotFoundError(Exception):
    pass


def _raise(exc):
    def completion(**kw):
        raise exc("provider said no")
    return completion


CFG = dict(llm=True, model="fake/model", blocked_share=0.2)


def test_llm_eval_runs_and_compares_on_the_same_cases(dataset, boot, tmp_path):
    data = run_eval(dataset, boot, EvalConfig(**CFG), tmp_path, completion=_faithful, log=lambda s: None)
    rows = data["rows"]
    assert rows and len(rows) == data["selected"] and not data["stopped"]
    assert all(r["recommendation"] == r["evidence_rule"] or not r["releasable"] for r in rows)
    assert all(r["verified"] for r in rows)
    assert all(r["template"] in ("release", "hold", "escalate") for r in rows)
    assert not any(r["raw_recommendation"] == "release" and not r["releasable"] for r in rows)
    md = render(data, "fake/model")
    assert "| LLM | template | evidence rule |" in md
    assert (tmp_path / "copilot_eval_llm.json").exists()


def test_blocked_share_keeps_every_case_without_a_blocker(dataset, boot, tmp_path):
    data = run_eval(dataset, boot, EvalConfig(**CFG), tmp_path, completion=_faithful, log=lambda s: None)
    full = run_eval(dataset, boot, EvalConfig(llm=False), tmp_path, log=lambda s: None)
    assert sum(r["releasable"] for r in data["rows"]) == sum(r["releasable"] for r in full["rows"])
    assert data["skipped_blocked"] > 0


def test_quota_exhaustion_stops_the_run_and_resume_finishes_it(dataset, boot, tmp_path):
    cfg = EvalConfig(**CFG)
    stopped = run_eval(dataset, boot, cfg, tmp_path, completion=_raise(RateLimitError), log=lambda s: None)
    assert stopped["rows"] == [] and stopped["errors"] == 3 and "RateLimitError" in stopped["stopped"]
    assert "Stopped early" in render(stopped, "fake/model")

    cfg.resume = True
    done = run_eval(dataset, boot, cfg, tmp_path, completion=_faithful, log=lambda s: None)
    assert len(done["rows"]) == done["selected"] and not done["stopped"]


def test_resume_keeps_finished_cases(dataset, boot, tmp_path):
    calls = {"n": 0}

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RateLimitError("quota")
        return _faithful(**kw)

    first = run_eval(dataset, boot, EvalConfig(**CFG), tmp_path, completion=flaky, log=lambda s: None)
    assert len(first["rows"]) == 5 and first["stopped"]
    again = run_eval(dataset, boot, EvalConfig(**CFG, resume=True), tmp_path, completion=_faithful,
                     log=lambda s: None)
    ids = [r["cashout_id"] for r in again["rows"]]
    assert ids[:5] == [r["cashout_id"] for r in first["rows"]] and len(set(ids)) == len(ids)
    assert len(ids) == again["selected"]


def test_a_wrong_model_stops_at_once(dataset, boot, tmp_path):
    data = run_eval(dataset, boot, EvalConfig(**CFG), tmp_path, completion=_raise(NotFoundError),
                    log=lambda s: None)
    assert data["errors"] == 1 and "NotFoundError" in data["stopped"]


def test_resume_refuses_a_different_model(dataset, boot, tmp_path):
    run_eval(dataset, boot, EvalConfig(**CFG, limit=20), tmp_path, completion=_faithful, log=lambda s: None)
    other = EvalConfig(**{**CFG, "model": "other/model"}, limit=20, resume=True)
    with pytest.raises(SystemExit, match="different model"):
        run_eval(dataset, boot, other, tmp_path, completion=_faithful, log=lambda s: None)


def test_a_model_that_ignores_evidence_shows_up(dataset, boot, tmp_path):
    def always_hold(**kw):
        return _reply(json.dumps({"recommendation": "hold", "summary": "Held.", "claims": []}))

    data = run_eval(dataset, boot, EvalConfig(**CFG), tmp_path, completion=always_hold, log=lambda s: None)
    rows = data["rows"]
    assert any(r["evidence_rule"] == "release" for r in rows)
    assert sum(r["recommendation"] == r["evidence_rule"] for r in rows) < len(rows)
    assert not any(r["verified"] for r in rows)  # a note with no claims is not verified
