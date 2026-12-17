"""cashout-copilot-eval: score copilot notes on held test cashouts.

    cashout-copilot-eval                                  # template, offline
    CG_LLM_MODEL=gemini/gemini-2.5-flash cashout-copilot-eval --llm --rpm 8

Notes are drafted with replay paused 24h after the hold, so drafters only see the
past. LLM runs also record template and evidence-rule answers on the same cases.
Report is saved after each case; --resume continues a run with the same settings.
--blocked-share sends only a sample of hard-blocked cases to the LLM (quota).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from .. import paths
from ..datasets import load_or_generate
from ..engine import EntityStore
from ..models import Dataset, Decision
from ..policy import load_policy
from ..replay.core import Bootstrapped, bootstrap, replay_paused
from ..service import DecisionService
from .agent import SYSTEM_PROMPT, Completion, draft_llm, draft_template
from .checker import release_blockers
from .history import CaseHistory, build_case_history, evidence_recommendation
from .tools import TOOL_SPECS, InvestigationTools

EVAL_VERSION = 4
# Errors that retrying the next case won't fix.
_FATAL = {"AuthenticationError", "NotFoundError", "BadRequestError", "PermissionDeniedError",
          "UnsupportedParamsError"}


@dataclass
class EvalConfig:
    llm: bool = False
    model: str = ""
    limit: int | None = None
    review_after_hours: float = 24.0
    blocked_share: float = 1.0
    resume: bool = False
    rpm: float = 0.0
    max_consecutive_errors: int = 3


def _in_share(cashout_id: str, share: float) -> bool:
    if share >= 1.0:
        return True
    h = int(hashlib.sha256(cashout_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < share


def _paced(completion: Completion, rpm: float) -> Completion:
    """Space calls so a free tier's requests-per-minute limit is never hit."""
    if rpm <= 0:
        return completion
    gap = 60.0 / rpm
    last = [0.0]

    def call(**kw: Any) -> Any:
        wait = last[0] + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        last[0] = time.monotonic()
        return completion(**kw)

    return call


def _fingerprint(cfg: EvalConfig, history: CaseHistory | None) -> str:
    parts = {
        "version": EVAL_VERSION, "llm": cfg.llm, "model": cfg.model,
        "prompt": SYSTEM_PROMPT if cfg.llm else "",
        "tools": [t["name"] for t in TOOL_SPECS],
        "review_after_hours": cfg.review_after_hours, "blocked_share": cfg.blocked_share,
        "limit": cfg.limit, "history": history.summary() if history else None,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def _save(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_eval(
    dataset: Dataset,
    boot: Bootstrapped,
    cfg: EvalConfig,
    out: Path,
    *,
    completion: Completion | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    labels = dataset.label_map()
    held = [
        r for r in boot.records
        if r.decision is not Decision.APPROVE and boot.split.is_test(labels[r.account_id])
    ][: cfg.limit]
    delay = timedelta(hours=cfg.review_after_hours)
    history = build_case_history(boot, delay) if cfg.llm else None
    fp = _fingerprint(cfg, history)
    drafter = "llm" if cfg.llm else "template"
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"copilot_eval_{drafter}.json"

    rows: list[dict[str, Any]] = []
    if cfg.resume and json_path.exists():
        old = json.loads(json_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != fp:
            raise SystemExit(
                f"{json_path} was made with a different model, prompt or settings "
                f"({old.get('config')}); run without --resume to start over.")
        rows = old["rows"]
        log(f"resuming: {len(rows)} cases kept")
    done = {r["cashout_id"] for r in rows}

    if cfg.llm and completion is None:
        import functools

        import litellm

        # litellm backs off and retries 429s; a quota that is gone still fails, and
        # the consecutive-error stop below ends the run instead of burning hours.
        completion = functools.partial(litellm.completion, num_retries=4)
    if completion is not None:
        completion = _paced(completion, cfg.rpm)

    service = DecisionService(EntityStore(), boot.service.scorer, boot.service.policy,
                              budget_ms=None)
    state: dict[str, Any] = {"selected": 0, "skipped_blocked": 0, "errors": 0, "stopped": None}

    def report() -> dict[str, Any]:
        data = {"fingerprint": fp, "config": vars(cfg), "held_test_cases": len(held),
                "history": history.summary() if history else None, **state, "rows": rows}
        _save(json_path, data)
        return data

    consecutive = 0
    for r in replay_paused(dataset, service, [(r.requested_at + delay, r) for r in held]):
        tools = InvestigationTools(service, history)
        dec = tools.get_decision(r.cashout_id)
        linked = tools.get_linked_accounts(r.account_id)
        releasable = not release_blockers(dec, linked)
        if not releasable and not _in_share(r.cashout_id, cfg.blocked_share):
            state["skipped_blocked"] += 1
            continue
        state["selected"] += 1
        if r.cashout_id in done or state["stopped"]:
            continue
        template = draft_template(service, r.cashout_id)
        if cfg.llm:
            try:
                note = draft_llm(service, r.cashout_id, model=cfg.model, completion=completion,
                                 history=history)
            except Exception as exc:  # provider trouble: count it, maybe stop
                name = type(exc).__name__
                state["errors"] += 1
                consecutive += 1
                log(f"{r.cashout_id}: {name}: {str(exc)[:160]}")
                if name in _FATAL or consecutive >= cfg.max_consecutive_errors:
                    state["stopped"] = (
                        f"{name} after {consecutive} failed case(s) in a row; fix the key or model, "
                        "or wait for the quota to reset, then rerun with --resume")
                    log("stopping: " + state["stopped"])
                continue
            consecutive = 0
        else:
            note = template
        similar = tools.get_similar_cases(r.cashout_id) if history else None
        rows.append({
            "cashout_id": r.cashout_id,
            "fraud": labels[r.account_id].is_fraud,
            "releasable": releasable,
            "recommendation": note.recommendation,
            "raw_recommendation": note.raw_recommendation or note.recommendation,
            "template": template.recommendation,
            "evidence_rule": evidence_recommendation(similar) if similar else None,
            "verified": note.verified,
            "repaired": note.repaired,
            "unusable_reply": any(i.startswith("unparseable") for i in note.issues),
            "claims_kept": len(note.claims),
            "claims_dropped": len(note.dropped_claims),
            "summary": note.summary,
            "claims": [c.text for c in note.claims],
            "issues": note.issues,
        })
        log(f"{len(rows)} {r.cashout_id} -> {note.recommendation} (template: {template.recommendation})")
        report()
    return report()


def render(data: dict[str, Any], model: str) -> str:
    rows = data["rows"]
    n = len(rows)
    drafter = "LLM" if data["config"]["llm"] else "template"
    legit_rel = [r for r in rows if not r["fraud"] and r["releasable"]]
    fraud = [r for r in rows if r["fraud"]]

    def released(col: str) -> int:
        return sum(r[col] == "release" for r in legit_rel)

    def tried_fraud(col: str) -> int:
        return sum(r[col] == "release" for r in fraud)

    agree = sum(r["recommendation"] == r["evidence_rule"] for r in rows)
    title = f"# Copilot eval: {drafter}{' (' + model + ')' if model else ''}"
    lines = [
        title, "",
        f"Ran {n} of {data['selected']} selected held test cashouts"
        + (f" ({data['skipped_blocked']} with a hard blocker left out by --blocked-share)"
           if data["skipped_blocked"] else "")
        + f"; {data['held_test_cases']} held test cashouts in all.",
    ]
    if data["stopped"]:
        lines += ["", f"**Stopped early:** {data['stopped']}"]
    lines += [""]
    if data["config"]["llm"]:
        lines += [
            "| on the same cases | LLM | template | evidence rule |",
            "|---|---:|---:|---:|",
            f"| honest users released, of {len(legit_rel)} the guardrail allows | "
            f"{released('recommendation')} | {released('template')} | {released('evidence_rule')} |",
            f"| fraud cases it tried to release, of {len(fraud)} | {tried_fraud('raw_recommendation')} "
            f"| {tried_fraud('template')} | {tried_fraud('evidence_rule')} |",
            "",
            "| LLM notes | |",
            "|---|---:|",
            f"| passing the checker (after one repair round) | {sum(r['verified'] for r in rows)} of {n} |",
            f"| repaired | {sum(r['repaired'] for r in rows)} |",
            f"| unusable replies (became escalate) | {sum(r['unusable_reply'] for r in rows)} |",
            f"| claims kept / dropped | {sum(r['claims_kept'] for r in rows)} / "
            f"{sum(r['claims_dropped'] for r in rows)} |",
            f"| agrees with the evidence rule | {agree} of {n} |",
            f"| provider errors | {data['errors']} |",
        ]
    else:
        lines += [
            "| metric | value |",
            "|---|---:|",
            f"| honest users released, of {len(legit_rel)} the guardrail allows | "
            f"{released('recommendation')} |",
            f"| fraud cases it tried to release, of {len(fraud)} | {tried_fraud('raw_recommendation')} |",
            f"| notes passing the checker | {sum(r['verified'] for r in rows)} of {n} |",
        ]
    lines += [
        "",
        "Every held fraud case in the test split has a hard blocker (a block, a fired rule or",
        "a blocked linked account), so the guardrail alone keeps fraud from being released.",
        "The judgment shows in how many releasable honest users a drafter clears, and whether",
        "it tries to release fraud before the guardrail steps in.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate the admin copilot on held cashouts.")
    ap.add_argument("--llm", action="store_true", help="use the LLM drafter (needs CG_LLM_MODEL + key)")
    ap.add_argument("--limit", type=int, default=None, help="max cases (default: all)")
    ap.add_argument("--out", default=str(paths.REPORTS_DIR), help="folder for the report")
    ap.add_argument("--review-after-hours", type=float, default=24.0)
    ap.add_argument("--blocked-share", type=float, default=1.0,
                    help="share of cases with a hard blocker to send to the LLM (default all)")
    ap.add_argument("--rpm", type=float, default=0.0, help="max LLM calls per minute (0: no pacing)")
    ap.add_argument("--resume", action="store_true", help="continue the last run with the same settings")
    args = ap.parse_args(argv)

    model = os.environ.get("CG_LLM_MODEL", "") if args.llm else ""
    if args.llm and not model:
        raise SystemExit("set CG_LLM_MODEL (for example gemini/gemini-2.5-flash) and the provider's key")
    cfg = EvalConfig(llm=args.llm, model=model, limit=args.limit,
                     review_after_hours=args.review_after_hours, blocked_share=args.blocked_share,
                     resume=args.resume, rpm=args.rpm)
    dataset = load_or_generate()
    boot = bootstrap(dataset, load_policy(paths.LIVE_POLICY))
    out = Path(args.out)
    data = run_eval(dataset, boot, cfg, out)
    md = render(data, model)
    (out / f"copilot_eval_{'llm' if args.llm else 'template'}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
