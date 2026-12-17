"""FastAPI service. The cashout backend only calls POST /v1/cashouts/decide; the rest
is for reviewers and the console.

Trains and replays history on startup (15-20 s). CG_SHADOW_POLICY runs a candidate
policy in shadow, CG_LLM_MODEL switches the copilot to the LLM drafter.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import paths
from ..copilot import CaseNote, InvestigationTools, draft
from ..copilot.history import build_case_history
from ..datasets import load_or_generate
from ..models import Account, CashoutRequest, DecisionRecord, Event, EventType, FreezeAlert, ReviewOutcome
from ..policy import load_policy
from ..replay.core import Bootstrapped, bootstrap
from ..service import DecisionService, IdempotencyConflict

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("cashout_guard")


class ReviewRequest(BaseModel):
    outcome: Literal["release", "reject"]
    reviewer: str = "unknown"
    note: str = ""


def create_app(boot: Bootstrapped | None = None, *, budget_ms: float = 50.0,
               log_path: Path | None = None) -> FastAPI:
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        b = boot
        if b is None:
            log.warning("training on synthetic data and replaying history (15-20 s)...")
            shadow = os.environ.get("CG_SHADOW_POLICY")
            b = bootstrap(
                load_or_generate(),
                load_policy(paths.LIVE_POLICY),
                shadow_policy=load_policy(Path(shadow)) if shadow else None,
            )
            log.warning("ready: %d decisions replayed", len(b.records))
        b.service.budget_ms = budget_ms
        b.service.log_path = log_path if boot is not None else paths.DECISION_LOG
        state["boot"] = b
        if os.environ.get("CG_LLM_MODEL"):
            # The LLM drafter weighs how similar past cases turned out (training split).
            state["history"] = build_case_history(b, timedelta(hours=24))
        yield

    app = FastAPI(title="Cashout Guard", version="0.2.0", lifespan=lifespan)

    def svc() -> DecisionService:
        return state["boot"].service  # type: ignore[no-any-return]

    @app.get("/health")
    def health() -> dict[str, Any]:
        s = svc()
        return {"ok": True, "policy": s.policy.version,
                "shadow": s.shadow_policy.version if s.shadow_policy else None,
                "decisions_logged": len(s.log), "store_clock": s.store.clock}

    # Payout path

    @app.post("/v1/cashouts/decide", response_model=DecisionRecord)
    def decide(req: CashoutRequest) -> DecisionRecord:
        try:
            return svc().decide(req)
        except IdempotencyConflict:
            raise HTTPException(409, "cashout_id already used with a different payload") from None
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post("/v1/accounts", status_code=201)
    def signup(account: Account) -> dict[str, str]:
        svc().ingest_account(account)
        return {"account_id": account.account_id}

    @app.post("/v1/events", status_code=201)
    def event(ev: Event) -> dict[str, str]:
        if ev.event_type is EventType.CASHOUT:
            raise HTTPException(422, "cashouts go through /v1/cashouts/decide")
        try:
            svc().ingest_event(ev)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        return {"event_id": ev.event_id}

    # Review

    @app.get("/v1/review-queue", response_model=list[DecisionRecord])
    def review_queue(limit: int = 50) -> list[DecisionRecord]:
        return svc().review_queue(limit)

    @app.post("/v1/cashouts/{cashout_id}/review", response_model=ReviewOutcome)
    def review(cashout_id: str, body: ReviewRequest) -> ReviewOutcome:
        try:
            return svc().resolve(cashout_id, body.outcome, reviewer=body.reviewer, note=body.note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/v1/copilot/{cashout_id}", response_model=CaseNote)
    def copilot(cashout_id: str) -> CaseNote:
        try:
            return draft(svc(), cashout_id, history=state.get("history"))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None

    # Reads

    @app.get("/v1/cashouts/{cashout_id}", response_model=DecisionRecord)
    def get_cashout(cashout_id: str) -> DecisionRecord:
        r = svc().get_record(cashout_id)
        if r is None:
            raise HTTPException(404, "unknown cashout_id")
        return r

    @app.get("/v1/accounts/{account_id}")
    def account(account_id: str) -> dict[str, Any]:
        return _or_404(InvestigationTools(svc()).get_account(account_id))

    @app.get("/v1/accounts/{account_id}/links")
    def links(account_id: str) -> dict[str, Any]:
        return _or_404(InvestigationTools(svc()).get_linked_accounts(account_id))

    @app.get("/v1/alerts", response_model=list[FreezeAlert])
    def alerts(limit: int = 50) -> list[FreezeAlert]:
        return svc().alerts[-limit:]

    @app.get("/v1/shadow/disagreements", response_model=list[DecisionRecord])
    def shadow(limit: int = 100) -> list[DecisionRecord]:
        return svc().shadow_disagreements(limit)

    def _report_names() -> list[str]:
        return sorted(p.stem for p in paths.REPORTS_DIR.glob("*.json")) if paths.REPORTS_DIR.exists() else []

    @app.get("/v1/reports")
    def reports() -> list[str]:
        return _report_names()

    @app.get("/v1/reports/{name}")
    def report(name: str) -> Any:
        if name not in _report_names():
            raise HTTPException(404, "no such report; run cashout-eval / cashout-replay")
        return json.loads((paths.REPORTS_DIR / f"{name}.json").read_text(encoding="utf-8"))

    @app.get("/", include_in_schema=False)
    def console() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


def _or_404(out: dict[str, Any]) -> dict[str, Any]:
    if "error" in out:
        raise HTTPException(404, out["error"])
    return out


def main() -> None:
    try:
        import uvicorn
    except ImportError:
        raise SystemExit('cashout-api needs the serve extra: pip install -e ".[serve]"') from None
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uvicorn.run(create_app(), host=os.environ.get("CG_HOST", "127.0.0.1"),
                port=int(os.environ.get("CG_PORT", "8000")))


if __name__ == "__main__":
    main()
