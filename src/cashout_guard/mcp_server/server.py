"""MCP server with the copilot's read-only tools (stdio: `cashout-mcp`).

No decide / release / block tool. Bootstraps its own copy of the service, so it
doesn't see decisions made by a separate cashout-api process.
"""

from __future__ import annotations

from datetime import timedelta
from functools import lru_cache
from typing import Any

from mcp.server.fastmcp import FastMCP

from .. import paths
from ..copilot import InvestigationTools, draft_template
from ..copilot.history import CaseHistory, build_case_history
from ..datasets import load_or_generate
from ..policy import load_policy
from ..replay.core import Bootstrapped, bootstrap
from ..service import DecisionService

mcp = FastMCP("cashout-guard")


@lru_cache(maxsize=1)
def _boot() -> Bootstrapped:
    return bootstrap(load_or_generate(), load_policy(paths.LIVE_POLICY))


def _service() -> DecisionService:
    return _boot().service


@lru_cache(maxsize=1)
def _history() -> CaseHistory:
    return build_case_history(_boot(), timedelta(hours=24))


def _tools() -> InvestigationTools:
    return InvestigationTools(_service())


@mcp.tool()
def get_decision(cashout_id: str) -> dict[str, Any]:
    """The logged decision for a cashout: action, model probability, policy version,
    rules fired, reasons and key features."""
    return _tools().get_decision(cashout_id)


@mcp.tool()
def get_account(account_id: str) -> dict[str, Any]:
    """Signup signals, balance breakdown and past cashout decisions for an account."""
    return _tools().get_account(account_id)


@mcp.tool()
def get_linked_accounts(account_id: str) -> dict[str, Any]:
    """The account's linked group: members, the links between them and their decisions."""
    return _tools().get_linked_accounts(account_id)


@mcp.tool()
def get_wallet(wallet: str) -> dict[str, Any]:
    """Every account that has cashed out to a payout destination."""
    return _tools().get_wallet(wallet)


@mcp.tool()
def get_similar_cases(cashout_id: str) -> dict[str, Any]:
    """How past held cashouts like this one turned out (training split, known outcomes):
    fraud counts for the same score band and for each of this case's signals."""
    return InvestigationTools(_service(), _history()).get_similar_cases(cashout_id)


@mcp.tool()
def review_queue(limit: int = 20) -> list[dict[str, Any]]:
    """Held cashouts not yet reviewed, highest risk first."""
    return [
        {"cashout_id": r.cashout_id, "account_id": r.account_id, "decision": r.decision.value,
         "probability": r.probability, "amount": r.amount, "fired_rules": r.fired_rules}
        for r in _service().review_queue(limit)
    ]


@mcp.tool()
def draft_case_note(cashout_id: str) -> dict[str, Any]:
    """A checked case note for a held cashout. Every claim cites tool evidence; the
    recommendation is advice for the reviewer."""
    return draft_template(_service(), cashout_id).model_dump()


TOOL_NAMES = ("get_decision", "get_account", "get_linked_accounts", "get_wallet", "get_similar_cases",
              "review_queue", "draft_case_note")


def main() -> None:
    mcp.run()



if __name__ == "__main__":
    main()
