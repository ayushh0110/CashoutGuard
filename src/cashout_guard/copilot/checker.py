"""Checks a case note before a reviewer sees it.

- each claim cites a tool output by call id and path (t2.features.wallet_shared_count)
- each number in a claim matches the cited value at the precision written
  ("0.97" ~ 0.9712, "97%" ~ 0.97); digits inside ids and timestamps don't count
- numbers in the summary must appear somewhere in the tool outputs
- RELEASE becomes ESCALATE if the cashout was blocked, a rule fired or a linked
  account was blocked
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

Recommendation = Literal["release", "hold", "escalate"]

_NUM = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(%?)")
_ID_OR_TIME = re.compile(r"^(?:[a-z]+_[\w]+|\d{4}-\d\d-\d\dT.*)$")
_MAX_CITED_LEAVES = 12
_PATH_PART = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


class Citation(BaseModel):
    call_id: str
    path: str = Field(..., description="Dotted path into that tool output, e.g. features.bonus_share")


class Claim(BaseModel):
    text: str
    cites: list[Citation] = Field(default_factory=list)


class CaseNote(BaseModel):
    cashout_id: str
    recommendation: Recommendation
    summary: str
    claims: list[Claim]
    verified: bool = False
    issues: list[str] = Field(default_factory=list)
    dropped_claims: list[str] = Field(default_factory=list)
    generated_by: str = "template"
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    raw_recommendation: Recommendation | None = Field(
        default=None, description="What the drafter recommended before the release guardrail.")
    repaired: bool = False


def resolve(obj: Any, path: str) -> Any:
    """Follow a.b[0].c into nested dicts / lists. Raises KeyError if missing."""
    cur = obj
    for key, idx in _PATH_PART.findall(path):
        if idx:
            if not isinstance(cur, list) or int(idx) >= len(cur):
                raise KeyError(path)
            cur = cur[int(idx)]
        else:
            if not isinstance(cur, dict) or key not in cur:
                raise KeyError(path)
            cur = cur[key]
    return cur


def _leaves(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _leaves(v)]
    if isinstance(value, list):
        return [x for v in value for x in _leaves(v)]
    return [value]


def _number_supported(token: str, is_pct: bool, leaves: list[Any]) -> bool:
    clean = token.replace(",", "")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    target = float(clean)
    for leaf in leaves:
        if isinstance(leaf, bool):
            continue
        if isinstance(leaf, (int, float)):
            value = float(leaf) * 100.0 if is_pct else float(leaf)
            if decimals == 0 and not is_pct and not value.is_integer():
                continue  # "1" must not match 0.62 by rounding
            if round(value, decimals) == target:
                return True
        elif isinstance(leaf, str) and not _ID_OR_TIME.match(leaf):
            if any(m.group(1) == token and (m.group(2) == "%") == is_pct
                   for m in _NUM.finditer(leaf)):
                return True
    return False


def _numbers_supported(text: str, leaves: list[Any]) -> str | None:
    for m in _NUM.finditer(text):
        if not _number_supported(m.group(1), m.group(2) == "%", leaves):
            return f"number {m.group(0)} not found in cited evidence"
    return None


def check_claim(claim: Claim, outputs: dict[str, Any]) -> str | None:
    """Return a problem description, or None if the claim is supported."""
    if not claim.cites:
        return "no citation"
    cited: list[Any] = []
    for c in claim.cites:
        if c.call_id not in outputs:
            return f"cites unknown call {c.call_id}"
        if not c.path.strip():
            return f"cites all of {c.call_id}; cite a field"
        try:
            value = resolve(outputs[c.call_id], c.path)
        except KeyError:
            return f"path {c.call_id}.{c.path} does not exist"
        if len(_leaves(value)) > _MAX_CITED_LEAVES:
            return f"{c.call_id}.{c.path} is too broad; cite a field"
        cited.append(value)
    return _numbers_supported(claim.text, _leaves(cited))


def release_blockers(decision: dict[str, Any], linked: dict[str, Any] | None) -> list[str]:
    reasons = []
    if decision.get("decision") == "block":
        reasons.append("the cashout was blocked")
    if decision.get("fired_rules"):
        reasons.append(f"rules fired: {', '.join(decision['fired_rules'])}")
    if linked and linked.get("blocked_members", 0) > 0:
        reasons.append(f"{linked['blocked_members']} linked account(s) were blocked")
    return reasons


def verify(
    note: CaseNote,
    outputs: dict[str, Any],
    decision: dict[str, Any],
    linked: dict[str, Any] | None,
) -> CaseNote:
    """Drop unsupported claims, enforce the release guardrail, set verified."""
    kept: list[Claim] = []
    issues = list(note.issues)
    dropped = list(note.dropped_claims)
    for claim in note.claims:
        problem = check_claim(claim, outputs)
        if problem is None:
            kept.append(claim)
        else:
            dropped.append(claim.text)
            issues.append(f"dropped claim ({problem}): {claim.text}")
    summary = note.summary
    problem = _numbers_supported(summary, _leaves(list(outputs.values())))
    if problem:
        issues.append(f"summary replaced ({problem}): {summary}")
        summary = f"{decision.get('decision', 'held').upper()} cashout {note.cashout_id}."
        dropped.append(note.summary)
    rec = note.recommendation
    raw = note.raw_recommendation or rec
    blockers = release_blockers(decision, linked)
    if rec == "release" and blockers:
        issues.append("recommendation changed release -> escalate: " + "; ".join(blockers))
        rec = "escalate"
    return note.model_copy(update={
        "summary": summary,
        "raw_recommendation": raw,
        "claims": kept,
        "recommendation": rec,
        "issues": issues,
        "dropped_claims": dropped,
        "verified": not dropped and bool(kept),
    })

