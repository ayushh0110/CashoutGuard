"""Case-note drafters for held cashouts: a deterministic template and an LLM
tool-calling loop (litellm). Both go through checker.verify.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..service import DecisionService
from .checker import CaseNote, Citation, Claim, verify
from .tools import TOOL_SPECS, InvestigationTools

if TYPE_CHECKING:
    from .history import CaseHistory

Completion = Callable[..., Any]


class _Recorder:
    """Runs tools and keeps every output under a call id (t1, t2, ...)."""

    def __init__(self, tools: InvestigationTools) -> None:
        self.tools = tools
        self.outputs: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []

    def run(self, name: str, args: dict[str, Any]) -> tuple[str, Any]:
        call_id = f"t{len(self.calls) + 1}"
        out = self.tools.call(name, args)
        self.outputs[call_id] = out
        self.calls.append({"id": call_id, "tool": name, "args": args})
        return call_id, out


def _finish(note: CaseNote, rec: _Recorder, decision: dict[str, Any],
            linked: dict[str, Any] | None) -> CaseNote:
    note = note.model_copy(update={"tool_calls": rec.calls})
    return verify(note, rec.outputs, decision, linked)


# Template drafter


def draft_template(service: DecisionService, cashout_id: str) -> CaseNote:
    rec = _Recorder(InvestigationTools(service))
    d_id, dec = rec.run("get_decision", {"cashout_id": cashout_id})
    if "error" in dec:
        raise KeyError(dec["error"])
    a_id, acc = rec.run("get_account", {"account_id": dec["account_id"]})
    l_id, linked = rec.run("get_linked_accounts", {"account_id": dec["account_id"]})

    p = dec["probability"]
    claims = [
        Claim(
            text=f"Policy {dec['policy_version']} decided {dec['decision'].upper()}"
            + (f" with model P(fraud) {p:.2f}." if p is not None else " as a fail-safe."),
            cites=[Citation(call_id=d_id, path="decision"),
                   Citation(call_id=d_id, path="probability"),
                   Citation(call_id=d_id, path="policy_version")],
        )
    ]
    for i, msg in enumerate(dec["reasons"][:3]):
        claims.append(Claim(text=msg[0].upper() + msg[1:] + ".",
                            cites=[Citation(call_id=d_id, path=f"reasons[{i}]")]))
    if dec["fired_rules"]:
        claims.append(Claim(text="Rules fired: " + ", ".join(dec["fired_rules"]) + ".",
                            cites=[Citation(call_id=d_id, path="fired_rules")]))
    claims.append(Claim(
        text=f"{acc['bonus_share']:.0%} of the balance credited so far came from bonuses; "
        f"{acc['earn_events']} earn {'event' if acc['earn_events'] == 1 else 'events'} in total.",
        cites=[Citation(call_id=a_id, path="bonus_share"),
               Citation(call_id=a_id, path="earn_events")],
    ))
    if linked["other_members"]:
        names = {"device": "shared device", "wallet": "shared payout destination", "referral": "referral"}
        signals = ", ".join(names.get(k, k) for k in sorted(linked["link_signals"])) or "shared signals"
        claims.append(Claim(
            text=f"Linked to {linked['other_members']} other "
            f"{'account' if linked['other_members'] == 1 else 'accounts'} by {signals}; "
            f"{linked['blocked_members']} of them have a blocked cashout.",
            cites=[Citation(call_id=l_id, path="other_members"),
                   Citation(call_id=l_id, path="link_signals"),
                   Citation(call_id=l_id, path="blocked_members")],
        ))
    else:
        claims.append(Claim(text="No linked accounts.",
                            cites=[Citation(call_id=l_id, path="other_members")]))

    if dec["decision"] == "block" or linked["blocked_members"]:
        recommendation = "escalate"
    elif dec["fired_rules"] or (p is not None and p >= 0.85):
        recommendation = "hold"
    else:
        recommendation = "release"
    summary = (
        f"{dec['decision'].upper()} on a ${dec['amount']:.2f} cashout from {dec['account_id']}. "
        f"Recommend {recommendation}."
    )
    note = CaseNote(cashout_id=cashout_id, recommendation=recommendation,  # type: ignore[arg-type]
                    summary=summary, claims=claims, generated_by="template")
    return _finish(note, rec, dec, linked)


# LLM drafter

SYSTEM_PROMPT = """You help a payout-risk reviewer at a rewards app decide on a held cashout.
You get the decision, the account, its linked group and, when available, how
similar past cases turned out. Call tools only if you need more. Answer with ONLY a
JSON object:
{"recommendation": "release" | "hold" | "escalate",
 "summary": "<one or two sentences, no numbers>",
 "claims": [{"text": "<one fact>", "cites": [{"call_id": "t1", "path": "probability"}]}]}

How to decide:
1. escalate when get_similar_cases.hard_blockers is not empty (the cashout was
   blocked, a policy rule fired, or a linked account was blocked). Without
   get_similar_cases, escalate on those same three. Nothing else matters then.
2. Otherwise read get_similar_cases.closest_comparison. It is the most specific
   group of past held cases with enough cases to trust, already picked for you
   (the other counts are context; do not re-pick from them).
   - within_tolerance true: past cases like this one were rarely fraud. release,
     unless this case's own evidence shows something the counts can't (for example
     a linked account that cashed out minutes after signing up).
   - within_tolerance false: hold.
   - closest_comparison null (no group is big enough): release only when the
     evidence plainly shows a real user; otherwise hold.
3. Judge signals by those counts, not by how they sound: a disposable email or a
   young account is not a reason to hold when past cases like it were rarely fraud.
4. Without get_similar_cases, release only when the evidence plainly shows a real
   user; otherwise hold.
Put the counts you relied on in your claims.

How to cite (a checker drops any claim that breaks these):
- one fact per claim; every number you write must appear in a field you cite.
  "0 of 17 similar cases" needs closest_comparison.fraud and closest_comparison.held.
- cite a single field (closest_comparison.held, by_signal[0].fraud), never a whole
  list or object.
- copy numbers exactly as they appear; no rounding, no arithmetic, no percentages
  you computed yourself."""


def _tool_schema(with_history: bool) -> list[dict[str, Any]]:
    return [{"type": "function", "function": spec} for spec in TOOL_SPECS
            if with_history or spec["name"] != "get_similar_cases"]


def _parse_json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])


def draft_llm(
    service: DecisionService,
    cashout_id: str,
    *,
    model: str | None = None,
    completion: Completion | None = None,
    max_steps: int = 6,
    history: CaseHistory | None = None,
) -> CaseNote:
    if completion is None:
        import litellm

        # Free tiers rate-limit hard; let litellm back off and retry on 429s.
        completion = functools.partial(litellm.completion, num_retries=6)
    model = model or os.environ.get("CG_LLM_MODEL", "anthropic/claude-sonnet-4-5")
    rec = _Recorder(InvestigationTools(service, history))
    d_id, dec = rec.run("get_decision", {"cashout_id": cashout_id})
    if "error" in dec:
        raise KeyError(dec["error"])
    l_id, linked = rec.run("get_linked_accounts", {"account_id": dec["account_id"]})
    a_id, acc = rec.run("get_account", {"account_id": dec["account_id"]})
    prefetched = [(d_id, "get_decision", dec), (l_id, "get_linked_accounts", linked),
                  (a_id, "get_account", acc)]
    if history is not None:
        s_id, similar = rec.run("get_similar_cases", {"cashout_id": cashout_id})
        prefetched.append((s_id, "get_similar_cases", similar))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Held cashout {cashout_id}.\n" + "\n".join(
            f"{cid} {name} -> {json.dumps(out)}" for cid, name, out in prefetched)},
    ]
    label = f"llm:{model}"
    tools = _tool_schema(history is not None)
    text = _run_tools(completion, model, messages, rec, max_steps, tools)
    note = _finish(_parse_note(cashout_id, text, label), rec, dec, linked)
    if note.dropped_claims or not note.claims:
        # One repair round: show the model what the checker rejected.
        messages += [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "The checker rejected parts of that note:\n- "
             + "\n- ".join(note.issues) + "\nReturn the corrected JSON only."},
        ]
        retry = _run_tools(completion, model, messages, rec, 1, tools)
        fixed = _finish(_parse_note(cashout_id, retry, label), rec, dec, linked)
        better = len(fixed.dropped_claims) < len(note.dropped_claims) or not note.claims
        if better and fixed.claims:
            note = fixed.model_copy(update={"repaired": True})
    return note


def _run_tools(completion: Completion, model: str, messages: list[dict[str, Any]],
               rec: _Recorder, max_steps: int, tools: list[dict[str, Any]]) -> str:
    """Let the model call tools until it answers; return its final text."""
    for _ in range(max_steps):
        resp = completion(model=model, messages=messages, tools=tools, temperature=0)
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            return str(msg.content or "")
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() if hasattr(tc, "model_dump") else tc
                                        for tc in tool_calls]})
        for tc in tool_calls:
            fn = tc.function
            try:
                args = json.loads(fn.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            call_id, out = rec.run(fn.name, args)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": f"{call_id} -> {json.dumps(out)}"})
    return ""


def _parse_note(cashout_id: str, text: str, label: str) -> CaseNote:
    try:
        data = _parse_json(text)
        return CaseNote(
            cashout_id=cashout_id,
            recommendation=str(data.get("recommendation", "escalate")).strip().lower(),  # type: ignore[arg-type]
            summary=str(data.get("summary", "")),
            claims=[Claim.model_validate(c) for c in data.get("claims", [])],
            generated_by=label,
        )
    except (ValueError, TypeError) as exc:
        return CaseNote(cashout_id=cashout_id, recommendation="escalate",
                        summary="The model did not return a usable note.", claims=[],
                        issues=[f"unparseable model output: {str(exc)[:200]}"], generated_by=label)


def draft(service: DecisionService, cashout_id: str, *, use_llm: bool | None = None,
          history: CaseHistory | None = None) -> CaseNote:
    """LLM drafter when CG_LLM_MODEL is set (or use_llm), else the template."""
    if use_llm is None:
        use_llm = bool(os.environ.get("CG_LLM_MODEL"))
    if use_llm:
        return draft_llm(service, cashout_id, history=history)
    return draft_template(service, cashout_id)

