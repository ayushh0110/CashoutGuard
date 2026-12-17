"""cashout-replay: replay history under base and candidate policies, check guardrails.

    cashout-replay --base policies/v1.yaml --candidate policies/v2_device_sweep.yaml

Exits 1 if a guardrail fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from .. import paths
from ..config import load_yaml
from ..datasets import load_or_generate
from ..eval.metrics import LEGIT_SEGMENTS, DecisionSummary, latency, summarize
from ..models import AccountLabel, Dataset, Decision, DecisionRecord
from ..policy import Policy, load_policy
from .core import bootstrap, collect_snapshots, split_by_group, train_scorer


class Guardrails(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_legit_held_rate: float
    max_legit_block_rate: float
    max_segment_held_rate: float
    max_segment_block_rate: float
    no_fraud_regression: bool = True
    max_legit_cancel_rate: float
    max_reviews_per_1k: float
    max_p95_latency_ms: float


@dataclass
class Check:
    name: str
    status: str  # "pass" | "warn" | "FAIL"
    detail: str

    @property
    def passed(self) -> bool:
        return self.status != "FAIL"


def rings_stopped(
    records: list[DecisionRecord], labels: dict[str, AccountLabel], cancelled: set[str]
) -> set[str]:
    """Rings where at least half of the cashouts were held or cancelled."""
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in records:
        lab = labels[r.account_id]
        if lab.ring_id:
            stopped = r.decision is not Decision.APPROVE or r.cashout_id in cancelled
            per[lab.ring_id][0] += int(stopped)
            per[lab.ring_id][1] += 1
    return {k for k, (h, n) in per.items() if h * 2 >= n}


def _limit(name: str, base: float, cand: float, limit: float, fmt: str = "{:.2%}") -> Check:
    """Over the limit and worse than the live policy -> FAIL (a regression).
    Over the limit but no worse than live -> warn (a known, pre-existing issue)."""
    detail = f"{fmt.format(cand)} (live {fmt.format(base)}, limit {fmt.format(limit)})"
    if cand <= limit:
        return Check(name, "pass", detail)
    if cand <= base + 1e-12:
        return Check(name, "warn", detail + " - already over in live policy")
    return Check(name, "FAIL", detail)


def run_guardrails(
    g: Guardrails,
    base: DecisionSummary,
    cand: DecisionSummary,
    base_latency: dict[str, float],
    cand_latency: dict[str, float],
) -> list[Check]:
    bl, cl = base.legit, cand.legit
    checks = [
        _limit("honest held rate", bl.rate(bl.held), cl.rate(cl.held), g.max_legit_held_rate),
        _limit("honest block rate", bl.rate(bl.block), cl.rate(cl.block), g.max_legit_block_rate),
        _limit("honest payouts cancelled", bl.rate(bl.cancelled), cl.rate(cl.cancelled),
               g.max_legit_cancel_rate),
    ]
    for seg in LEGIT_SEGMENTS:
        b, c = base.by_archetype.get(seg), cand.by_archetype.get(seg)
        if not c or not c.n or not b:
            continue
        checks.append(_limit(f"segment held: {seg}", b.rate(b.held), c.rate(c.held),
                             g.max_segment_held_rate))
        checks.append(_limit(f"segment blocked: {seg}", b.rate(b.block), c.rate(c.block),
                             g.max_segment_block_rate))
    if g.no_fraud_regression:
        bf, cf = base.fraud.rate(base.fraud.stopped), cand.fraud.rate(cand.fraud.stopped)
        checks.append(Check("no fraud regression (stopped)", "pass" if cf >= bf else "FAIL",
                            f"{bf:.2%} -> {cf:.2%}"))
    checks.append(_limit(
        "review load (per 1k)",
        base.per_1k(base.fraud.review + base.legit.review),
        cand.per_1k(cand.fraud.review + cand.legit.review),
        g.max_reviews_per_1k, "{:.1f}"))
    checks.append(_limit("p95 latency (ms)", base_latency["p95_ms"], cand_latency["p95_ms"],
                         g.max_p95_latency_ms, "{:.2f}"))
    return checks


def compare(
    dataset: Dataset,
    base: Policy,
    candidate: Policy,
    guardrails: Guardrails,
    *,
    split: str = "test",
) -> dict[str, Any]:
    labels = dataset.label_map()
    sp = split_by_group(dataset.labels)
    train_ids = {a for a, lab in labels.items() if not sp.is_test(lab)}
    scorer = train_scorer(collect_snapshots(dataset), labels, include=train_ids)

    def in_split(r: DecisionRecord) -> bool:
        t = sp.is_test(labels[r.account_id])
        return split == "all" or (split == "test") == t

    runs, cancels = {}, {}
    for name, pol in (("base", base), ("candidate", candidate)):
        boot = bootstrap(dataset, pol, scorer=scorer)
        runs[name] = [r for r in boot.records if in_split(r)]
        cancels[name] = set(boot.service.cancelled)
    b_recs, c_recs = runs["base"], runs["candidate"]
    b_sum = summarize(b_recs, labels, cancels["base"])
    c_sum = summarize(c_recs, labels, cancels["candidate"])
    b_lat, c_lat = latency(b_recs), latency(c_recs)

    flips: Counter[tuple[str, str, str]] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {"legit_newly_held": [], "fraud_newly_held": [],
                                                    "fraud_newly_released": []}
    c_by_id = {r.cashout_id: r for r in c_recs}
    for rb in b_recs:
        rc = c_by_id[rb.cashout_id]
        if rb.decision is rc.decision:
            continue
        lab = labels[rb.account_id]
        kind = "fraud" if lab.is_fraud else "legit"
        flips[(kind, rb.decision.value, rc.decision.value)] += 1
        newly_held = rb.decision is Decision.APPROVE
        key = f"{kind}_newly_held" if newly_held else (
            "fraud_newly_released" if lab.is_fraud and rc.decision is Decision.APPROVE else "")
        if key and len(examples[key]) < 5:
            examples[key].append({
                "cashout_id": rc.cashout_id, "account_id": rc.account_id,
                "segment": lab.archetype, "from": rb.decision.value, "to": rc.decision.value,
                "fired_rules": rc.fired_rules, "probability": rc.probability,
            })

    b_rings = rings_stopped(b_recs, labels, cancels["base"])
    c_rings = rings_stopped(c_recs, labels, cancels["candidate"])
    checks = run_guardrails(guardrails, b_sum, c_sum, b_lat, c_lat)
    return {
        "split": split,
        "base": base.version,
        "candidate": candidate.version,
        "candidate_description": candidate.description,
        "summary": {"base": b_sum.as_dict(), "candidate": c_sum.as_dict()},
        "latency": {"base": b_lat, "candidate": c_lat},
        "flips": [{"who": k[0], "from": k[1], "to": k[2], "count": v}
                  for k, v in sorted(flips.items())],
        "decisions_changed": sum(flips.values()),
        "rings_stopped": {"base": len(b_rings), "candidate": len(c_rings),
                          "newly_stopped": sorted(c_rings - b_rings),
                          "no_longer_stopped": sorted(b_rings - c_rings)},
        "examples": examples,
        "guardrails": [{"name": c.name, "status": c.status, "detail": c.detail} for c in checks],
        "passed": all(c.passed for c in checks),
    }


def render(rep: dict[str, Any]) -> str:
    sb = rep["summary"]["base"]
    sc = rep["summary"]["candidate"]
    lb, lc = rep["latency"]["base"], rep["latency"]["candidate"]
    rs = rep["rings_stopped"]

    def row(name: str, b: float, c: float, pct: bool = True, money: bool = False) -> str:
        if money:
            rb, rc = round(b), round(c)
            return f"| {name} | ${rb:,} | ${rc:,} | {rc - rb:+,} |"
        if pct:
            return f"| {name} | {b:.2%} | {c:.2%} | {(c - b) * 100:+.2f} pts |"
        return f"| {name} | {b:.2f} | {c:.2f} | {c - b:+.2f} |"

    verdict = "PASS" if rep["passed"] else "FAIL"
    lines = [
        f"# Policy replay: {rep['base']} -> {rep['candidate']}  ({verdict})",
        "",
        f"_{rep['candidate_description']}_",
        "",
        f"Replayed on the **{rep['split']}** split with the same model and history for both "
        f"policies. {rep['decisions_changed']} decisions changed.",
        "",
        "| metric | base | candidate | change |",
        "|---|---:|---:|---:|",
        row("fraud cashouts held at decision", sb["fraud"]["held_rate"], sc["fraud"]["held_rate"]),
        row("fraud cashouts stopped (held or cancelled)", sb["fraud"]["stopped_rate"],
            sc["fraud"]["stopped_rate"]),
        row("fraud paid out", sb["fraud"]["amount_paid_out"], sc["fraud"]["amount_paid_out"],
            money=True),
        row("honest cashouts held", sb["legit"]["held_rate"], sc["legit"]["held_rate"]),
        row("honest cashouts blocked", sb["legit"]["block_rate"], sc["legit"]["block_rate"]),
        row("honest payouts cancelled", sb["legit"]["cancelled_rate"], sc["legit"]["cancelled_rate"]),
        row("honest money delayed or cancelled", sb["legit"]["amount_held"] + sb["legit"]["amount_cancelled"],
            sc["legit"]["amount_held"] + sc["legit"]["amount_cancelled"], money=True),
        row("reviews per 1k cashouts", sb["reviews_per_1k"], sc["reviews_per_1k"], pct=False),
        row("p95 latency (ms)", lb["p95_ms"], lc["p95_ms"], pct=False),
        f"| rings stopped (half or more of their cashouts) | {rs['base']} | {rs['candidate']} | "
        f"{rs['candidate'] - rs['base']:+d} |",
        "",
        "## Guardrails",
        "",
        "FAIL = over the limit and worse than the live policy (blocks the change). "
        "warn = over the limit but no worse than live (a known issue, reported).",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for g in rep["guardrails"]:
        status = {"FAIL": "**FAIL**", "warn": "warn"}.get(g["status"], "pass")
        lines.append(f"| {g['name']} | {status} | {g['detail']} |")
    lines += ["", "## Held rate by segment", "", "| segment | base | candidate |", "|---|---:|---:|"]
    for seg, b in sb["by_archetype"].items():
        c = sc["by_archetype"][seg]
        lines.append(f"| {seg} | {b['held_rate']:.2%} | {c['held_rate']:.2%} |")
    lines += ["", "## Decision flips", "", "| who | from | to | count |", "|---|---|---|---:|"]
    for f in rep["flips"]:
        lines.append(f"| {f['who']} | {f['from']} | {f['to']} | {f['count']} |")
    for key, title in (("legit_newly_held", "Honest cashouts the candidate would now hold"),
                       ("fraud_newly_held", "Fraud cashouts the candidate would now catch"),
                       ("fraud_newly_released", "Fraud cashouts the candidate would let through")):
        ex = rep["examples"][key]
        if not ex:
            continue
        lines += ["", f"## {title} (first {len(ex)})", "",
                  "| cashout | segment | change | rules fired | P(fraud) |", "|---|---|---|---|---:|"]
        for e in ex:
            lines.append(f"| {e['cashout_id']} | {e['segment']} | {e['from']} -> {e['to']} | "
                         f"{', '.join(e['fired_rules']) or '-'} | {e['probability']:.3f} |")
    if rs["newly_stopped"]:
        lines += ["", f"Rings newly stopped: {', '.join(rs['newly_stopped'])}"]
    if rs["no_longer_stopped"]:
        lines += ["", f"Rings no longer stopped: {', '.join(rs['no_longer_stopped'])}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Replay history under two policies and gate the candidate.")
    ap.add_argument("--base", default=str(paths.LIVE_POLICY))
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--guardrails", default=str(paths.POLICIES_DIR / "guardrails.yaml"))
    ap.add_argument("--split", choices=["test", "train", "all"], default="test")
    ap.add_argument("--out", default=str(paths.REPORTS_DIR))
    args = ap.parse_args(argv)

    base, cand = load_policy(Path(args.base)), load_policy(Path(args.candidate))
    g = Guardrails.model_validate(load_yaml(Path(args.guardrails)))
    rep = compare(load_or_generate(), base, cand, g, split=args.split)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"replay_{base.version}_vs_{cand.version}"
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = render(rep)
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    sys.exit(0 if rep["passed"] else 1)



if __name__ == "__main__":
    main()
