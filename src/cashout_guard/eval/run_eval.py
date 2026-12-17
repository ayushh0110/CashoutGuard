"""cashout-eval: held-out eval of the live policy.

Splits by group (rings, households, referral pairs stay on one side), trains on
train, replays all history, reports on test. Writes reports/eval.md and eval.json.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import average_precision_score, roc_auc_score

from .. import paths
from ..datasets import load_or_generate
from ..models import Dataset, Decision, DecisionRecord
from ..policy import Policy, load_policy
from ..replay.core import bootstrap, collect_snapshots, split_by_group, train_scorer
from ..replay.diff import rings_stopped
from .metrics import LEGIT_SEGMENTS, latency, ring_bootstrap_ci, ring_detection, summarize

RING_ARCHETYPES = ("naive_shared", "proxy_rotated", "referral_farm", "fresh_device", "stealth")


def _counts(d: dict[str, int]) -> str:
    return ", ".join(f"{v} {k}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"


def run(dataset: Dataset, policy: Policy) -> dict[str, Any]:
    labels = dataset.label_map()
    split = split_by_group(dataset.labels)
    snaps = collect_snapshots(dataset)
    train_ids = {a for a, lab in labels.items() if not split.is_test(lab)}
    scorer = train_scorer(snaps, labels, include=train_ids)

    boot = bootstrap(dataset, policy, scorer=scorer)
    svc = boot.service
    cancelled = set(svc.cancelled)
    test = [r for r in boot.records if split.is_test(labels[r.account_id])]

    y = [labels[r.account_id].is_fraud for r in test]
    p = [r.probability or 0.0 for r in test]
    model = {
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "base_rate": round(sum(y) / len(y), 4),
    }

    summary = summarize(test, labels, cancelled)
    ci_held = ring_bootstrap_ci(test, labels)
    ci_stopped = ring_bootstrap_ci(test, labels, cancelled=cancelled, count_cancelled=True)
    test_rings = {labels[r.account_id].ring_id for r in test if labels[r.account_id].ring_id}
    stopped = rings_stopped(test, labels, cancelled)

    # Unseen attacks: retrain without one archetype, score that archetype's TEST
    # cashouts. "Rules alone" applies the policy with the model switched off.
    unseen: dict[str, dict[str, float]] = {}
    for arch in RING_ARCHETYPES:
        rows = [s for s in snaps if labels[s.account_id].archetype == arch
                and split.is_test(labels[s.account_id])]
        if not rows:
            continue
        without = train_scorer(snaps, labels, include=train_ids, exclude_archetypes={arch})

        def held(probs: list[float], rows: list = rows) -> float:  # type: ignore[type-arg]
            n = sum(policy.apply(s, pr)[0] is not Decision.APPROVE
                    for s, pr in zip(rows, probs, strict=True))
            return round(n / len(rows), 4)

        unseen[arch] = {
            "cashouts": len(rows),
            "held_seen": held(scorer.probabilities(rows)),
            "held_unseen": held(without.probabilities(rows)),
            "held_rules_only": held([0.0] * len(rows)),
        }

    def brief(r: DecisionRecord) -> dict[str, Any]:
        return {
            "cashout_id": r.cashout_id,
            "segment": labels[r.account_id].archetype,
            "decision": r.decision.value,
            "probability": r.probability,
            "rules": r.fired_rules,
            "reasons": [x.message for x in r.reasons][:3],
        }

    legit_held = sorted(
        (r for r in test if not labels[r.account_id].is_fraud and r.decision is not Decision.APPROVE),
        key=lambda r: r.probability or 0.0,
        reverse=True,
    )
    fraud_missed = [
        r for r in test
        if labels[r.account_id].is_fraud and r.decision is Decision.APPROVE
        and r.cashout_id not in cancelled
    ]
    rings = ring_detection(svc.store, labels, groups=set(split.test_groups))
    return {
        "dataset": {
            "accounts": len(dataset.accounts),
            "events": len(dataset.events),
            "cashouts": len(boot.records),
            "test_cashouts": len(test),
            "test_fraud_cashouts": sum(y),
            "test_rings": len(test_rings),
        },
        "policy": policy.version,
        "model": model,
        "operating_point": summary.as_dict(),
        "fraud_held_ci90": [round(ci_held[0], 4), round(ci_held[1], 4)],
        "fraud_stopped_ci90": [round(ci_stopped[0], 4), round(ci_stopped[1], 4)],
        "rings_stopped": {"stopped": len(stopped), "test_rings": len(test_rings)},
        "freeze_alerts": len(svc.alerts),
        "rings": rings,
        "unseen_attacks": unseen,
        "latency": latency(boot.records),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "top_legit_held": [brief(r) for r in legit_held[:6]],
        "fraud_missed": [brief(r) for r in fraud_missed[:8]],
        "fraud_missed_by_segment": dict(Counter(labels[r.account_id].archetype for r in fraud_missed)),
        "coefficients": {k: round(v, 3) for k, v in sorted(
            scorer.coefficients().items(), key=lambda kv: -abs(kv[1]))},
    }


def render(rep: dict[str, Any]) -> str:
    ds, m, op = rep["dataset"], rep["model"], rep["operating_point"]
    fr, lg = op["fraud"], op["legit"]
    rings, lat = rep["rings"], rep["latency"]
    ci_h, ci_s = rep["fraud_held_ci90"], rep["fraud_stopped_ci90"]
    out = [
        f"# Cashout Guard eval (policy `{rep['policy']}`, held-out test split)",
        "",
        "Synthetic data with planted rings: this shows how the pipeline behaves, not how it",
        "would do on a real app.",
        "",
        f"{ds['accounts']:,} accounts, {ds['events']:,} events, {ds['cashouts']:,} cashouts. "
        f"Test split: {ds['test_cashouts']:,} cashouts, {ds['test_fraud_cashouts']} of them fraud "
        f"({m['base_rate']:.2%}), from {ds['test_rings']} held-out rings. Rings, households and "
        "referral pairs are kept whole on one side of the split.",
        "",
        "## Headline",
        "",
        "| | |",
        "|---|---:|",
        f"| fraud cashouts held at decision | {fr['held_rate']:.1%} (90% CI {ci_h[0]:.0%}-{ci_h[1]:.0%}) |",
        f"| fraud cashouts stopped (held, or cancelled by a group freeze) | {fr['stopped_rate']:.1%} "
        f"(90% CI {ci_s[0]:.0%}-{ci_s[1]:.0%}) |",
        f"| fraud paid out | ${fr['amount_paid_out']:,.0f} of ${fr['amount']:,.0f} |",
        f"| honest cashouts sent to review | {lg['review_rate']:.2%} |",
        f"| honest cashouts blocked | {lg['block_rate']:.2%} |",
        f"| honest payouts cancelled by a group freeze | {lg['cancelled_rate']:.2%} |",
        f"| reviews per 1,000 cashouts | {op['reviews_per_1k']:.1f} "
        f"(plus {op['blocks_per_1k']:.1f} blocks) |",
        f"| model PR-AUC / ROC-AUC | {m['pr_auc']:.3f} / {m['roc_auc']:.3f} |",
        f"| scoring latency p50 / p95 / p99 | {lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} / "
        f"{lat['p99_ms']:.2f} ms |",
        "",
        "CIs resample whole rings. Latency is in-process (features + model + policy) on "
        f"{rep['machine']}; it does not include HTTP.",
        "",
        "## By segment",
        "",
        "| segment | kind | cashouts | approve | review | block | cancelled |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for seg, b in op["by_archetype"].items():
        kind = "honest" if seg in LEGIT_SEGMENTS else "fraud"
        out.append(
            f"| {seg} | {kind} | {b['cashouts']:,} | {b['approve_rate']:.1%} | {b['review_rate']:.1%} | "
            f"{b['block_rate']:.1%} | {b['cancelled_rate']:.1%} |"
        )
    out += [
        "",
        "## Linked groups vs planted rings (test split)",
        "",
        f"Linked groups recover **{rings['rings_found']} of {rings['planted_rings']}** planted rings. "
        f"Of {rings['linked_groups']} linked groups, {rings['linked_groups_mostly_fraud']} are mostly "
        f"fraud ({rings['ring_precision']:.0%}); the rest are honest "
        f"({_counts(rings['legit_linked_groups_by_kind'])}). A link is evidence, not a verdict.",
        "",
        "| archetype | found | planted |",
        "|---|---:|---:|",
    ]
    for arch, v in rings["by_archetype"].items():
        out.append(f"| {arch} | {v['found']} | {v['planted']} |")
    out += [
        "",
        "## Unseen attacks",
        "",
        "Test cashouts of each ring type, held by the live policy when the model was trained with",
        "that type, without it, and with the model switched off (rules only). The rules were",
        "written with every type in view, so the last column flatters them.",
        "",
        "| archetype | cashouts | model saw it | model never saw it | rules only |",
        "|---|---:|---:|---:|---:|",
    ]
    for arch, v in rep["unseen_attacks"].items():
        out.append(f"| {arch} | {v['cashouts']} | {v['held_seen']:.0%} | {v['held_unseen']:.0%} | "
                   f"{v['held_rules_only']:.0%} |")
    out += ["", "## Honest cashouts it holds (highest score first)", "",
            "| cashout | segment | decision | P(fraud) | why |", "|---|---|---|---:|---|"]
    for e in rep["top_legit_held"]:
        why = "; ".join(e["reasons"]) or ", ".join(e["rules"])
        out.append(f"| {e['cashout_id']} | {e['segment']} | {e['decision']} | "
                   f"{e['probability']:.3f} | {why} |")
    missed = rep["fraud_missed_by_segment"]
    out += ["", f"## Fraud it lets through ({sum(missed.values())} cashouts: {_counts(missed)})", "",
            "| cashout | archetype | P(fraud) |", "|---|---|---:|"]
    for e in rep["fraud_missed"]:
        out.append(f"| {e['cashout_id']} | {e['segment']} | {e['probability']:.3f} |")
    out += [
        "",
        "Stealth rings share no device, payout destination or referral at cashout time and",
        "earn at a near-normal rate, so nothing on the request separates them. Catching them",
        "needs signals this demo doesn't have: device integrity, proxy detection, payout",
        "beneficiary names.",
        "",
        "## Model weights (standardized)",
        "",
        "Signs are fixed by domain logic (see scorer/model.py); a weight at 0 means the fit",
        "wanted the wrong sign. Weights are conditional on each other, not standalone effects.",
        "",
        "| feature | weight |",
        "|---|---:|",
    ]
    for k, v in rep["coefficients"].items():
        out.append(f"| {k} | {v:+.2f} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Held-out eval of the live policy.")
    ap.add_argument("--policy", default=str(paths.LIVE_POLICY))
    ap.add_argument("--out", default=str(paths.REPORTS_DIR))
    args = ap.parse_args(argv)
    rep = run(load_or_generate(), load_policy(Path(args.policy)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = render(rep)
    (out / "eval.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
