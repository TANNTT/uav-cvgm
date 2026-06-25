"""Aggregate per-seed experiment outputs into results tables.

Reads ``results/<experiment>/seed_*.json`` and writes:
  * results/tables/tableA_target_ablation.{csv,md}   (E7 ablation)
  * results/tables/tableB_cvgm_vs_finetune.{csv,md}  (E1/E2/E3/CVGM)
  * results/tables/tableC_hpo.{csv,md}               (E5/E6/CVGM)
  * results/tables/significance.md                   (Wilcoxon vs CVGM)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from _common import RESULTS_DIR, log
from uav_cvgm.eval.stats import aggregate_seeds, wilcoxon_compare

TABLES = RESULTS_DIR / "tables"
DOMAINS = ["uit", "tai"]


def _load(experiment: str) -> list[dict]:
    d = RESULTS_DIR / experiment
    if not d.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(d.glob("seed_*.json"))]


def _map50_by_domain(records: list[dict]) -> dict[str, list[float]]:
    """Collect per-domain mAP@0.5 across seeds from a method's records."""
    out = defaultdict(list)
    for rec in records:
        for dom in DOMAINS:
            t = rec.get("targets", {}).get(dom)
            if t and "map50" in t:
                out[dom].append(float(t["map50"]) * (100 if t["map50"] <= 1 else 1))
    return out


def _fmt(agg):
    return f"{agg['mean']:.1f} ± {agg['std']:.1f}" if agg["n"] else "TBD"


def _write(name: str, header: list[str], rows: list[list[str]]):
    TABLES.mkdir(parents=True, exist_ok=True)
    # CSV
    csv = [",".join(header)] + [",".join(str(c) for c in r) for r in rows]
    (TABLES / f"{name}.csv").write_text("\n".join(csv) + "\n")
    # Markdown
    md = ["| " + " | ".join(header) + " |",
          "| " + " | ".join("---" for _ in header) + " |"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")
    log.info("Wrote %s.{csv,md}", name)


def table_b():
    methods = [("Zero-shot Baseline", "e1_zero_shot", "0"),
               ("BN Recalibration", "e2_bn_recalibration", "BN only"),
               ("Full Fine-Tuning", "e3_full_finetune", "9.5M (100%)"),
               ("CVGM-Adapted (Ours)", "run_cvgm", "~10 hyperparams")]
    rows = []
    for label, exp, params in methods:
        by_dom = _map50_by_domain(_load(exp))
        rows.append([label,
                     _fmt(aggregate_seeds(by_dom.get("uit", []))),
                     _fmt(aggregate_seeds(by_dom.get("tai", []))),
                     params])
    _write("tableB_cvgm_vs_finetune",
           ["Method", "UIT-ADrone mAP@0.5", "TAI mAP@0.5", "Trainable Params"], rows)


def table_c():
    methods = [("Random Search", "e5_random_search"),
               ("Bayesian Opt (TPE)", "e6_bayesian_opt"),
               ("CVGM (Ours)", "run_cvgm")]
    rows = []
    for label, exp in methods:
        recs = _load(exp)
        by_dom = _map50_by_domain(recs)
        budget = recs[0].get("inner_epochs_total", "matched") if recs else "matched"
        rows.append([label,
                     _fmt(aggregate_seeds(by_dom.get("uit", []))),
                     _fmt(aggregate_seeds(by_dom.get("tai", []))),
                     str(budget)])
    _write("tableC_hpo",
           ["HPO Strategy", "UIT-ADrone mAP@0.5", "TAI mAP@0.5", "Compute (inner epochs)"], rows)


def table_a():
    recs = _load("e7_target_ablation")
    if not recs:
        log.warning("No E7 records; skipping Table A")
        return
    labels = {"1_baseline": "Baseline (Source YOLOv26s)",
              "2_aug": "+ CVGM-Tuned Augmentation",
              "3_stal_tfl": "+ Tuned Augmentation & LR",
              "4_mc_localnorm": "+ Full CVGM v2 Config",
              "5_shift_stal": "CVGM-Adapted (Ours)"}
    # per-stage per-domain across seeds
    stage_dom = defaultdict(lambda: defaultdict(list))
    for rec in recs:
        for stage, row in rec.get("stages", {}).items():
            for dom in DOMAINS:
                t = row.get(dom)
                if t and "map50" in t:
                    stage_dom[stage][dom].append(float(t["map50"]) * (100 if t["map50"] <= 1 else 1))
    base = {d: aggregate_seeds(stage_dom.get("1_baseline", {}).get(d, []))["mean"] for d in DOMAINS}
    rows = []
    for stage, label in labels.items():
        u = aggregate_seeds(stage_dom.get(stage, {}).get("uit", []))
        t = aggregate_seeds(stage_dom.get(stage, {}).get("tai", []))
        gains = []
        for d, agg in [("uit", u), ("tai", t)]:
            if agg["n"] and base.get(d) == base.get(d):
                gains.append(agg["mean"] - base[d])
        gain = f"{sum(gains) / len(gains):+.1f}" if gains else "TBD"
        rows.append([label, _fmt(u), _fmt(t), gain])
    _write("tableA_target_ablation",
           ["Configuration", "UIT-ADrone mAP@0.5", "TAI mAP@0.5", "Avg. Gain vs Baseline (pp)"], rows)


def significance():
    cvgm = _map50_by_domain(_load("run_cvgm"))
    lines = ["# Wilcoxon signed-rank (paired by seed) vs CVGM\n"]
    baselines = {"Zero-shot": "e1_zero_shot", "BN Recal": "e2_bn_recalibration",
                 "Full FT": "e3_full_finetune", "Random Search": "e5_random_search",
                 "Bayesian Opt": "e6_bayesian_opt"}
    for label, exp in baselines.items():
        by = _map50_by_domain(_load(exp))
        lines.append(f"\n## {label}")
        for dom in DOMAINS:
            if cvgm.get(dom) and by.get(dom):
                w = wilcoxon_compare(cvgm[dom], by[dom])
                lines.append(f"- {dom}: mean_diff={w['mean_diff']:+.2f} pp, "
                             f"p={w['pvalue']:.4f} (n={w['n']})")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "significance.md").write_text("\n".join(lines) + "\n")
    log.info("Wrote significance.md")


def main():
    table_a()
    table_b()
    table_c()
    significance()
    log.info("All tables written to %s", TABLES)


if __name__ == "__main__":
    main()
