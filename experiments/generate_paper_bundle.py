"""Generate paper-ready tables, LaTeX snippets, and appendix from results/.

Run after experiments complete:
    conda activate uavcvgm
    cd /path/to/UAV_Traffic_Monitoring_code
    PYTHONPATH=src python experiments/generate_paper_bundle.py

Writes to docs/paper/generated/:
  - per_seed_results.md
  - latex_tables.tex
  - tableA_simplified.md
  - source_training_summary.md
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "paper" / "generated"
SEEDS = [0, 42, 2024]
DOMAINS = ["uit", "tai"]


def _load(exp: str) -> dict[int, dict]:
    d = RESULTS / exp
    out = {}
    for p in sorted(d.glob("seed_*.json")):
        s = int(p.stem.split("_")[1])
        out[s] = json.loads(p.read_text())
    return out


def _m50(rec: dict, dom: str) -> float | None:
    t = rec.get("targets", {}).get(dom, {})
    v = t.get("map50")
    if v is None:
        return None
    return float(v) * 100 if float(v) <= 1 else float(v)


def _agg(vals: list[float]) -> str:
    if not vals:
        return "TBD"
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}"


def _latex_row(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


EXPERIMENTS = {
    "Zero-shot": ("e1_zero_shot", None),
    "BN Recalibration": ("e2_bn_recalibration", "BN only"),
    "Full Fine-Tuning": ("e3_full_finetune", "9.5M (100\\%)"),
    "Fixed Augmentation (E4)": ("e4_fixed_augmentation", "aug policy"),
    "Random Search": ("e5_random_search", None),
    "Bayesian Opt (TPE)": ("e6_bayesian_opt", None),
    "CVGM (Ours)": ("run_cvgm", "$\\sim$10 hyperparams"),
}


def per_seed_md() -> str:
    lines = ["# Per-seed Results (mAP@0.5, %)\n"]
    for label, (exp, _) in EXPERIMENTS.items():
        data = _load(exp)
        if not data:
            continue
        lines.append(f"## {label}\n")
        lines.append("| Seed | UIT-ADrone | TAI |")
        lines.append("|------|------------|-----|")
        for s in SEEDS:
            if s not in data:
                lines.append(f"| {s} | — | — |")
                continue
            u, t = _m50(data[s], "uit"), _m50(data[s], "tai")
            lines.append(f"| {s} | {u:.1f} | {t:.1f} |")
        uit = [_m50(data[s], "uit") for s in SEEDS if s in data]
        tai = [_m50(data[s], "tai") for s in SEEDS if s in data]
        uit = [v for v in uit if v is not None]
        tai = [v for v in tai if v is not None]
        lines.append(f"| **Mean ± std** | **{_agg(uit)}** | **{_agg(tai)}** |\n")
    return "\n".join(lines) + "\n"


def cvgm_delta_md() -> str:
    zs, cv = _load("e1_zero_shot"), _load("run_cvgm")
    lines = ["## CVGM vs Zero-shot (percentage points)\n",
             "| Seed | Δ UIT | Δ TAI |",
             "|------|-------|-------|"]
    for s in SEEDS:
        if s in zs and s in cv:
            du = _m50(cv[s], "uit") - _m50(zs[s], "uit")
            dt = _m50(cv[s], "tai") - _m50(zs[s], "tai")
            lines.append(f"| {s} | {du:+.1f} | {dt:+.1f} |")
    return "\n".join(lines) + "\n"


def table_a_simplified() -> str:
    e7 = _load("e7_target_ablation")
    if not e7:
        return "# Table A (simplified)\n\nNo E7 results.\n"
    stages = [
        ("1_baseline", "Baseline (source YOLOv26s)"),
        ("2_aug", "+ CVGM-tuned augmentation & LR"),
        ("5_shift_stal", "CVGM-adapted (final checkpoint)"),
    ]
    stage_dom: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in e7.values():
        for stage, row in rec.get("stages", {}).items():
            for dom in DOMAINS:
                v = _m50({"targets": {dom: row.get(dom, {})}}, dom)
                if v is not None:
                    stage_dom[stage][dom].append(v)
    base_u = statistics.mean(stage_dom["1_baseline"]["uit"])
    base_t = statistics.mean(stage_dom["1_baseline"]["tai"])
    lines = [
        "# Table A — Simplified Ablation (recommended for paper)\n",
        "Stages 3–4 are omitted because CVGM v2 uses the stock Ultralytics trainer; "
        "STAL/TFL/MC-Dropout modules do not affect training under this protocol.\n",
        "",
        "| Configuration | UIT-ADrone | TAI | Avg. gain (pp) |",
        "|---|---:|---:|---:|",
    ]
    for key, label in stages:
        u = stage_dom[key]["uit"]
        t = stage_dom[key]["tai"]
        gain = (statistics.mean(u) + statistics.mean(t)) / 2 - (base_u + base_t) / 2
        lines.append(f"| {label} | {_agg(u)} | {_agg(t)} | {gain:+.1f} |")
    return "\n".join(lines) + "\n"


def source_summary() -> str:
    lines = ["# Source Training (VisDrone val mAP@0.5)\n",
             "| Seed | Epochs | mAP@0.5 (%) | mAP@0.5:0.95 (%) |",
             "|------|--------|-------------|------------------|"]
    for s in SEEDS:
        csv_path = RESULTS / "source" / f"yolo26s_visdrone_seed{s}" / "results.csv"
        if not csv_path.exists():
            lines.append(f"| {s} | 100 | — | — |")
            continue
        with csv_path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        last = rows[-1]
        m50 = float(last["metrics/mAP50(B)"]) * 100
        m5095 = float(last["metrics/mAP50-95(B)"]) * 100
        lines.append(f"| {s} | 100 | {m50:.1f} | {m5095:.1f} |")
    return "\n".join(lines) + "\n"


def latex_tables() -> str:
    lines = [
        r"% Auto-generated by experiments/generate_paper_bundle.py",
        r"% Paste into paper; adjust caption labels as needed.",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-domain detection on held-out target test sets (mean $\pm$ std over seeds $\{0,42,2024\}$). Primary metric: mAP@0.5.}",
        r"\label{tab:main}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & UIT-ADrone & TAI & Trainable params \\",
        r"\midrule",
    ]
    table_b = [
        ("Zero-shot", "e1_zero_shot", "0"),
        ("BN recalibration", "e2_bn_recalibration", "BN stats"),
        ("Full fine-tuning", "e3_full_finetune", "9.5M"),
        ("CVGM (ours)", "run_cvgm", "$\\sim$10"),
    ]
    for label, exp, params in table_b:
        data = _load(exp)
        uit = [_m50(data[s], "uit") for s in SEEDS if s in data]
        tai = [_m50(data[s], "tai") for s in SEEDS if s in data]
        uit = [v for v in uit if v is not None]
        tai = [v for v in tai if v is not None]
        lines.append(_latex_row([label, _agg(uit), _agg(tai), params]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{HPO baselines at matched inner-loop budget (120 source epochs total).}",
        r"\label{tab:hpo}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Strategy & UIT-ADrone & TAI & Inner epochs \\",
        r"\midrule",
    ]
    for label, exp, _ in [
        ("Random search", "e5_random_search", None),
        ("Bayesian opt (TPE)", "e6_bayesian_opt", None),
        ("CVGM (ours)", "run_cvgm", None),
    ]:
        data = _load(exp)
        uit = [_m50(data[s], "uit") for s in SEEDS if s in data]
        tai = [_m50(data[s], "tai") for s in SEEDS if s in data]
        uit = [v for v in uit if v is not None]
        tai = [v for v in tai if v is not None]
        budget = "120"
        if data:
            rec = next(iter(data.values()))
            budget = str(rec.get("inner_epochs_total", 120))
        lines.append(_latex_row([label, _agg(uit), _agg(tai), budget]))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_seed_results.md").write_text(per_seed_md() + "\n" + cvgm_delta_md())
    (OUT / "tableA_simplified.md").write_text(table_a_simplified())
    (OUT / "source_training_summary.md").write_text(source_summary())
    (OUT / "latex_tables.tex").write_text(latex_tables())
    print(f"Paper bundle written to {OUT}/")


if __name__ == "__main__":
    main()
