"""Revision 1 statistics and tables (PeerJ CS cs-143686).

Unit of analysis = (fold, seed): fold 0 has seeds {0, 42, 2024} (published split),
folds 1-3 have seed 0 in batch 1 and seeds {42, 2024} in batch 2 (12 units in total). Every method is paired with every other method on
the same units, so differences are computed per unit.

  * mean +- sd over units, and per-fold means
  * paired difference with a hierarchical bootstrap 95% CI (resample folds, then
    seeds inside each fold; 10 000 replicates)
  * Wilcoxon signed-rank (exact, two-sided) with Holm correction inside each family
  * effect size = matched-pairs rank-biserial correlation r (Kerby 2014), labelled
    |r| < 0.1 negligible, < 0.3 small, < 0.5 medium, otherwise large
  * Spearman correlation between the validation score of the selected configuration
    and its test score (R2-5)
  * wall-clock and GPU-hours per method (R1-8, R2-6, R2-11)

Writes results/rev1/tables/*.md and prints them.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REV = RES / "rev1"
OUT = REV / "tables"
DOMAINS = ("uit", "tai")
FOLD0_SEEDS = (0, 42, 2024)
ORIGINAL = {  # fold-0 results produced by the published runners
    "zero_shot": "e1_zero_shot", "bn_original": "e2_bn_recalibration",
    "e3": "e3_full_finetune", "fixed_aug": "e4_fixed_augmentation",
    "rs": "e5_random_search", "tpe18_original": "e6_bayesian_opt", "cvgm": "run_cvgm",
}
REV_NAME = {"e3": "ft_e3"}   # rev1 folder name when it differs from the method key
LABELS = {
    "zero_shot": "Zero-shot (E1)", "bn_original": "BN recal., published E2 (stretched input)",
    "bn_val200": "BN recal., 200 labelled images (fixed input)",
    "bn_testtime": "BN recal., unlabelled test frames (test-time)",
    "e3": "Full FT, published schedule (E3)", "ft_full_short": "Full FT, short schedule",
    "ft_freeze_backbone": "Frozen-backbone FT", "ft_head_only": "Detection-head-only FT",
    "fixed_aug": "Fixed augmentation (E4)", "rs": "Random search (E5)",
    "tpe5": "TPE, 5 start-up trials (E6)",
    "tpe": "Optuna random sampling (TPE defaults, 8 parameters)",
    "tpe18_original": "Optuna random sampling (TPE defaults, published 18-dim)",
    "cvgm": "CVGM",
}
ORDER = list(LABELS)
# 16 Dec 2026: with Optuna's default of 10 start-up trials and 10 trials, "tpe" sampled every candidate at
# random. E6 is now "tpe5". The old 12-unit runs are reported for reference only, outside every test family;
# the family "each method vs zero-shot" keeps the structure fixed before batch 2 (12 comparisons).
REFERENCE_ONLY = {"tpe"}
LEGACY_FOLD0 = {"bn_original", "tpe18_original"}


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def collect():
    """data[method][(fold, seed)] = {'uit': map50, 'tai': map50, 'val': ..., 'json': ...}"""
    data = defaultdict(dict)
    for m, folder in ORIGINAL.items():
        for s in FOLD0_SEEDS:
            d = _load(RES / folder / f"seed_{s}.json")
            if d and d.get("targets"):
                data[m][(0, s)] = _row(d)
    for mdir in sorted(REV.glob("*")):
        if not mdir.is_dir() or mdir.name in ("tables", "ft_runs", "bn_ckpt"):
            continue
        key = {v: k for k, v in REV_NAME.items()}.get(mdir.name, mdir.name)
        for f in sorted(mdir.glob("fold*_seed*.json")):
            if "_n" in f.stem:
                continue
            d = _load(f)
            if d and d.get("targets"):
                data[key][(int(d["fold"]), int(d["seed"]))] = _row(d)
    return data


def _row(d):
    r = {dom: 100.0 * float(d["targets"][dom]["map50"]) for dom in DOMAINS if dom in d["targets"]}
    if "best_v_val" in d:
        r["val"] = 100.0 * (1.0 - float(d["best_v_val"]))
    r["json"] = d
    return r


def hier_boot(diffs: dict, reps=10000, seed=0):
    """diffs[(fold, seed)] -> value. Resample folds, then seeds within fold."""
    rng = np.random.default_rng(seed)
    by_fold = defaultdict(list)
    for (f, _), v in diffs.items():
        by_fold[f].append(v)
    folds = sorted(by_fold)
    out = np.empty(reps)
    for i in range(reps):
        vals = []
        for f in rng.choice(folds, size=len(folds), replace=True):
            v = by_fold[f]
            vals.extend(rng.choice(v, size=len(v), replace=True))
        out[i] = np.mean(vals)
    return np.percentile(out, [2.5, 97.5])


def rank_biserial(x):
    x = np.asarray([v for v in x if v != 0.0])
    if len(x) == 0:
        return 0.0
    rk = stats.rankdata(np.abs(x))
    return float((rk[x > 0].sum() - rk[x < 0].sum()) / rk.sum())


def label(r):
    a = abs(r)
    return "negligible" if a < 0.1 else "small" if a < 0.3 else "medium" if a < 0.5 else "large"


def holm(ps):
    idx = np.argsort(ps)
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def compare(data, pairs, title):
    lines = [f"## {title}", "",
             "| Comparison | Domain | n | Mean diff (pp) | 95% CI (hier. bootstrap) | Wilcoxon p | Holm p | r (rank-biserial) | Effect |",
             "|---|---|---|---|---|---|---|---|---|"]
    for dom in DOMAINS:
        rows, ps = [], []
        for a, b in pairs:
            units = sorted(set(data.get(a, {})) & set(data.get(b, {})))
            diffs = {u: data[a][u][dom] - data[b][u][dom] for u in units if dom in data[a][u] and dom in data[b][u]}
            if len(diffs) < 2:
                continue
            v = np.array(list(diffs.values()))
            p = float(stats.wilcoxon(v, method="exact").pvalue) if np.any(v != 0) else 1.0
            lo, hi = hier_boot(diffs)
            r = rank_biserial(v)
            rows.append([f"{LABELS[a]} vs {LABELS[b]}", dom, len(v), v.mean(), lo, hi, p, r])
            ps.append(p)
        for row, padj in zip(rows, holm(ps) if ps else []):
            n, mu, lo, hi, p, r = row[2:]
            lines.append(f"| {row[0]} | {row[1]} | {n} | {mu:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.3f} | {padj:.3f} | {r:+.2f} | {label(r)} |")
    return lines + [""]


def main_table(data):
    lines = ["## Test mAP@0.5 (%), mean +- sd over (fold, seed) units", "",
             "| Method | n | UIT-ADrone | TAI | UIT per fold (0/1/2/3) | TAI per fold (0/1/2/3) | Units > zero-shot (UIT / TAI) |",
             "|---|---|---|---|---|---|---|"]
    for m in ORDER:
        if m not in data:
            continue
        u = data[m]
        cells = []
        for dom in DOMAINS:
            v = np.array([x[dom] for x in u.values() if dom in x])
            cells.append(f"{v.mean():.1f} +- {v.std(ddof=1) if len(v) > 1 else 0:.1f}")
        perf = []
        for dom in DOMAINS:
            fm = []
            for f in range(4):
                v = [x[dom] for (ff, _), x in u.items() if ff == f and dom in x]
                fm.append(f"{np.mean(v):.1f}" if v else "-")
            perf.append(" / ".join(fm))
        zs = data.get("zero_shot", {})
        common = sorted(set(u) & set(zs))
        if m == "zero_shot" or len(common) < len(zs):
            imp = "-"   # reference row, or a row evaluated on fold 0 only
        else:
            imp = " / ".join(f"{sum(u[k][dom] > zs[k][dom] for k in common)}/{len(common)}" for dom in DOMAINS)
        lines.append(f"| {LABELS[m]} | {len(u)} | {cells[0]} | {cells[1]} | {perf[0]} | {perf[1]} | {imp} |")
    return lines + [""]


def budget_table():
    lines = ["## Supervision budget, fold 0 (R2-4)", "",
             "| Method | Images per domain | Seed | UIT | TAI | Val mAP@0.5 of selected config |",
             "|---|---|---|---|---|---|"]
    for m, folder in (("cvgm", "run_cvgm"), ("rs", "e5_random_search")):
        for n in (50, 100, 200):
            for s in FOLD0_SEEDS:
                d = _load(RES / folder / f"seed_{s}.json") if n == 200 else _load(REV / m / f"fold0_seed{s}_n{n}.json")
                if not d or not d.get("targets"):
                    continue
                t = d["targets"]
                lines.append(f"| {LABELS[m]} | {n} | {s} | {100*t['uit']['map50']:.1f} | {100*t['tai']['map50']:.1f} | {100*(1-d['best_v_val']):.1f} |")
    return lines + [""]


def val_test_table(data):
    lines = ["## Validation score of the selected configuration vs test score (R2-5)", ""]
    xs, ys, tag = [], [], []
    for m in ("cvgm", "rs", "tpe5"):
        for u, r in data.get(m, {}).items():
            if "val" in r:
                xs.append(r["val"]); ys.append(np.mean([r[d] for d in DOMAINS])); tag.append((m, u))
    if len(xs) >= 4:
        rho, p = stats.spearmanr(xs, ys)
        lines.append(f"Pooled Spearman rho = {rho:+.2f} (p = {p:.3f}, n = {len(xs)} selected configurations; "
                     "pooled across folds, so it mixes fold difficulty with selection quality).")
        within = []
        units = sorted({u for _, u in tag})
        for u in units:
            pts = [(x, y) for (m, uu), x, y in zip(tag, xs, ys) if uu == u and m != "tpe18_original"]
            if len(pts) >= 3:
                r_u = stats.spearmanr([a for a, _ in pts], [b for _, b in pts]).correlation
                if r_u == r_u:
                    within.append(r_u)
        if within:
            lines.append(f"Within-unit Spearman (CVGM, RS, TPE ranked inside each (fold, seed)): "
                         f"mean rho = {np.mean(within):+.2f} over {len(within)} units. "
                         "Values near 0 mean a better validation score does not pick a better test model.")
        lines += ["", "| Method | Fold | Seed | Val mAP@0.5 | Mean test mAP@0.5 |", "|---|---|---|---|---|"]
        for (m, (f, s)), x, y in sorted(zip(tag, xs, ys)):
            lines.append(f"| {LABELS[m]} | {f} | {s} | {x:.1f} | {y:.1f} |")
    return lines + [""]


def _csv_hours(p: Path):
    try:
        r = list(csv.DictReader(open(p)))
        k = {x.strip(): x for x in r[0]}
        return float(r[-1][k["time"]]) / 3600.0
    except Exception:
        return None


def compute_table(data):
    """Wall-clock per (fold, seed) unit. Training jobs use 2 GPUs (DDP). GPU-hours count the shared source
    model W* on its own 2 GPUs and the method-specific part on n_gpu GPUs."""
    src = [h for s in FOLD0_SEEDS if (h := _csv_hours(RES / "source" / f"yolo26s_visdrone_seed{s}" / "results.csv"))]
    src_h = float(np.mean(src)) if src else float("nan")
    rows = []

    def add(name, extra_h, uses_source, n_gpu=2):
        tot = extra_h + (src_h if uses_source else 0.0)
        gpu_h = extra_h * n_gpu + (src_h * 2 if uses_source else 0.0)  # W* was trained on 2 GPUs
        rows.append(f"| {name} | {extra_h:.2f} | {'yes' if uses_source else 'no'} | {tot:.2f} | {gpu_h:.1f} |")

    hpo_old = defaultdict(list)
    for tagname, m in (("cvgm", "cvgm"), ("rs", "rs"), ("tpe", "tpe")):
        for s in FOLD0_SEEDS:
            inner = [_csv_hours(p) for p in (ROOT / "runs" / "detect" / "runs" / "hpo").glob(f"{tagname}_seed{s}_run*/results.csv")]
            inner = [h for h in inner if h]
            fin_dir = {"cvgm": "cvgm/cvgm_final", "rs": "e5/rs_final", "tpe": "e6/tpe_final"}[m]
            fin = _csv_hours(ROOT / "runs" / "detect" / "runs" / f"{fin_dir}_seed{s}" / "results.csv")
            if inner and fin:
                hpo_old[m].append(sum(inner) + fin)
    for m in ("cvgm", "rs", "tpe5"):
        new = [r["json"]["timing"]["search_h"] + r["json"]["timing"]["final_h"]
               for u, r in data.get(m, {}).items() if "timing" in r["json"]]
        v = hpo_old[m] + new
        if v:
            add(f"{LABELS[m]} (search + final 100-epoch retrain)", float(np.mean(v)), True)
    fa = [_csv_hours(ROOT / "runs" / "detect" / "runs" / "e4" / f"fixedaug_seed{s}" / "results.csv") for s in FOLD0_SEEDS]
    fa = [h for h in fa if h]
    if fa:
        add(f"{LABELS['fixed_aug']} (100-epoch retrain from COCO)", float(np.mean(fa)), False)
    e3 = [_csv_hours(RES / "e3_full_finetune" / f"ft_seed{s}" / "results.csv") for s in FOLD0_SEEDS]
    e3 = [h for h in e3 if h]
    if e3:
        add(LABELS["e3"], float(np.mean(e3)), True)
    for m in ("ft_full_short", "ft_freeze_backbone", "ft_head_only"):
        v = [r["json"]["timing"]["train_h"] for r in data.get(m, {}).values() if "timing" in r["json"]]
        if v:
            add(LABELS[m], float(np.mean(v)), True)
    for m in ("bn_val200", "bn_testtime"):
        v = [r["json"]["timing"]["total_h"] for r in data.get(m, {}).values() if "timing" in r["json"]]
        if v:
            add(LABELS[m] + " (recal. + eval)", float(np.mean(v)), True, n_gpu=1)
    head = ["## Compute per (fold, seed) unit (R1-8, R2-6, R2-11)", "",
            f"Shared source model W* (100 epochs from COCO): {src_h:.2f} h wall-clock on 2x RTX 4090.", "",
            "| Method | Method-specific wall-clock (h) | Needs W*? | Total wall-clock (h) | GPU-hours |",
            "|---|---|---|---|---|"]
    return head + rows + [""]


def main():
    data = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    adapt = [(m, "zero_shot") for m in ORDER if m != "zero_shot" and m not in REFERENCE_ONLY and m in data]
    adapt10 = [(a, b) for a, b in adapt if a not in LEGACY_FOLD0]
    hpo = [("cvgm", b) for b in ("fixed_aug", "rs", "tpe5") if b in data]
    weight = [("cvgm", b) for b in ("e3", "ft_full_short", "ft_freeze_backbone", "ft_head_only",
                                     "bn_val200", "bn_testtime") if b in data]
    md = (["# Revision 1 tables (generated by experiments/rev1_stats.py)", ""]
          + main_table(data)
          + compare(data, adapt, "Each method vs zero-shot (family: all adaptation methods)")
          + compare(data, adapt10, "Sensitivity: each method vs zero-shot without the two fold-0 reference rows")
          + compare(data, [("tpe", "zero_shot")], "Reference only: Optuna random sampling vs zero-shot (not in any family)")
          + compare(data, hpo, "CVGM vs other training-policy methods (family: training policy)")
          + compare(data, weight, "CVGM vs weight-based methods (family: weight based)")
          + budget_table() + val_test_table(data) + compute_table(data))
    txt = "\n".join(md)
    (OUT / "rev1_tables.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
