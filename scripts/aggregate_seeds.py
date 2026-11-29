"""Aggregate Step 3 CE results across seeds, per input format, from reports/ladder_results.csv. CPU only, read-only.

Run selection (one run per format x seed, printed with its run id):
    --manifest reports/queues/<queue_id>.tsv   the runs of one queue (status ok only)       <- use this for claims
    --select latest (default) | new | legacy   newest timestamped run per format/seed (latest falls back to legacy)
Ladder rows are matched on (model "Step 3 (CE Fine-Tuned, seed=N)", format, run_id); a selected run without
ladder rows (e.g. it crashed in final evaluation) is reported as missing, never silently replaced.

Per format, across seeds: mean, sample sd (ddof=1), min, max of
  test_real macro recall (per distinct sentence) and row recall, test_real AUC,
  test_template recall and FPR, hn_test_only_fpr on test_template / test_real / test_ood,
  test_ood recall and AUC, delta vs Step 1 TF-IDF (frege) on test_real and its CI lower bound.
The delta in the ladder is always vs TF-IDF; format-vs-format deltas need probabilities: scripts/compare_formats.py.

Usage:  python scripts/aggregate_seeds.py [--manifest reports/queues/<queue_id>.tsv | --select legacy]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from run_ids import FORMATS, select_runs  # noqa: E402

LADDER = ROOT / "reports" / "ladder_results.csv"
REQUIRED_SEEDS = 3  # CLAUDE.md section 4: 3 seeds for final claims

# (label, split, ladder column)
METRICS = [
    ("test_real macro recall", "test_real", "real_macro_recall"),
    ("test_real row recall", "test_real", "recall"),
    ("test_real AUC", "test_real", "auc"),
    ("test_template recall", "test_template", "recall"),
    ("test_template FPR", "test_template", "fpr"),
    ("hn_test_only_fpr test_template", "test_template", "hn_test_only_fpr"),
    ("hn_test_only_fpr test_real", "test_real", "hn_test_only_fpr"),
    ("hn_test_only_fpr test_ood", "test_ood", "hn_test_only_fpr"),
    ("test_ood recall", "test_ood", "recall"),
    ("test_ood AUC", "test_ood", "auc"),
    ("delta vs TF-IDF", "test_real", "real_delta_mean"),
    ("delta vs TF-IDF CI lower", "test_real", "real_delta_ci_low"),
]


def ms(s: pd.Series) -> str:
    s = s.dropna()
    if len(s) == 0:
        return "n/a"
    if len(s) == 1:
        return f"{s.iloc[0]:.4f} (n=1, no sd)"
    return f"{s.mean():.4f} ± {s.std(ddof=1):.4f}  [min {s.min():.4f}, max {s.max():.4f}] (n={len(s)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--select", choices=["latest", "new", "legacy"], default="latest")
    args = ap.parse_args()

    lad = pd.read_csv(LADDER, dtype={"run_id": str})
    if "run_id" not in lad.columns:
        lad["run_id"] = "legacy"
    runs = select_runs(args.manifest, args.select)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    src = f"manifest {args.manifest}" if args.manifest else f"--select {args.select}"
    print(f"RUN SELECTION ({src})")
    print(runs[["format", "seed", "run_id", "deterministic", "ckpt_mtime"]].to_string(index=False))

    rows, missing = [], []
    for _, r in runs.iterrows():
        g = lad[(lad["model"] == f"Step 3 (CE Fine-Tuned, seed={r['seed']})") & (lad["format"] == r["format"])
                & (lad["run_id"] == r["run_id"])]
        if g.empty:
            missing.append(f"{r['format']}/{r['seed']}/{r['run_id']}")
            continue
        rec = {"format": r["format"], "seed": int(r["seed"]), "run_id": r["run_id"]}
        vt = g[g["split"] == "val_template"]
        rec["threshold"] = float(vt["threshold"].iloc[0]) if len(vt) else float("nan")
        for label, split, col in METRICS:
            x = g[g["split"] == split][col]
            rec[label] = float(x.iloc[0]) if len(x) and pd.notna(x.iloc[0]) else float("nan")
        rows.append(rec)
    if missing:
        print("\nSELECTED RUNS WITHOUT LADDER ROWS (excluded below): " + ", ".join(missing))
    if not rows:
        sys.exit("no ladder rows for the selected runs")
    tab = pd.DataFrame(rows).sort_values(["format", "seed"])

    print("\nPER RUN (from reports/ladder_results.csv)")
    short = {"test_real macro recall": "real_macro", "test_real row recall": "real_recall", "test_real AUC": "real_auc",
             "test_template recall": "tmpl_recall", "test_template FPR": "tmpl_fpr",
             "hn_test_only_fpr test_template": "hnTO_tmpl", "hn_test_only_fpr test_real": "hnTO_real",
             "hn_test_only_fpr test_ood": "hnTO_ood", "test_ood recall": "ood_recall", "test_ood AUC": "ood_auc",
             "delta vs TF-IDF": "delta", "delta vs TF-IDF CI lower": "delta_lo"}
    print(tab.rename(columns=short).round(4).to_string(index=False))

    ref = lad[lad["model"] == "Step 1 (TF-IDF + LogReg)"]
    if len(ref):
        def r1(split, col):
            x = ref[ref["split"] == split][col]
            return float(x.iloc[0]) if len(x) else float("nan")
        print(f"\nREFERENCE Step 1 TF-IDF (frege): test_template recall {r1('test_template', 'recall'):.4f} "
              f"FPR {r1('test_template', 'fpr'):.4f} | test_real macro {r1('test_real', 'real_macro_recall'):.4f} "
              f"AUC {r1('test_real', 'auc'):.4f} | test_ood recall {r1('test_ood', 'recall'):.4f} "
              f"AUC {r1('test_ood', 'auc'):.4f}")

    print("\nACROSS SEEDS, per format (mean ± sample sd [min, max])")
    for fmt in [f for f in FORMATS if f in set(tab["format"])]:
        g = tab[tab["format"] == fmt]
        seeds = g["seed"].tolist()
        print(f"\n== {fmt}: {len(seeds)} seed(s) {seeds}, run_ids {g['run_id'].tolist()}")
        if len(seeds) < REQUIRED_SEEDS:
            print(f"   only {len(seeds)} of the {REQUIRED_SEEDS} seeds required for a final claim (CLAUDE.md section 4)")
        for label, _, _ in METRICS:
            print(f"   {label:<32} {ms(g[label])}")
        lows = g["delta vs TF-IDF CI lower"].dropna()
        if len(lows):
            print(f"   -> delta vs TF-IDF lower bound > 0 in {int((lows > 0).sum())}/{len(lows)} seed(s); "
                  f"worst {lows.min():+.4f} (seed {int(g.loc[lows.idxmin(), 'seed'])})")


if __name__ == "__main__":
    main()
