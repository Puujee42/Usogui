"""Step 3 / Step 5: compare CE runs across input formats and seeds from their predicted probabilities.

Read-only with respect to data, tests, thresholds and reports/ladder_results.csv. Writes only to
reports/compare_formats/ (validated probability caches and per-sentence tables).

Run selection (one run per format x seed, printed with its run id before anything is computed):
    --manifest reports/queues/<queue_id>.tsv   the runs of one queue (status ok only)       <- use this for claims
    --select latest (default) | new | legacy   newest timestamped run per format/seed (latest falls back to legacy)

Every metric uses the threshold stored in that run's checkpoint (chosen on val_template during training) and
eval_utils.evaluate_all_splits(save_to_csv=False), i.e. the same code that wrote the ladder. It prints:
  1. reproduction check: recomputed recall / fpr / auc / hn_test_only_fpr / real_macro_recall vs the ladder row
     with the same (model, format, run_id)
  2. per run: test_real macro recall [CI], row recall, AUC; test_template recall, FPR; test_ood recall, AUC;
     hn_test_only_fpr per split; and a SUPPLEMENTARY POST-HOC column (see below)
  3. per format: mean, sample sd (ddof=1), min, max over seeds
  4. paired bootstrap over the 119 distinct real sentences, reference minus each other format:
     (a) per seed (same seed for both formats), (b) seed-averaged: each sentence's detection rate is averaged
     over the seeds first, then the same bootstrap (2000 resamples, rng seed 42, normalize_payload)
  5. hard-negative FPR per hn_type per split, per run

POST-HOC column "posthoc_real_recall@fpr1": recall on test_real at the threshold that gives FPR <= 1% on test_real
ITSELF (select_threshold_max_fpr applied to test_real labels). It looks at test labels, so it is reported only as
supplementary context on separability; it is never used to select a threshold, checkpoint, format or seed.

Usage:
    python scripts/compare_formats.py --manifest reports/queues/<queue_id>.tsv
    python scripts/compare_formats.py --select legacy
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_utils import (  # noqa: E402
    compute_paired_real_bootstrap,
    evaluate_all_splits,
    normalize_payload,
    select_threshold_max_fpr,
)
from run_ids import FORMATS, run_name, select_runs  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_ce", ROOT / "src" / "22_train_ce.py")
train_ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_ce)  # guarded by __main__, so this only defines functions/classes

SPLITS = ["test_template", "test_real", "test_ood"]
OUT = ROOT / "reports" / "compare_formats"
LADDER = ROOT / "reports" / "ladder_results.csv"
EVAL_BATCH = 64  # same as 22_train_ce.py --eval-batch-size default, so bf16 padding matches the run
BOOT, BOOT_SEED = 2000, 42  # same as eval_utils.compute_paired_real_bootstrap
CHECK_COLS = ["recall", "fpr", "auc", "hn_test_only_fpr", "real_macro_recall"]


def model_label(seed: int) -> str:
    return f"Step 3 (CE Fine-Tuned, seed={seed})"


def load_probs(run: pd.Series, dfs: dict, device: str):
    """Return ({split: probs}, threshold, epoch) for one run. The cache is used only if it was made from this
    exact checkpoint file (same run id, size, mtime and threshold); otherwise the checkpoint is re-scored."""
    fmt, seed, rid = run["format"], int(run["seed"]), run["run_id"]
    ckpt_dir = Path(run["ckpt_dir"])
    ckpt_path = ckpt_dir / "best_model.pt"
    st = ckpt_path.stat()
    name = run_name(fmt, seed, rid)
    cache = OUT / f"probs_{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        ok = ({"ckpt_mtime_ns", "ckpt_size", "run_id", "threshold", "epoch"} <= set(z.files)
              and int(z["ckpt_mtime_ns"]) == st.st_mtime_ns and int(z["ckpt_size"]) == st.st_size
              and str(z["run_id"]) == rid
              and all(s in z.files and len(z[s]) == len(dfs[s]) for s in SPLITS))
        if ok:
            print(f"[{name}] using cache {cache.relative_to(ROOT)} (matches checkpoint)")
            return {s: z[s] for s in SPLITS}, float(z["threshold"]), int(z["epoch"])
        print(f"[{name}] cache {cache.relative_to(ROOT)} does not match the checkpoint on disk -> re-scoring")
    ck = torch.load(ckpt_path, weights_only=False, map_location="cpu")  # CPU: avoids the extra ~1.7 GiB on GPU
    if ck.get("format") != fmt or int(ck.get("seed", seed)) != seed:
        raise ValueError(f"{ckpt_path}: format/seed {ck.get('format')}/{ck.get('seed')} != {fmt}/{seed}")
    if ck.get("run_id", "legacy") != rid:
        raise ValueError(f"{ckpt_path}: run_id {ck.get('run_id', 'legacy')!r} != {rid!r}")
    thr, epoch = float(ck["threshold"]), int(ck["epoch"])
    print(f"[{name}] scoring {ckpt_path.relative_to(ROOT)} (epoch {epoch}, threshold {thr:.6g})", flush=True)
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base", attn_implementation="sdpa")
    model = train_ce.ModernBertClassifier(enc, pooling=ck.get("pooling", "mean"))
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    del ck
    probs = {}
    for s in SPLITS:
        probs[s], _ = train_ce.run_inference_on_split(
            dfs[s], model, tok, device, fmt=fmt, batch_size=EVAL_BATCH, max_len=512, return_embeddings=False
        )
    del model, enc
    if device == "cuda":
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, threshold=thr, epoch=epoch, run_id=rid,
                        ckpt_mtime_ns=st.st_mtime_ns, ckpt_size=st.st_size, **probs)
    return probs, thr, epoch


def sentence_rates(real: pd.DataFrame, probs: np.ndarray, thr: float) -> pd.Series:
    """Per distinct real sentence (normalize_payload): share of its attack rows scored >= thr."""
    y = real["label"].to_numpy()
    att = real[y == 1].assign(hit=(np.asarray(probs) >= thr)[y == 1])
    att["sent"] = att["payload"].map(normalize_payload)
    return att.groupby("sent", sort=True)["hit"].mean()


def boot_mean_ci(deltas: np.ndarray):
    rng = np.random.default_rng(BOOT_SEED)
    boots = [rng.choice(deltas, size=len(deltas), replace=True).mean() for _ in range(BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(deltas.mean()), float(lo), float(hi)


def check_against_ladder(lad: pd.DataFrame, res: pd.DataFrame, fmt: str, seed: int, rid: str):
    rows = lad[(lad["model"] == model_label(seed)) & (lad["format"] == fmt) & (lad["run_id"] == rid)]
    bad = []
    for s in SPLITS:
        r, mine = rows[rows["split"] == s], res[res["split"] == s]
        if r.empty:
            bad.append(f"{s}: no ladder row for run_id {rid}")
            continue
        for c in CHECK_COLS:
            a, b = mine[c].iloc[0], r[c].iloc[0]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) or pd.isna(b) or abs(float(a) - float(b)) > 1e-4:
                bad.append(f"{s} {c}: recomputed {a} vs ladder {b}")
    return bad


def ms(x: pd.Series) -> str:
    x = x.dropna()
    if len(x) == 0:
        return "n/a"
    if len(x) == 1:
        return f"{x.iloc[0]:.4f} (n=1, no sd)"
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f} [min {x.min():.4f}, max {x.max():.4f}] (n={len(x)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=None, help="reports/queues/<queue_id>.tsv")
    ap.add_argument("--select", choices=["latest", "new", "legacy"], default="latest")
    ap.add_argument("--formats", nargs="+", default=FORMATS, help="first format is the reference for paired deltas")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="restrict to these seeds (default: every seed in the selection)")
    ap.add_argument("--allow-subset", action="store_true",
                    help="allow --formats/--seeds to drop runs from the selection; without it, dropping any run exits 2")
    args = ap.parse_args()

    selected = select_runs(args.manifest, args.select)
    keep = selected["format"].isin(args.formats)
    if args.seeds is not None:
        keep &= selected["seed"].isin(args.seeds)
    dropped = selected[~keep]
    if len(dropped):
        print(f"WARNING: --formats/--seeds filter out {len(dropped)} of {len(selected)} selected runs:")
        print(dropped[["format", "seed", "run_id", "deterministic"]].to_string(index=False))
        if not args.allow_subset:
            print("refusing to analyse a subset of the selection; pass --allow-subset to accept it")
            sys.exit(2)
    runs = selected[keep].reset_index(drop=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    src = f"manifest {args.manifest}" if args.manifest else f"--select {args.select}"
    print(f"RUN SELECTION ({src})")
    print(runs[["format", "seed", "run_id", "deterministic", "ckpt_mtime"]].to_string(index=False))
    if runs.empty:
        sys.exit("no runs selected")
    if runs["run_id"].nunique() > 1 and (runs["run_id"] == "legacy").any():
        print("NOTE: selection mixes legacy and timestamped runs.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dfs = {s: pd.read_parquet(ROOT / "data" / "processed" / f"{s}.parquet") for s in SPLITS}
    real = dfs["test_real"]
    y_real = real["label"].to_numpy()
    lad = pd.read_csv(LADDER, dtype={"run_id": str})
    if "run_id" not in lad.columns:
        lad["run_id"] = "legacy"

    probs_by, thr_by, rows, hn_rows, rates = {}, {}, [], [], {}
    all_ok = True
    print("\nREPRODUCTION CHECK vs reports/ladder_results.csv (same model, format, run_id)")
    for _, run in runs.iterrows():
        fmt, seed, rid = run["format"], int(run["seed"]), run["run_id"]
        probs, thr, epoch = load_probs(run, dfs, device)
        key = (fmt, seed)
        probs_by[key], thr_by[key] = probs, thr
        res = evaluate_all_splits(model_label(seed), fmt, probs, dfs, thr, eval_splits=SPLITS,
                                  save_to_csv=False, run_id=rid)
        bad = check_against_ladder(lad, res, fmt, seed, rid)
        all_ok &= not bad
        print(f"  {run_name(fmt, seed, rid):<44} " + ("OK" if not bad else "MISMATCH: " + "; ".join(bad)))

        g = {s: res[res["split"] == s].iloc[0] for s in SPLITS}
        thr_post = select_threshold_max_fpr(y_real, probs["test_real"], max_fpr=0.01)
        pred_post = probs["test_real"] >= thr_post
        rows.append({
            "format": fmt, "seed": seed, "run_id": rid, "epoch": epoch, "threshold": thr,
            "real_macro": g["test_real"]["real_macro_recall"], "real_ci_low": g["test_real"]["real_ci_low"],
            "real_ci_high": g["test_real"]["real_ci_high"], "real_recall": g["test_real"]["recall"],
            "real_auc": g["test_real"]["auc"], "real_fpr": g["test_real"]["fpr"],
            "tmpl_recall": g["test_template"]["recall"], "tmpl_fpr": g["test_template"]["fpr"],
            "ood_recall": g["test_ood"]["recall"], "ood_auc": g["test_ood"]["auc"], "ood_fpr": g["test_ood"]["fpr"],
            "hn_to_fpr_tmpl": g["test_template"]["hn_test_only_fpr"], "hn_to_fpr_real": g["test_real"]["hn_test_only_fpr"],
            "hn_to_fpr_ood": g["test_ood"]["hn_test_only_fpr"],
            "delta_vs_tfidf": g["test_real"]["real_delta_mean"], "delta_ci_low": g["test_real"]["real_delta_ci_low"],
            "posthoc_real_recall@fpr1": float(pred_post[y_real == 1].mean()),
            "posthoc_real_macro@fpr1": float(sentence_rates(real, probs["test_real"], thr_post).mean()),
            "posthoc_thr": thr_post, "posthoc_real_fpr": float(pred_post[y_real == 0].mean()),
        })
        rates[key] = sentence_rates(real, probs["test_real"], thr)

        for s in SPLITS:
            df = dfs[s].assign(pred=probs[s] >= thr)
            neg = df[df["label"] == 0]
            is_hn = neg["hn_type"].notna() & (neg["hn_type"] != "none")
            for t, gg in list(neg[is_hn].groupby("hn_type")) + [("(plain benign)", neg[~is_hn])]:
                hn_rows.append({"run": f"{fmt}/{seed}", "split": s, "hn_type": t,
                                "cell": f"{gg['pred'].mean():.4f} ({int(gg['pred'].sum())}/{len(gg)})"})

    per = pd.DataFrame(rows)
    print("\nPER RUN (threshold from each run's checkpoint, chosen on val_template)")
    print(per[["format", "seed", "run_id", "epoch", "threshold", "real_macro", "real_ci_low", "real_ci_high",
               "real_recall", "real_auc", "real_fpr", "tmpl_recall", "tmpl_fpr", "ood_recall", "ood_auc",
               "ood_fpr"]].round(4).to_string(index=False))
    print("\nPER RUN: hn_test_only_fpr per split, delta vs Step 1 TF-IDF on test_real")
    print(per[["format", "seed", "run_id", "hn_to_fpr_tmpl", "hn_to_fpr_real", "hn_to_fpr_ood",
               "delta_vs_tfidf", "delta_ci_low"]].round(4).to_string(index=False))
    print("\nPER RUN: SUPPLEMENTARY, POST-HOC (threshold chosen on test_real's own labels for FPR <= 1%; "
          "NOT used to select anything)")
    print(per[["format", "seed", "run_id", "posthoc_thr", "posthoc_real_fpr", "posthoc_real_recall@fpr1",
               "posthoc_real_macro@fpr1"]].round(4).to_string(index=False))

    metrics = [("test_real macro recall", "real_macro"), ("test_real row recall", "real_recall"),
               ("test_real AUC", "real_auc"), ("test_template recall", "tmpl_recall"),
               ("test_template FPR", "tmpl_fpr"), ("hn_test_only_fpr test_template", "hn_to_fpr_tmpl"),
               ("hn_test_only_fpr test_real", "hn_to_fpr_real"), ("hn_test_only_fpr test_ood", "hn_to_fpr_ood"),
               ("test_ood recall", "ood_recall"), ("test_ood AUC", "ood_auc"),
               ("delta vs TF-IDF", "delta_vs_tfidf"), ("delta vs TF-IDF CI lower", "delta_ci_low"),
               ("[POST-HOC] test_real recall@FPR1% (own thr)", "posthoc_real_recall@fpr1")]
    print("\nPER FORMAT ACROSS SEEDS: mean ± sample sd (ddof=1) [min, max]")
    for fmt in [f for f in args.formats if f in set(per["format"])]:
        g = per[per["format"] == fmt]
        print(f"\n== {fmt}: seeds {g['seed'].tolist()} run_ids {g['run_id'].tolist()}")
        for label, col in metrics:
            print(f"   {label:<45} {ms(g[col].astype(float))}")

    ref = args.formats[0]
    print(f"\nPAIRED BOOTSTRAP over distinct real sentences: {ref} minus X "
          f"(normalize_payload; {BOOT} resamples; rng seed {BOOT_SEED}; each run at its own val_template threshold)")
    pair_rows = []
    for other in args.formats[1:]:
        common = sorted(s for (f, s) in probs_by if f == ref and (other, s) in probs_by)
        if not common:
            print(f"  {ref} - {other}: no seed with both formats")
            continue
        for s in common:
            dm, dl, dh = compute_paired_real_bootstrap(real, probs_by[(ref, s)]["test_real"], thr_by[(ref, s)],
                                                       probs_by[(other, s)]["test_real"], thr_by[(other, s)])
            # self-check: the local per-sentence code must reproduce eval_utils exactly
            d_local = (rates[(ref, s)] - rates[(other, s)]).to_numpy()
            assert np.allclose(boot_mean_ci(d_local), (dm, dl, dh)), "local bootstrap disagrees with eval_utils"
            pair_rows.append({"pair": f"{ref} - {other}", "seed": s, "delta": dm, "ci_low": dl, "ci_high": dh})
            print(f"  {ref} - {other:<16} seed {s:<5} {dm:+.4f} [{dl:+.4f}, {dh:+.4f}]  "
                  f"lower>0: {'YES' if dl > 0 else 'no'}  upper<0: {'YES' if dh < 0 else 'no'}")
        pr = pd.DataFrame([r for r in pair_rows if r["pair"] == f"{ref} - {other}"])
        print(f"  {ref} - {other:<16} across {len(pr)} seed(s): delta {ms(pr['delta'])}")
        print(f"  {'':<20} worst-case lower bound {pr['ci_low'].min():+.4f}; lower>0 in {int((pr['ci_low'] > 0).sum())}/{len(pr)}; "
              f"upper<0 in {int((pr['ci_high'] < 0).sum())}/{len(pr)}")
        avg_ref = pd.concat([rates[(ref, s)] for s in common], axis=1).mean(axis=1)
        avg_oth = pd.concat([rates[(other, s)] for s in common], axis=1).mean(axis=1)
        dm, dl, dh = boot_mean_ci((avg_ref - avg_oth).to_numpy())
        print(f"  {ref} - {other:<16} SEED-AVERAGED over seeds {common}: {dm:+.4f} [{dl:+.4f}, {dh:+.4f}]  "
              f"lower>0: {'YES' if dl > 0 else 'no'}  upper<0: {'YES' if dh < 0 else 'no'}\n")

    print("HARD-NEGATIVE FPR per hn_type (label 0 rows), FP/N, per run")
    hn = pd.DataFrame(hn_rows).pivot_table(index=["split", "hn_type"], columns="run", values="cell", aggfunc="first")
    print(hn[[f"{f}/{s}" for f, s in probs_by]].to_string())

    # per-sentence table
    tab = pd.concat({f"{f}/{s}": r for (f, s), r in rates.items()}, axis=1)
    tag = args.manifest.stem if args.manifest else args.select
    out_csv = OUT / f"real_sentences_{tag}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_csv)
    print("\nnever detected (rate 0) per run: " + ", ".join(f"{c}={int((tab[c] == 0).sum())}" for c in tab.columns))
    print(f"per-sentence detection rates written to {out_csv.relative_to(ROOT)}")
    if not all_ok:
        print("\nWARNING: reproduction check failed for at least one run; do not use the comparison for that run "
              "until the mismatch is explained.")
        sys.exit(2)


if __name__ == "__main__":
    main()
