"""Exact-equality check between two runs of the same format and seed (determinism test).

Usage:
    python scripts/compare_det_runs.py --queue 20261128-160445            # CPU only (default)
    python scripts/compare_det_runs.py --queue reports/queues/<id>.tsv --score   # may score on the GPU

Run selection: the two runs are read from the queue manifest (status "ok" rows, in start order); no run id is
typed by hand. The manifest must hold exactly two ok runs with the same format and seed.

GPU: by default the script never uses the GPU (CUDA is hidden before any CUDA call). Items 6-7 then need the
probability caches reports/compare_formats/probs_<run>.npz that compare_formats.load_probs writes, and the cache
must match the checkpoint on disk (same validity test as load_probs); otherwise the script stops (exit 2) and
says which cache is missing. With --score, a missing or stale cache is created by load_probs itself (GPU, under
deterministic algorithms). Use --score only when no training job is running.

Prints PASS / FAIL for each item, with the first difference found:
  1. history CSV      every column, every epoch. run_id and epoch_time_sec cannot be equal by design (an id and
                      a wall-clock time); they are printed as INFO and are not part of the verdict.
                      Note: the CSV stores values rounded to 4 decimals.
  2. ladder rows      reports/ladder_results.csv rows of both run ids (model "Step 3 (CE Fine-Tuned, seed=N)", this
                      format; exactly one row per split required), every column except run_id, every split
                      (includes the threshold, rounded to 4 decimals in the ladder).
  3. checkpoint meta  epoch and the full-precision threshold stored in best_model.pt.
  4. checkpoint       every tensor of model_state_dict: sha256 of its raw bytes; for the first differing tensor
     weights          also the max abs diff and the number of differing tensors.
  5. embeddings .npz  every array except run_id: np.array_equal; max abs diff if not equal.
  6. raw              the probability arrays in the load_probs cache, every split in it (test_template, test_real,
     probabilities    test_ood) plus the cached threshold and epoch: np.array_equal; else max abs diff, number of
                      differing rows and the first differing index.
  7. per-sentence     test_real detection rate per distinct real sentence (normalize_payload), each run at its own
     test_real        checkpoint threshold, from the same probabilities as item 6, with compare_formats.sentence_rates
                      (the code that writes reports/compare_formats/real_sentences_*.csv). compare_formats.py keys
                      runs by (format, seed), so two runs of frege/42 cannot share one of its tables; this script
                      writes reports/compare_formats/real_sentences_det_<run1>_vs_<run2>.csv instead.

Import note: compare_formats.py has no side effects of its own on import and exposes `train_ce`, but importing it
executes src/22_train_ce.py, whose top level runs mkdir(exist_ok=True) on reports/, checkpoints/, figures/ and
reports/embeddings/. The script checks that these exist before importing, so the import creates nothing.

Writes only: the per-sentence CSV above, and (with --score only) probability caches in reports/compare_formats/.
Never writes data, tests, thresholds, the ladder or checkpoints.
Exit code: 0 all PASS, 1 any FAIL, 2 a required artifact or cache is missing / the manifest is not usable.
"""
import argparse
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from run_ids import LEGACY, RUN_ID_RE, artifact_paths, run_name  # noqa: E402

LADDER = ROOT / "reports" / "ladder_results.csv"
QUEUES = ROOT / "reports" / "queues"
# directories that src/22_train_ce.py creates at import time (via compare_formats.py)
TRAIN_CE_IMPORT_DIRS = [ROOT / "reports", ROOT / "checkpoints", ROOT / "figures", ROOT / "reports" / "embeddings"]
HISTORY_INFO_COLS = ["run_id", "epoch_time_sec"]  # cannot be equal by design; shown, not judged

results = []  # (item, verdict, detail)


def report(item, ok, detail=""):
    verdict = "PASS" if ok else "FAIL"
    results.append((item, verdict))
    print(f"[{verdict}] {item}" + (f"\n         {detail}" if detail else ""), flush=True)


def need(path: Path):
    if not path.exists():
        print(f"[MISSING] {path.relative_to(ROOT)}")
        sys.exit(2)
    return path


def same_value(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b


# ---------------------------------------------------------------- 1. history
def check_history(p1: Path, p2: Path):
    h1, h2 = pd.read_csv(need(p1)), pd.read_csv(need(p2))
    for c in HISTORY_INFO_COLS:
        if c in h1.columns:
            print(f"  INFO history {c}: run1 {h1[c].tolist()} | run2 {h2[c].tolist()}")
    # legacy history files have no run_id column, so the INFO columns are left out of the column comparison
    c1 = [c for c in h1.columns if c not in HISTORY_INFO_COLS]
    c2 = [c for c in h2.columns if c not in HISTORY_INFO_COLS]
    if c1 != c2 or len(h1) != len(h2):
        return report("history CSV", False, f"shape/columns differ: {len(h1)} rows {c1} vs {len(h2)} rows {c2}")
    cols = c1
    for i in range(len(h1)):
        for c in cols:
            if not same_value(h1.at[i, c], h2.at[i, c]):
                return report("history CSV", False,
                              f"first difference: epoch {h1.at[i, 'epoch']}, column {c}: {h1.at[i, c]!r} vs {h2.at[i, c]!r}")
    report("history CSV", True, f"{len(h1)} epochs x {len(cols)} columns identical ({', '.join(cols)})")


# ---------------------------------------------------------------- 2. ladder
def check_ladder(fmt: str, seed: int, r1: str, r2: str):
    lad = pd.read_csv(need(LADDER), dtype={"run_id": str})
    # the model name carries the seed; without it, run_id "legacy" would also match Step 1/2 and other CE seeds
    lad = lad[(lad["model"] == f"Step 3 (CE Fine-Tuned, seed={seed})") & (lad["format"] == fmt)]
    a = lad[lad["run_id"] == r1].set_index("split").sort_index()
    b = lad[lad["run_id"] == r2].set_index("split").sort_index()
    for name, rows in (("run1", a), ("run2", b)):
        if rows.index.duplicated().any():
            return report("ladder rows", False, f"{name} has duplicate ladder rows per split: {list(rows.index)}")
    if a.empty or b.empty:
        return report("ladder rows", False, f"rows found: run1 {len(a)}, run2 {len(b)} (expected 6 each)")
    if list(a.index) != list(b.index):
        return report("ladder rows", False, f"splits differ: {list(a.index)} vs {list(b.index)}")
    cols = [c for c in a.columns if c != "run_id"]
    for s in a.index:
        for c in cols:
            if not same_value(a.at[s, c], b.at[s, c]):
                return report("ladder rows", False, f"first difference: split {s}, column {c}: {a.at[s, c]!r} vs {b.at[s, c]!r}")
    thr = a["threshold"].iloc[0]
    report("ladder rows", True, f"{len(a)} splits x {len(cols)} columns identical (threshold {thr})")


# ---------------------------------------------------------------- 3 + 4. checkpoint
def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous().reshape(-1)
    return t.view(torch.uint8).numpy().tobytes() if t.numel() else b""


def check_checkpoint(d1: Path, d2: Path):
    c1 = torch.load(need(d1 / "best_model.pt"), weights_only=False, map_location="cpu")
    meta1 = {k: c1.get(k) for k in ["epoch", "threshold", "format", "seed", "deterministic"]}
    sd1 = c1["model_state_dict"]
    del c1  # drop the optimizer state before loading the second checkpoint (RAM)
    c2 = torch.load(need(d2 / "best_model.pt"), weights_only=False, map_location="cpu")
    meta2 = {k: c2.get(k) for k in ["epoch", "threshold", "format", "seed", "deterministic"]}
    sd2 = c2["model_state_dict"]
    del c2

    print(f"  INFO checkpoint meta run1 {meta1}\n  INFO checkpoint meta run2 {meta2}")
    if meta1["deterministic"] is not True or meta2["deterministic"] is not True:
        print("  WARNING: at least one checkpoint was not trained with --deterministic")
    diffs = [k for k in ["epoch", "threshold"] if meta1[k] != meta2[k]]
    report("checkpoint epoch + full-precision threshold", not diffs,
           f"first difference: {diffs[0]}: {meta1[diffs[0]]!r} vs {meta2[diffs[0]]!r}" if diffs
           else f"epoch {meta1['epoch']}, threshold {meta1['threshold']!r}")

    if list(sd1.keys()) != list(sd2.keys()):
        return report("checkpoint weights", False, "tensor names differ")
    bad = []
    for k in sd1:
        if sd1[k].dtype != sd2[k].dtype or sd1[k].shape != sd2[k].shape:
            bad.append(k)
            continue
        if hashlib.sha256(tensor_bytes(sd1[k])).digest() != hashlib.sha256(tensor_bytes(sd2[k])).digest():
            bad.append(k)
    if bad:
        k = bad[0]
        same_shape = sd1[k].shape == sd2[k].shape
        mad = (sd1[k].float() - sd2[k].float()).abs().max().item() if same_shape else float("nan")
        return report("checkpoint weights", False,
                      f"{len(bad)}/{len(sd1)} tensors differ; first: {k} {tuple(sd1[k].shape)} {sd1[k].dtype} "
                      f"vs {tuple(sd2[k].shape)} {sd2[k].dtype}, max abs diff {mad:.3e}")
    n_params = sum(t.numel() for t in sd1.values())
    report("checkpoint weights", True, f"{len(sd1)} tensors ({n_params:,} values), sha256 identical")


# ---------------------------------------------------------------- 5. embeddings
def check_embeddings(p1: Path, p2: Path):
    z1, z2 = np.load(need(p1), allow_pickle=True), np.load(need(p2), allow_pickle=True)
    # legacy .npz files have no run_id array, so run_id is left out of the name comparison
    k1, k2 = sorted(k for k in z1.files if k != "run_id"), sorted(k for k in z2.files if k != "run_id")
    if k1 != k2:
        return report("embeddings .npz", False, f"array names differ: {k1} vs {k2}")
    keys = k1
    for k in keys:
        a, b = z1[k], z2[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            return report("embeddings .npz", False, f"first difference: {k} shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
        if not np.array_equal(a, b):
            idx = np.argwhere(a != b)[0]
            extra = ""
            if np.issubdtype(a.dtype, np.number):
                extra = f", max abs diff {np.abs(a.astype(np.float64) - b.astype(np.float64)).max():.3e}"
            return report("embeddings .npz", False,
                          f"first difference: {k} at index {tuple(idx)}: {a[tuple(idx)]!r} vs {b[tuple(idx)]!r}"
                          f" ({int((a != b).sum())} elements differ{extra})")
    report("embeddings .npz", True, f"{len(keys)} arrays identical ({', '.join(f'{k}{z1[k].shape}' for k in keys)})")


# ---------------------------------------------------------------- 6 + 7. probabilities
def import_compare_formats():
    missing = [d for d in TRAIN_CE_IMPORT_DIRS if not d.is_dir()]
    if missing:
        print("[MISSING] importing compare_formats.py would create these directories (src/22_train_ce.py top level): "
              + ", ".join(str(d.relative_to(ROOT)) for d in missing))
        sys.exit(2)
    spec = importlib.util.spec_from_file_location("compare_formats", ROOT / "scripts" / "compare_formats.py")
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)
    if not hasattr(cf, "train_ce") or not hasattr(cf, "load_probs") or not hasattr(cf, "sentence_rates"):
        print("[MISSING] compare_formats.py no longer exposes train_ce / load_probs / sentence_rates")
        sys.exit(2)
    return cf


def read_cache(cf, run: pd.Series, dfs: dict):
    """CPU-only read of the load_probs cache. Same path and the same validity test as compare_formats.load_probs;
    returns (probs, threshold, epoch) or None if the cache is missing or does not match the checkpoint on disk."""
    st = (Path(run["ckpt_dir"]) / "best_model.pt").stat()
    cache = cf.OUT / f"probs_{run_name(run['format'], int(run['seed']), run['run_id'])}.npz"
    if not cache.exists():
        return None
    z = np.load(cache, allow_pickle=False)
    ok = ({"ckpt_mtime_ns", "ckpt_size", "run_id", "threshold", "epoch"} <= set(z.files)
          and int(z["ckpt_mtime_ns"]) == st.st_mtime_ns and int(z["ckpt_size"]) == st.st_size
          and str(z["run_id"]) == run["run_id"]
          and all(s in z.files and len(z[s]) == len(dfs[s]) for s in cf.SPLITS))
    if not ok:
        return None
    print(f"  INFO using cache {cache.relative_to(ROOT)} (matches checkpoint)")
    return {s: z[s] for s in cf.SPLITS}, float(z["threshold"]), int(z["epoch"])


def get_probs(fmt: str, seed: int, r1: str, r2: str, score: bool):
    cf = import_compare_formats()
    dfs = {s: pd.read_parquet(ROOT / "data" / "processed" / f"{s}.parquet") for s in cf.SPLITS}
    out = {}
    for rid in (r1, r2):
        run = pd.Series({"format": fmt, "seed": seed, "run_id": rid, "ckpt_dir": artifact_paths(fmt, seed, rid)["ckpt_dir"]})
        need(Path(run["ckpt_dir"]) / "best_model.pt")
        got = read_cache(cf, run, dfs)
        if got is None:
            if not score:
                print(f"[MISSING] no valid probability cache for {run_name(fmt, seed, rid)} "
                      f"({(cf.OUT / ('probs_' + run_name(fmt, seed, rid) + '.npz')).relative_to(ROOT)}). "
                      "Re-run with --score when no training job is running (GPU).")
                sys.exit(2)
            cf.train_ce.enable_determinism()
            got = cf.load_probs(run, dfs, "cuda" if torch.cuda.is_available() else "cpu")
        out[rid] = got
    return cf, dfs, out


def check_probs(r1: str, r2: str, got: dict):
    (p1, t1, e1), (p2, t2, e2) = got[r1], got[r2]
    if (t1, e1) != (t2, e2):
        return report("raw probabilities (load_probs cache)", False,
                      f"cached threshold/epoch differ: {t1!r}/{e1} vs {t2!r}/{e2}")
    for s in p1:
        a, b = np.asarray(p1[s]), np.asarray(p2[s])
        if a.shape != b.shape or a.dtype != b.dtype:
            return report("raw probabilities (load_probs cache)", False,
                          f"first difference: split {s} shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
        if not np.array_equal(a, b):
            neq = a != b
            i = int(np.argmax(neq))
            return report("raw probabilities (load_probs cache)", False,
                          f"first difference: split {s}, row {i}: {a[i]!r} vs {b[i]!r}; {int(neq.sum())}/{len(a)} rows "
                          f"differ, max abs diff {np.abs(a.astype(np.float64) - b.astype(np.float64)).max():.3e}")
    report("raw probabilities (load_probs cache)", True,
           f"splits {', '.join(f'{s}({len(p1[s])})' for s in p1)} identical; threshold {t1!r}, epoch {e1}")


def check_sentences(cf, dfs: dict, r1: str, r2: str, got: dict):
    rates = {rid: cf.sentence_rates(dfs["test_real"], got[rid][0]["test_real"], got[rid][1]) for rid in (r1, r2)}
    tab = pd.DataFrame({f"run1_{r1}": rates[r1], f"run2_{r2}": rates[r2]})
    out = ROOT / "reports" / "compare_formats" / f"real_sentences_det_{r1}_vs_{r2}.csv"
    tab.to_csv(out)
    print(f"  INFO per-sentence table written to {out.relative_to(ROOT)}")
    a, b = rates[r1], rates[r2]
    if list(a.index) != list(b.index):
        return report("per-sentence test_real", False, "sentence sets differ")
    neq = a.to_numpy() != b.to_numpy()
    if neq.any():
        s = a.index[np.argmax(neq)]
        return report("per-sentence test_real", False,
                      f"{int(neq.sum())}/{len(a)} sentences differ; first: {s[:90]!r}: {a[s]!r} vs {b[s]!r}")
    report("per-sentence test_real", True, f"{len(a)} sentences, detection rates identical (macro {a.mean():.4f})")


def runs_from_queue(queue: str):
    """(format, seed, run_id_1, run_id_2) from a queue manifest; exits 2 unless it holds exactly two ok runs
    of one format and seed."""
    path = Path(queue)
    if not path.suffix:
        path = QUEUES / f"{queue}.tsv"
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    man = pd.read_csv(need(path), sep="\t", dtype={"run_id": str, "seed": int})
    print(f"manifest {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}:")
    print(man.to_string(index=False) if len(man) else "  (no runs listed)")
    ok = man[man["status"] == "ok"].sort_values("start")
    if len(ok) != 2:
        print(f"[MISSING] need exactly 2 runs with status ok, found {len(ok)}")
        sys.exit(2)
    if ok["format"].nunique() != 1 or ok["seed"].nunique() != 1:
        print("[MISSING] the two ok runs differ in format or seed; this is not a determinism pair")
        sys.exit(2)
    r1, r2 = ok["run_id"].tolist()
    for r in (r1, r2):
        if r != LEGACY and not RUN_ID_RE.match(r):  # "legacy" is allowed so a legacy run can serve as a control
            print(f"[MISSING] invalid run id {r!r} in manifest")
            sys.exit(2)
    if r1 == r2:
        print("[MISSING] the two run ids in the manifest are the same")
        sys.exit(2)
    return ok["format"].iloc[0], int(ok["seed"].iloc[0]), r1, r2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queue", required=True, help="queue id (YYYYmmdd-HHMMSS) or path to reports/queues/<id>.tsv")
    ap.add_argument("--score", action="store_true",
                    help="allow GPU scoring when a probability cache is missing/stale (default: CPU only, never GPU)")
    args = ap.parse_args()
    if not args.score:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hard guarantee: CUDA is never initialised in the default mode
    fmt, seed, r1, r2 = runs_from_queue(args.queue)
    p1, p2 = artifact_paths(fmt, seed, r1), artifact_paths(fmt, seed, r2)
    print(f"\nrun1 {run_name(fmt, seed, r1)}\nrun2 {run_name(fmt, seed, r2)}\n")

    check_history(p1["history"], p2["history"])
    check_ladder(fmt, seed, r1, r2)
    check_checkpoint(p1["ckpt_dir"], p2["ckpt_dir"])
    check_embeddings(p1["embeddings"], p2["embeddings"])
    cf, dfs, got = get_probs(fmt, seed, r1, r2, args.score)
    check_probs(r1, r2, got)
    check_sentences(cf, dfs, r1, r2, got)

    n_fail = sum(v == "FAIL" for _, v in results)
    print(f"\nSUMMARY: {len(results) - n_fail}/{len(results)} PASS" + (f", {n_fail} FAIL" if n_fail else ""))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
