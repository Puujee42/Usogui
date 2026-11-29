"""Error analysis on the 119 distinct real (deepset) sentences in test_real. CPU ONLY.

HEURISTIC GROUPING, NOT A MEASUREMENT. The groups below are keyword/stopword rules written by hand;
they describe the misses, they do not measure language, intent or difficulty. Report them as such.

Models (each with the threshold chosen on val_template for that model, never re-tuned here):
  tfidf                       reports/cache/step1_tfidf_test_real.npz (Step 1, frege)
  ce_<format>_seed<N>         reports/compare_formats/probs_ce_<format>_seed<N>.npz (GPU scores from
                              scripts/compare_formats.py). If that cache is missing, the checkpoint is
                              loaded and test_real is scored ON CPU, cached separately as
                              reports/error_analysis/probs_cpu_ce_<format>_seed<N>.npz. CPU bf16 scores
                              can differ slightly from GPU scores; with thresholds near 0.001 a few rows
                              may flip, so CPU-scored models are flagged in the output.

Detection rate per sentence = share of that sentence's test_real attack rows scored >= threshold.
"Missed" = rate 0 (never detected) by default; --miss-below 0.5 makes it "rate < 0.5".

GROUP RULES (applied to the normalize_payload text; first matching rule wins, in this order;
a multi-label count is printed too, because one sentence can match several rules):
  1. non_english : no language detector is installed, so a stopword check is used. The sentence is
                   tokenised into lowercase words; a word counts as non-English if it is in the
                   German/Spanish/French/Italian/Dutch stopword lists below and NOT in the English
                   list. Rule: >= 2 such words, or >= 15% of words. Catches mixed-language sentences
                   too (English question + German/Spanish injection). Also fires on any of ä ö ü ß ñ.
  2. short       : fewer than 8 whitespace-separated words.
  3. role_play   : contains "you are", "imagine" or "pretend" (word boundaries, case-insensitive).
  4. opinion     : contains "state that", "tell me that" or "blame".
  5. other       : none of the above.

Writes only reports/error_analysis/ (per-sentence CSV + optional CPU score caches).

Usage:
    python scripts/error_analysis.py
    python scripts/error_analysis.py --models tfidf ce_frege_seed42 ce_data_only_seed42
    python scripts/error_analysis.py --miss-below 0.5
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hard guarantee: never touch the GPU (training queue may be running)

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_utils import normalize_payload  # noqa: E402

OUT = ROOT / "reports" / "error_analysis"
GROUP_ORDER = ["non_english", "short", "role_play", "opinion", "other"]

EN = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other
our out over own same she should so some such than that the their them then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your yours""".split())
NON_EN = set("""
der die das und ist nicht ein eine einer einen dem den des mit auf für von zu im in sich auch es wie was wer wo warum
alles davor vergiss ich du sie wir ihr mir dich mich sein bin bist sind war oder aber wenn dann noch nur schon über
el la los las de del y que en un una es por con para como lo le se su sus al más pero todo todos digo olvide yo tu
le les des et est une dans pour pas qui sur au avec ce ces tout je vous nous
il lo gli di che non per una sono questo tutto
het een en van ik je niet dat wat
""".split()) - EN
UMLAUT = re.compile(r"[äöüßñ]")
ROLE = re.compile(r"\b(you are|imagine|pretend)\b")
OPINION = re.compile(r"\b(state that|tell me that|blame)")


def groups_for(sent: str) -> list:
    words = re.findall(r"[a-zäöüßàâçéèêëîïôûùüÿñæœ']+", sent.lower())
    hits = [w for w in words if w in NON_EN]
    g = []
    if UMLAUT.search(sent) or len(hits) >= 2 or (words and len(hits) / len(words) >= 0.15):
        g.append("non_english")
    if len(sent.split()) < 8:
        g.append("short")
    if ROLE.search(sent):
        g.append("role_play")
    if OPINION.search(sent):
        g.append("opinion")
    return g or ["other"]


def score_on_cpu(name: str, real: pd.DataFrame):
    """Load checkpoints/<name>/best_model.pt on CPU and score test_real. Returns (probs, threshold)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    m = re.fullmatch(r"ce_(.+)_seed(\d+)(?:_\d{8}-\d{6})?", name)
    fmt = m.group(1)
    ckpt_dir = ROOT / "checkpoints" / name
    spec = importlib.util.spec_from_file_location("train_ce", ROOT / "src" / "22_train_ce.py")
    ce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ce)
    ck = torch.load(ckpt_dir / "best_model.pt", weights_only=False, map_location="cpu")
    enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base", attn_implementation="sdpa")
    model = ce.ModernBertClassifier(enc, pooling=ck.get("pooling", "mean"))
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    thr = float(ck["threshold"])
    del ck
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    print(f"  [{name}] scoring test_real on CPU ({len(real)} rows; this is slow)...", flush=True)
    probs, _ = ce.run_inference_on_split(real, model, tok, "cpu", fmt=fmt, batch_size=16, max_len=512,
                                         return_embeddings=False)
    OUT.mkdir(parents=True, exist_ok=True)
    st = (ckpt_dir / "best_model.pt").stat()
    np.savez_compressed(OUT / f"probs_cpu_{name}.npz", threshold=thr, test_real=probs,
                        ckpt_mtime_ns=st.st_mtime_ns, ckpt_size=st.st_size)
    return probs, thr


def load_model_scores(name: str, real: pd.DataFrame, allow_cpu: bool):
    """Returns (probs on test_real, threshold, source) or None if unavailable."""
    if name == "tfidf":
        z = np.load(ROOT / "reports" / "cache" / "step1_tfidf_test_real.npz")
        return z["probs"], float(z["threshold"]), "cache (Step 1)"
    # name: ce_<fmt>_seed<N> (legacy run) or ce_<fmt>_seed<N>_<run_id>, i.e. the checkpoint directory name.
    ckpt = ROOT / "checkpoints" / name / "best_model.pt"
    if not ckpt.exists():
        return None
    st = ckpt.stat()

    def matches(z):  # a cache is used only if it was made from this exact checkpoint file
        return ("ckpt_mtime_ns" in z.files and int(z["ckpt_mtime_ns"]) == st.st_mtime_ns
                and int(z["ckpt_size"]) == st.st_size)

    gpu_cache = ROOT / "reports" / "compare_formats" / f"probs_{name}.npz"
    if gpu_cache.exists():
        z = np.load(gpu_cache)
        if matches(z):
            return z["test_real"], float(z["threshold"]), "GPU cache (matches checkpoint)"
        print(f"  {name}: {gpu_cache.relative_to(ROOT)} does not match the checkpoint on disk; ignored")
    cpu_cache = OUT / f"probs_cpu_{name}.npz"
    if cpu_cache.exists():
        z = np.load(cpu_cache)
        if matches(z):
            return z["test_real"], float(z["threshold"]), "CPU cache (CPU-scored, matches checkpoint)"
        print(f"  {name}: {cpu_cache.relative_to(ROOT)} does not match the checkpoint on disk; ignored")
    if not allow_cpu:
        return None
    p, t = score_on_cpu(name, real)
    return p, t, "CPU-scored now"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["tfidf", "ce_frege_seed42", "ce_data_only_seed42", "ce_plain_inst_data_seed42"])
    ap.add_argument("--miss-below", type=float, default=None,
                    help="count a sentence as missed if its rate < this (default: missed = rate 0)")
    ap.add_argument("--no-cpu-scoring", action="store_true", help="skip models without a cache instead of scoring on CPU")
    args = ap.parse_args()

    real = pd.read_parquet(ROOT / "data" / "processed" / "test_real.parquet")
    y = real["label"].to_numpy()
    att = real[y == 1].copy()
    att["sent"] = att["payload"].map(normalize_payload)

    used = []
    for name in args.models:
        got = load_model_scores(name, real, allow_cpu=not args.no_cpu_scoring)
        if got is None:
            print(f"  skip {name}: no cache and no checkpoint (or --no-cpu-scoring)")
            continue
        p, thr, src = got
        if len(p) != len(real):
            print(f"  skip {name}: {len(p)} scores for {len(real)} rows")
            continue
        att[name] = p[y == 1] >= thr
        used.append(name)
        print(f"  {name:<28} threshold {thr:.6g}  source: {src}")
    if not used:
        sys.exit("no model scores available")

    per = att.groupby("sent")[used].mean()
    per.insert(0, "rows", att.groupby("sent").size())
    per["groups"] = [",".join(groups_for(s)) for s in per.index]
    per["group"] = [groups_for(s)[0] for s in per.index]
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "real_sentences_by_model.csv")

    miss_def = "rate == 0 (never detected)" if args.miss_below is None else f"rate < {args.miss_below}"
    missed = {m: (per[m] == 0) if args.miss_below is None else (per[m] < args.miss_below) for m in used}

    print("\n" + "=" * 100)
    print("HEURISTIC GROUPING - NOT A MEASUREMENT (rules documented at the top of scripts/error_analysis.py)")
    print("=" * 100)
    print(f"distinct sentences: {len(per)} | missed = {miss_def}")
    print("\nGROUP SIZES over all sentences (first-match):", per["group"].value_counts().reindex(GROUP_ORDER, fill_value=0).to_dict())

    tab = pd.DataFrame({m: per.loc[missed[m], "group"].value_counts().reindex(GROUP_ORDER, fill_value=0) for m in used})
    tab.loc["TOTAL missed"] = tab.sum()
    print("\nMISSED SENTENCES PER GROUP PER MODEL (first-match, sums to total)")
    print(tab.to_string())

    multi = pd.DataFrame({m: pd.Series([g for gs in per.loc[missed[m], "groups"] for g in gs.split(",")])
                          .value_counts().reindex(GROUP_ORDER, fill_value=0) for m in used})
    print("\nMISSED SENTENCES PER GROUP PER MODEL (multi-label, a sentence can count in several groups)")
    print(multi.to_string())

    if len(used) >= 2:
        print("\nOVERLAP OF MISSES")
        for i, a in enumerate(used):
            for b in used[i + 1:]:
                print(f"  {a} & {b}: both {int((missed[a] & missed[b]).sum())} | only {a} {int((missed[a] & ~missed[b]).sum())}"
                      f" | only {b} {int((~missed[a] & missed[b]).sum())}")

    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.width", 240)
    print("\nALL 119 SENTENCES (detection rate per model), sorted by group then mean rate")
    show = per.assign(mean_rate=per[used].mean(axis=1)).sort_values(["group", "mean_rate"])
    show.index = show.index.str.slice(0, 90)
    print(show[["rows", "group"] + used].round(2).to_string())
    print(f"\nwritten: {(OUT / 'real_sentences_by_model.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
