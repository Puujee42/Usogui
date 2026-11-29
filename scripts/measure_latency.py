"""Single clean latency measurement for the detector (batch 1, inference only).

Replaces the ad-hoc `python -c` benchmarks of 2026-11-19 (fish history 13:37, 22:13, 22:14), which
used 5-10 warmup runs, 50-100 timed runs, random token ids, a fixed 192 -> 407 -> 512 order and no
record of clocks, so length was confounded with GPU/CPU clock ramp-up.

What it measures, per (mode, length), separately:
  wall_ms    time.perf_counter() around model(...) + torch.cuda.synchronize()      (what a caller waits)
  stream_ms  CUDA events recorded before/after the call on the current stream      (GPU stream span,
             includes GPU idle gaps while the CPU is still launching kernels)
  kernel_ms  sum of CUDA kernel self-times from torch.profiler over a subset of runs (pure GPU compute)
Defaults: 50 warmup runs per (mode, length) AFTER compilation, >= 200 timed runs, 3 repeats with
the length order shuffled each repeat (seeded), real test_real texts tokenized to exactly L tokens.

It records the environment it ran under, before and after every block: GPU P-state, power draw,
power limit (current / default / enforced), SM and memory clocks, temperature, throttle reasons,
AC adapter state, CPU governor and RAPL package power limit. A result is labelled "stock" only if
the enforced GPU power limit equals the default limit; otherwise "capped". Never report a capped
number as stock (CLAUDE.md section 6).

Safety: refuses to start if another process is using the GPU (e.g. the training queue), unless
--allow-busy is given (a busy GPU makes the numbers meaningless anyway).

Writes only reports/latency/<timestamp>_<label>.json and .csv.

Usage:
    python scripts/measure_latency.py --label charger150w
    python scripts/measure_latency.py --mode eager compile --lengths 192 407 512 --runs 300
    python scripts/measure_latency.py --checkpoint checkpoints/ce_frege_seed42   # fine-tuned classifier
"""
import argparse
import datetime as dt
import importlib.util
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_utils import format_input  # noqa: E402

GPU_FIELDS = [
    "pstate", "power.draw", "power.limit", "power.default_limit", "enforced.power.limit",
    "clocks.sm", "clocks.mem", "clocks.max.sm", "temperature.gpu", "clocks_throttle_reasons.active",
]


def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({type(e).__name__})"


def read(path):
    try:
        return Path(path).read_text().strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def environment():
    gpu = sh(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader"])
    vals = [v.strip() for v in gpu.split(",")] if "unavailable" not in gpu else [gpu] * len(GPU_FIELDS)
    env = dict(zip(GPU_FIELDS, vals))
    ac = sorted(Path("/sys/class/power_supply").glob("A*/online"))
    env["ac_online"] = read(ac[0]) if ac else "unavailable"
    env["cpu_governor"] = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    env["cpu_rapl_limit_uw"] = read("/sys/class/powercap/intel-rapl/intel-rapl:0/constraint_0_power_limit_uw")
    env["time"] = dt.datetime.now().isoformat(timespec="seconds")
    return env


def power_label(env):
    def watts(s):
        try:
            return float(str(s).split()[0])
        except (ValueError, IndexError):
            return None
    enf, dflt = watts(env.get("enforced.power.limit")), watts(env.get("power.default_limit"))
    if enf is None or dflt is None:
        return "unknown"
    return "stock" if abs(enf - dflt) < 0.5 else f"capped ({enf:g} W of {dflt:g} W default)"


def gpu_busy():
    out = sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    return [line for line in out.splitlines() if line.strip() and "python" in line.lower()]


def real_inputs(tokenizer, lengths, fmt):
    """For each L: a real test_real row whose token length is >= L (shortest such), truncated to exactly L."""
    df = pd.read_parquet(ROOT / "data" / "processed" / "test_real.parquet")
    texts = format_input(df, fmt=fmt).tolist()
    enc = tokenizer(texts, truncation=True, max_length=max(lengths))["input_ids"]
    lens = np.array([len(x) for x in enc])
    out = {}
    for L in lengths:
        ok = np.where(lens >= L)[0]
        i = int(ok[np.argmin(lens[ok])]) if len(ok) else int(np.argmax(lens))
        ids = enc[i][:L]
        out[L] = (torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long), len(ids))
    return out


def build_model(checkpoint, device):
    from transformers import AutoModel, AutoTokenizer
    enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base", attn_implementation="sdpa")
    if checkpoint is None:
        tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
        model = enc
        what = "ModernBERT-base encoder (no head)"
    else:
        spec = importlib.util.spec_from_file_location("train_ce", ROOT / "src" / "22_train_ce.py")
        ce = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ce)
        ck = torch.load(Path(checkpoint) / "best_model.pt", weights_only=False, map_location="cpu")
        model = ce.ModernBertClassifier(enc, pooling=ck.get("pooling", "mean"))
        model.load_state_dict(ck["model_state_dict"])
        tok = AutoTokenizer.from_pretrained(checkpoint)
        what = f"ModernBertClassifier from {checkpoint} (epoch {ck.get('epoch')})"
        del ck
    return model.to(device).eval(), tok, what


def call(model, ids, mask):
    return model(input_ids=ids, attention_mask=mask) if not hasattr(model, "classifier") else model(ids, mask)


def time_block(fn, warmup, runs, profile_runs):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    wall, stream = [], []
    for _ in range(runs):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1000)
        stream.append(s.elapsed_time(e))
    kernel = None
    if profile_runs > 0:
        try:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(profile_runs):
                    fn()
                torch.cuda.synchronize()
            total_us = sum(getattr(k, "self_device_time_total", getattr(k, "self_cuda_time_total", 0))
                           for k in prof.key_averages())
            kernel = total_us / 1000 / profile_runs
        except Exception as ex:  # noqa: BLE001
            print(f"    profiler unavailable: {ex}")
    return np.array(wall), np.array(stream), kernel


def stats(a):
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean()), "min": float(a.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[192, 407, 512])
    ap.add_argument("--mode", nargs="+", choices=["eager", "compile"], default=["eager", "compile"])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--profile-runs", type=int, default=20, help="runs under torch.profiler for kernel_ms (0 = skip)")
    ap.add_argument("--checkpoint", default=None, help="checkpoints/ce_<fmt>_seed<N> to time the fine-tuned classifier")
    ap.add_argument("--format", default="frege")
    ap.add_argument("--precision", choices=["autocast", "bf16"], default="autocast",
                    help="autocast = fp32 weights + bf16 autocast (as 22_train_ce.py inference); bf16 = bf16 weights")
    ap.add_argument("--label", default="run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-busy", action="store_true")
    args = ap.parse_args()

    if args.warmup < 50 or args.runs < 200:
        sys.exit("refusing: the protocol requires --warmup >= 50 and --runs >= 200")
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    busy = gpu_busy()
    if busy and not args.allow_busy:
        sys.exit(f"refusing: GPU in use by {busy}. Wait for the training queue to finish (or --allow-busy).")

    device = "cuda"
    model, tok, what = build_model(args.checkpoint, device)
    if args.precision == "bf16":
        model = model.to(torch.bfloat16)
    inputs = {L: (i.to(device), m.to(device), n) for L, (i, m, n) in real_inputs(tok, args.lengths, args.format).items()}

    meta = {"label": args.label, "model": what, "precision": args.precision, "batch_size": 1,
            "warmup": args.warmup, "runs": args.runs, "repeats": args.repeats, "profile_runs": args.profile_runs,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "env_start": environment()}
    meta["power_state"] = power_label(meta["env_start"])
    print(f"model: {what} | precision {args.precision} | GPU power: {meta['power_state']}")
    print(f"env: {meta['env_start']}")

    rows, rng = [], random.Random(args.seed)
    for mode in args.mode:
        m = torch.compile(model, dynamic=False) if mode == "compile" else model
        for rep in range(1, args.repeats + 1):
            order = list(args.lengths)
            rng.shuffle(order)
            for L in order:
                ids, mask, n_tok = inputs[L]

                def fn():
                    with torch.inference_mode():
                        if args.precision == "autocast":
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                return call(m, ids, mask)
                        return call(m, ids, mask)

                if mode == "compile":
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    compile_s = time.perf_counter() - t0  # first call compiles this shape (cached after rep 1)
                else:
                    compile_s = None
                env_before = environment()
                wall, stream, kernel = time_block(fn, args.warmup, args.runs, args.profile_runs)
                env_after = environment()
                r = {"mode": mode, "repeat": rep, "length": L, "tokens": n_tok, "first_call_s": compile_s,
                     **{f"wall_{k}": v for k, v in stats(wall).items()},
                     **{f"stream_{k}": v for k, v in stats(stream).items()},
                     "kernel_mean": kernel,
                     "pstate_before": env_before.get("pstate"), "pstate_after": env_after.get("pstate"),
                     "sm_clock_before": env_before.get("clocks.sm"), "sm_clock_after": env_after.get("clocks.sm"),
                     "power_draw_after": env_after.get("power.draw"),
                     "throttle_after": env_after.get("clocks_throttle_reasons.active")}
                rows.append(r)
                print(f"  {mode:<7} rep {rep} L={L:>3}: wall median {r['wall_median']:7.2f} ms (p95 {r['wall_p95']:7.2f}) | "
                      f"stream median {r['stream_median']:7.2f} ms | kernel {kernel if kernel is None else round(kernel, 2)} ms | "
                      f"{env_after.get('pstate')} {env_after.get('clocks.sm')} {env_after.get('power.draw')}", flush=True)

    meta["env_end"] = environment()
    res = pd.DataFrame(rows)
    summary = (res.groupby(["mode", "length"])
               .agg(wall_median=("wall_median", "median"), wall_median_spread=("wall_median", lambda s: s.max() - s.min()),
                    wall_p95=("wall_p95", "median"), stream_median=("stream_median", "median"),
                    kernel_mean=("kernel_mean", "median"))
               .reset_index())
    print(f"\nSUMMARY (median over {args.repeats} repeats; spread = max - min of the per-repeat medians)")
    print(f"GPU power state: {meta['power_state']}  <- report numbers under this label only")
    print(summary.round(2).to_string(index=False))

    out_dir = ROOT / "reports" / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{args.label}"
    res.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.json").write_text(json.dumps({"meta": meta, "summary": summary.to_dict("records")}, indent=2))
    print(f"\nwritten: reports/latency/{stem}.csv and .json")


if __name__ == "__main__":
    main()
