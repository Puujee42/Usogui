"""Run ids for Step 3 CE runs: one place that defines artifact names, so no run can overwrite another.

A run is identified by (format, seed, run_id). run_id is a local timestamp "YYYYmmdd-HHMMSS" for new runs.
Artifacts written before run ids existed keep their original names and have run_id "legacy":

    run_id      checkpoint dir                         history / log / figure / embeddings
    legacy      checkpoints/ce_<fmt>_seed<N>/          ce_<fmt>_seed<N>{_history.csv,.log,.png,.npz}
    <ts>        checkpoints/ce_<fmt>_seed<N>_<ts>/     ce_<fmt>_seed<N>_<ts>{_history.csv,.log,.png,.npz}

New runs must never use "legacy"; 22_train_ce.py refuses that and refuses any run id whose artifacts exist.
"""
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LEGACY = "legacy"
FORMATS = ["frege", "data_only", "plain_inst_data"]
RUN_ID_RE = re.compile(r"^\d{8}-\d{6}$")
_DIR_RE = re.compile(r"^ce_(?P<fmt>frege|data_only|plain_inst_data)_seed(?P<seed>\d+)(?:_(?P<rid>\d{8}-\d{6}))?$")


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def run_name(fmt: str, seed: int, run_id: str) -> str:
    base = f"ce_{fmt}_seed{seed}"
    return base if run_id == LEGACY else f"{base}_{run_id}"


def artifact_paths(fmt: str, seed: int, run_id: str) -> Dict[str, Path]:
    name = run_name(fmt, seed, run_id)
    return {
        "ckpt_dir": ROOT / "checkpoints" / name,
        "history": ROOT / "reports" / f"{name}_history.csv",
        "log": ROOT / "reports" / f"{name}.log",
        "figure": ROOT / "figures" / f"{name}.png",
        "embeddings": ROOT / "reports" / "embeddings" / f"{name}.npz",
    }


_DET_RE = re.compile(r"^Deterministic: (True|False)\b", re.MULTILINE)


def run_is_deterministic(fmt: str, seed: int, run_id: str) -> bool:
    """Whether a run was trained with --deterministic. Source of truth: the "Deterministic: True|False" header line
    that 22_train_ce.py prints since 2026-11-28. Runs whose log has no such line were trained by earlier code,
    which had no deterministic mode, so they are non-deterministic (False)."""
    log = artifact_paths(fmt, seed, run_id)["log"]
    if not log.exists():
        return False
    m = _DET_RE.search(log.read_text(errors="replace")[:20000])
    return bool(m) and m.group(1) == "True"


def list_runs() -> pd.DataFrame:
    """All runs that have a checkpoint on disk: columns format, seed, run_id, deterministic, ckpt_dir, ckpt_mtime."""
    rows = []
    for d in sorted((ROOT / "checkpoints").glob("ce_*")):
        m = _DIR_RE.match(d.name)
        ck = d / "best_model.pt"
        if not m or not ck.exists():
            continue
        fmt, seed, rid = m["fmt"], int(m["seed"]), m["rid"] or LEGACY
        rows.append({"format": fmt, "seed": seed, "run_id": rid, "deterministic": run_is_deterministic(fmt, seed, rid),
                     "ckpt_dir": d, "ckpt_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ck.stat().st_mtime))})
    return pd.DataFrame(rows, columns=["format", "seed", "run_id", "deterministic", "ckpt_dir", "ckpt_mtime"])


def check_not_pooled(runs: pd.DataFrame, allow_mixed: bool = False) -> pd.DataFrame:
    """Refuse a run selection that mixes deterministic and non-deterministic runs (they must never be pooled)."""
    if not allow_mixed and runs["deterministic"].nunique() > 1:
        raise ValueError("run selection mixes deterministic and non-deterministic runs; they must not be pooled:\n"
                         + runs[["format", "seed", "run_id", "deterministic"]].to_string(index=False))
    return runs


def select_runs(manifest: Optional[Path] = None, which: str = "latest", allow_mixed: bool = False) -> pd.DataFrame:
    """Pick one run per (format, seed).

    manifest: a queue manifest (TSV with format, seed, run_id, status); only status == "ok" rows are used.
    which:    "latest" = newest timestamped run per (format, seed), falling back to legacy if none exists;
              "legacy" = legacy runs only; "new" = newest timestamped run only (no legacy fallback).
    The result has a "deterministic" column (from each run's log). A selection that mixes deterministic and
    non-deterministic runs raises ValueError unless allow_mixed=True. If the manifest has its own
    "deterministic" column (queues since 2026-11-28), it must agree with the logs.
    """
    runs = list_runs()
    if manifest is not None:
        man = pd.read_csv(manifest, sep="\t", dtype={"run_id": str})
        man = man[man["status"] == "ok"]
        man_det = man["deterministic"].map({"yes": True, "no": False}) if "deterministic" in man.columns else None
        out = man[["format", "seed", "run_id"]].merge(runs, on=["format", "seed", "run_id"], how="left")
        missing = out[out["ckpt_dir"].isna()]
        if len(missing):
            raise FileNotFoundError(f"manifest runs without a checkpoint on disk:\n{missing.to_string(index=False)}")
        if man_det is not None and list(man_det) != list(out["deterministic"]):
            raise ValueError("manifest 'deterministic' column disagrees with the run logs:\n"
                             + out[["format", "seed", "run_id", "deterministic"]].assign(manifest=list(man_det)).to_string(index=False))
        return check_not_pooled(out.sort_values(["format", "seed"]).reset_index(drop=True), allow_mixed)
    if which == "legacy":
        out = runs[runs["run_id"] == LEGACY]
    else:
        new = runs[runs["run_id"] != LEGACY].sort_values("run_id").groupby(["format", "seed"]).tail(1)
        if which == "new":
            out = new
        else:
            have = set(zip(new["format"], new["seed"]))
            no_new = pd.Series([(f, s) not in have for f, s in zip(runs["format"], runs["seed"])],
                               index=runs.index, dtype=bool)
            leg = runs[(runs["run_id"] == LEGACY) & no_new]
            out = pd.concat([new, leg])
    return check_not_pooled(out.sort_values(["format", "seed"]).reset_index(drop=True), allow_mixed)


def existing_artifacts(fmt: str, seed: int, run_id: str) -> List[Path]:
    return [p for p in artifact_paths(fmt, seed, run_id).values() if p.exists()]
