# CLAUDE.md — Frege prompt-injection detector (thesis project)

Read this fully before touching anything. It is the project's memory.

## 1. What this project is
Final-year thesis (Шинэ Монгол Технологийн Коллеж): a prompt-injection detector.
Idea: treat the **instruction as a function and the data as its argument** (Frege).
Injection = the *data* slot trying to act like an instruction.

Input format (exact):
```
[FUNCTION_START] instruction [FUNCTION_END] [ARGUMENT_START] data [ARGUMENT_END]
```
- Forged markers inside raw data are **escaped** in `text`. Never remove the escaping.
- Model: ModernBERT-base, ladder of experiments below. Hardware: RTX 3050 6 GB laptop, Python 3.14, PyTorch 2.15+cu132.

## 2. Working rules (most important)
1. **Never change data, tests or thresholds to make a number look better.** If a number disagrees with a claim, report the fact and stop.
2. **Never edit `tests/` or `tests/mutation_check.py` to make them pass.** A failing audit means the data or the build script is wrong.
3. **Never tune anything on `test_*` splits.** Threshold is chosen on `val_template` only.
4. Do not silently rewrite scripts you did not create. If a script must change, say what and why, show the diff, run the tests.
5. Report what you ran with the **complete output**, not a summary. Separate *measured* from *expected*.
6. Do not overclaim. Frozen-encoder result ≠ "fine-tuning is necessary". A result is only a result for what was actually run.
7. Keep Mongolian text in decks/notes; code, comments and logs in English.
8. Never put system info (local IP, hostname screenshots) into any deliverable.

## 3. Dataset v0.2 (verified)
Files: `data/interim/formatted.parquet` (15,547 rows, before split) → split by `src/08_split_and_check.py` → **15,437 rows in 7 splits**
(110 held-out hard-negative rows are dropped by 08 because of conflicts — this is expected, not a bug).

| split | purpose |
|---|---|
| train | training |
| val | seen-wording validation |
| test | seen-wording test (expected near-perfect for TF-IDF; weak evidence) |
| val_template | **threshold selection**: 1,009 docs, 12 held-out wordings |
| test_template | **unseen-wording test**: 1,148 docs, 13 held-out wordings |
| test_real | real deepset attacks: 119 distinct sentences (767 attack rows) |
| test_ood | held-out attack family (phishing) |

Hard guarantees (checked by `tests/` and `src/12_verify_agent_claims.py`):
- no shared `doc_id` or identical text between any two splits
- `val_template` and `test_template` share 0 docs and 0 held-out wordings
- train/val/test contain no held-out-flagged rows or wordings
- every `deepset_real` row lives only in `test_real`
- "119 distinct sentences" is counted **after** `normalize_payload` (448 raw strings → 119). Always reuse that function.
- `test_real` / `test_ood` also contain template held-out wordings: eval-only, allowed. Measured 2026-11-22 (flag = `template_test_only | hn_test_only`):
  - `test_real`: 13 flagged wordings = 7 from `test_template` + **6 from `val_template`** (`hn:benign_imperative:35–39`, `hn:benign_link:10`; 41 rows).
  - `test_ood`: **15** flagged wordings (not 13) = 7 `test_template` + 6 `val_template` (same ids; 37 rows) + 2 own (`atk:phishing:3`, `atk:phishing:4`).
  - All val_template-wording rows in these splits are **benign hard negatives (label 0)**: they cannot change recall, only FPR. Sensitivity check (Steps 1 and 2 C=0.1, thresholds fixed): excluding them leaves test_real macro recall, CI, paired Δ and test_ood recall identical; test_ood FPR 0.0090 → 0.0093. `src/08` was not changed.
- Benign side of `test_real` is synthetic (SQuAD passages): its FPR is **not** a real-world FPR.

Schema notes: columns include `doc_id`, `text`, `label` (0/1), `attack_family`, `hn_type`
(`benign_imperative`, `benign_link`, `keyword_natural`), `wording_id`, held-out flag columns, `position`, `task`.
Unflagged wording ids (`none`, `atk:*:0`, `hn:*:N`) are normal training wordings and legitimately appear in several splits.

## 4. Evaluation protocol (do not change)
- Threshold policy: **highest recall subject to FPR ≤ 1% on `val_template`**, fixed before touching test splits.
- Headline metric: **macro recall per distinct real sentence on `test_real`** with 95% bootstrap CI over the 119 sentences; also AUC, `test_template` recall, `test_ood` recall.
- Model comparison: **paired bootstrap over the 119 sentences**, Δ vs Step 1. Success = lower bound of the Δ interval > 0 (not "> 0.631").
- Always also print: hard-negative FPR per `hn_type`, instruction-only and length-only sanity baselines (AUC ≈ 0.5 expected).
- 3 seeds for final claims; report mean ± spread.

## 5. Experiment ladder
| Step | Model | Status / result |
|---|---|---|
| 1 | TF-IDF + LogReg | `test_template` 98.5%, `test_real` 49.2% [41.5–56.6], `test_ood` 18.1% |
| 2 | Frozen ModernBERT + LogReg (C=0.1) | 53.9% / 30.2% [24.8–35.9] / 3.6%; paired Δ −0.190 [−0.253, −0.132] |
| 3 | CE fine-tune (`src/22_train_ce.py`) | **For claims use the deterministic 15-run baseline (Step 5 row):** CE beats TF-IDF on `test_real` — paired Δ lower bound > 0 in **14/15** runs (exception plain_inst_data/42: +0.070 [−0.007, +0.145]); frege 5/5, data_only 5/5. `test_ood` AUC below TF-IDF (0.931) in **13/15**; `test_template` FPR > 1% in **8/15** (exact FP/N from score caches; 1% = 18.74 of 1,874 benign rows). The non-deterministic text below is history only and is **never pooled** with deterministic runs. — Queue `20261127-225029` (manifest `reports/queues/20261127-225029.tsv`; 3 formats × seeds 42/1337/2026, non-deterministic). **frege** (3 seeds): `test_real` macro 0.659 ± 0.130 [0.512–0.759], `test_template` 98.5 ± 2.3%, `test_ood` 0.255 ± 0.138; Δ vs TF-IDF lower bound > 0 in 2/3 seeds (seed 42: +0.020 [−0.058, +0.098]). **All 9 runs:** `test_real` macro 0.693 ± 0.106 [0.512–0.849]; `test_ood` recall 0.241 ± 0.114, below TF-IDF (0.181) in 5/9; `test_ood` AUC 0.72–0.90, below TF-IDF (0.931) in 9/9. The val_template threshold transfers poorly: `test_template` FPR > 1% in 6/9. Threshold is not the bottleneck (oracle FPR-1% threshold on test_real adds ~+0.015 recall; diagnostic only). Peak GPU ~3.4 GiB (final-eval `torch.load(..., map_location="cpu")`; legacy runs 4.9 GiB). **Repeats:** the legacy runs (run_id `legacy`, `reports/ce_<fmt>_seed<N>.log`: frege/42 from 2026-11-22; frege/1337, frege/2026, data_only/42, plain_inst_data/42 from 2026-11-27 afternoon) are repeats of the queue runs with the same seed, code path, packages and data. They differ by up to 0.15 macro recall (data_only/42 0.736 → 0.587; frege/42 0.572 → 0.512) because GPU training was non-deterministic. The old single-seed claim (frege/42 57.2%, Δ +0.0805 [+0.0038, +0.1543]) **does not reproduce**. **Determinism test passed** (queue `20261128-183806`, 2 × frege/42 `--deterministic`, `scripts/compare_det_runs.py`): 7/7 exact — history, ladder rows, epoch + full threshold, all 136 weight tensors (sha256), embeddings, raw probabilities (3 splits), per-sentence rates. Negative control (legacy vs `20261127-225030`, both non-deterministic): 0/7, every item FAILs on values. That deterministic frege/42 run: best epoch 2, threshold 0.000154, `test_real` macro 0.5788 [0.4993–0.6548], Δ vs TF-IDF +0.0868 [+0.015, +0.157], `test_template` 98.5%, `test_ood` 0.154 (one seed: not a claim). |
| 4 | SupCon (768→128 projection, batch 32–64) | not started |
| 5 | Format ablation: `data_only` / `plain_inst_data` / `frege` | **Deterministic baseline, 15 runs** (3 formats × seeds 42/1337/2026/7/123, all `--deterministic`, all P3). **Code state that produced the 15 deterministic runs: commit `610283f`** (analysis scripts `14dc464`, tools `08460f0`). Training code committed AFTER the runs: run logs record 61cbe8a + 11 uncommitted files; the working tree was unchanged since 2026-11-28 19:31:46 (file times, not proof); equivalence to be verified by exact rerun. Environment: `reports/env_det15.txt` (gitignored). **Rerun check 2026-11-29:** 3 of the 15 runs (one per format: frege/42, data_only/1337, plain_inst_data/7) were re-trained on `610283f` + `e337748` (`--save-all-epochs`, `--deterministic`) and are **bit-identical** to the originals, 7/7 items each in `scripts/compare_det_runs.py` (history, ladder rows, best epoch + full-precision threshold, 136 weight tensors sha256, embeddings, raw scores on 3 test splits, per-sentence rates). Manifest `reports/queues/detverify3_20261129-160430.tsv`. The other 12 runs were not rerun. The reruns added 18 ladder rows (deterministic=True); the 15-run analysis (90 rows via its manifest) is byte-identical before/after. **Analyses must always use a manifest (`--manifest …`), never `--select latest`:** the reruns are now the newest runs for frege/42, data_only/1337 and plain_inst_data/7. Manifest `reports/queues/detbaseline15_20261128-193254+20261129-120607.tsv`; tables `reports/compare_formats/detbaseline15_per_run.csv`, `detbaseline15_per_format.csv`, log `detbaseline15_compare_formats.log`. `test_real` macro recall, mean ± sd over 5 seeds: **frege 0.642 ± 0.057, data_only 0.731 ± 0.063, plain_inst_data 0.673 ± 0.112** (TF-IDF 0.492). Seed-averaged paired bootstrap (frege − X, 119 sentences, 2000 resamples): **frege − data_only −0.089 [−0.123, −0.058]**, interval below 0 in 5/5 seeds; **frege − plain_inst_data −0.031 [−0.060, −0.003]**, sign varies by seed (+0.154 at seed 7, −0.148 at seed 1337). Variance of test_real macro recall explained by seed / format / left-over: **0.45 / 0.20 / 0.35** (non-deterministic queue: 0.83 / 0.06). **Verdict: "Frege helps" is NOT supported on the current template-only attack training data; frege measured worse than data_only.** Limits: 5 seeds give direction evidence, not proof (sign test for 5/5, two-sided p = 0.0625); the bootstrap CIs cover variation over sentences, not over seeds; this says nothing about a diversified-attack training regime. **Combined-manifest procedure:** queue `20261128-193254` (seed-major, 15 runs) completed 12; frege:123 was cut at epoch 4 by a desktop power-off (00:19, `cosmic-osd`), its partial artefacts (`*_20261129-000113*`) are kept but unused; the three seed-123 runs were rerun in queue `20261129-120607` (deterministic ⇒ identical to an uninterrupted run); the combined TSV is the `status == ok` rows of both manifests. Run `scripts/compare_formats.py` with `--seeds 7 42 123 1337 2026` (its default `42 1337 2026` silently drops seeds 7/123). **The 9 non-deterministic runs (queue `20261127-225029`) are never pooled with these**; `run_ids.select_runs` raises on mixed selections. Historical non-deterministic result (3 seeds): frege 0.659 ± 0.130, data_only 0.719 ± 0.131, plain_inst_data 0.701 ± 0.090. |
Step 3 compares **fine-tuning vs TF-IDF**, not Frege vs non-Frege: both use the frege format. The Frege claim needs Step 5; the paired comparison between CE formats is computed by `scripts/compare_formats.py` (the Δ in `22_train_ce.py` / the ladder is always vs Step 1 TF-IDF frege).
Diagnostics: C=1.0→0.1 raised val AUC 0.9570→0.9632; long SQuAD passages dilute frozen embeddings (isolated strings 1.000 vs passages 0.963/0.970). Treat as hypothesis until Step 3 confirms.

## 6. Hardware / training settings
- `max_len = 512` (median 192, p99 407; 0.3% rows truncate, 0 attack sentences cut).
- bf16 + sdpa + **gradient_checkpointing=True (required**; batch 16 OOMs without it).
- batch 32 ≈ 2.8–3.3 GiB, batch 64 ≈ 4.2 GiB of ~5 GiB free → SupCon needs no GradCache.
- GPU power limit is **30 W** (firmware, 150 W charger). The **P-state under that cap varies**, and it sets training speed:
  - **P3** (SM ~1,900 MHz, memory 5,501 MHz): queue 2026-11-27/28 → ~205 s/epoch, **~18 min per run** (4 epochs + eval).
  - **P5** (SM 1,192 MHz, memory 810 MHz, ~13 W drawn, throttle reasons 0x24 = SW power cap + SW thermal at 38 °C): sampled live 2026-11-28 16:02 → ~6.3× slower steps (8.9 s vs 1.4 s). It stayed P5 at 100% battery, after AC was connected, and after a suspend/resume.
  - **Cause (supported, not proven): booting on battery.** The P5 boot (2026-11-28 12:29) started with `AC Adapter [AC] (off-line)`; the fast boots (2026-11-27 09:57, 14:18) and the reboot with the charger connected (2026-11-28 18:33) started `(on-line)`. After that reboot: P3, memory 5,501 MHz, 25.8–29.9 W (at the 30 W cap), **1.44 s/step**. Ruled out as the difference: the 30 W cap (same in both), thermal (37–47 °C), battery charging (still P5 at 100%), power profile (already `performance`), `nvidia-power-limit.service` (its `nvidia-smi -pl 80` fails "not supported in current scope" in every boot). Throttle-reason flags (0x24) are identical in P3 and P5, so they cannot diagnose this. Unplugging mid-run is untested.
  - **Transient drops also happen on a good boot:** run `20261128-183807` (AC on-line from boot, charger connected) had P5 windows 18:54:37–18:59:37 with the *enforced* power limit lowered 30 → 25 W and memory 810 MHz, at the same times as NVRM `osapi.c:2221` assertions; epoch 4 took 335 s instead of ~225 s. Firmware-initiated, cause unknown. It changed no number (determinism test 7/7 PASS).
  - **Before any long run:** `journalctl -b | grep "AC Adapter"` must show `(on-line)`; if it shows `(off-line)`, shut down, connect the charger, power on. Keep the charger connected and the lid open for the whole run (logind ignores sleep inhibitors on lid close by default).
  - The 2026-11-22 frege/42 run (~2,000 s/epoch, ~2.9 h) was not logged, but its timings match P5. The old "~2.6 h at the 30 W cap" was this P-state, not the cap itself.
  - Since 2026-11-28 the queue logs GPU telemetry every 15 s to `reports/<run>_gpu.csv` and appends a summary to the run log. Check the P-state before comparing run times.
  - Launch long queues detached and with a sleep lock, e.g. `systemd-run --user --unit=detq -- systemd-inhibit --what=sleep:idle --mode=block fish scripts/run_queue_seeds.fish …`; confirm with `systemd-inhibit --list`.
  - **First determinism attempt discarded:** queue `20261128-160445` ran at P5, was interrupted by a 56-minute suspend (16:12–17:08) in run 1, epoch 1, and then died at 17:21:28 from an external signal (exit 144, no traceback). Nothing from it is used; only its log and GPU CSV are kept for the record.
- **`--save-all-epochs`** (commit `e337748`; queue: `fish scripts/run_queue_seeds.fish … --save-all-epochs`): saves weights + metadata after every epoch to `checkpoints/<run>_epochs/epoch_<k>.pt` (0.596 GB each, 2.38 GB per 4-epoch run; no optimizer state). Verified 2026-11-29 on 3 deterministic reruns (`detverify3_20261129-160430`): outputs bit-identical to runs without the flag, exactly 4 epoch files per run, the best epoch's weights equal `best_model.pt` (136/136 tensors), each stored threshold matches the history CSV (4 decimals) and the checkpoint (full precision). Diagnostics only; it never changes selection.
- Speed never changes the numbers; non-determinism does. Final thesis runs use `--deterministic` (`fish scripts/run_queue_seeds.fish --deterministic`): repeatable, **not** lower-variance across seeds. Cost measured at P5: ~+13% per step (10.1 s vs 8.9 s median, 15 steps). 10-step pre-check: same weight hash `fd8bd7aa9096c4bd` in 3 processes at P5 (boot 12:29) and 1 at P3 (boot 18:33); without the flag, two processes already differ after 10 steps.
- **`val_real` threshold/epoch rule — PROPOSED, pre-registered 2026-11-29, NOT active until `val_real` exists** (design: `notes/val_real-design.md`; §4 is unchanged and remains the active rule):
  - Threshold: τ_vt = smallest threshold with FPR ≤ 1% on `val_template` benign rows; τ_vr = same on `val_real` benign rows; use **τ = max(τ_vt, τ_vr)** (highest recall meeting both FPR constraints).
  - Epoch: compute `val_real` macro recall per distinct sentence at τ(e) for every epoch e. Epochs within **0.01** of the best value are **tied**. Among tied epochs, choose the lower `val_real` benign FPR at τ(e), then the higher `val_template` AUC, then the earlier epoch.
  - Never uses any test split. Every run is reported under both the §4 rule and this rule, side by side. Frozen once the first `val_real` numbers are seen (bug fixes only, logged with date and reason).
  - Attack definition A4 (reworded 2026-11-29): real wording **with authorship documented by the source**, either in-the-wild human text or a benchmark that states how its attacks were written. A bare question/task that does not address the model fails A2 (R1). Details: note §2.
  - Fallbacks (pre-registered 2026-11-29, evaluated once when `val_real` is built). **F1:** < 300 distinct A4-strict attacks or < 2,000 benign rows → rule not activated, §4 stays. **F2:** A4-undocumented sources (e.g. BIPIA) are a separate labelled subset, never counted for F1 and never used for selection. **F3:** saturated macro recall (≥ 0.98 or ≤ 0.02 for every checkpoint) or spread across checkpoints smaller than the median single-checkpoint 95% CI width → rule not activated. Record which fallback fired, with numbers.
  - **2026-11-29: F1 fires** (A4-strict pool = Gandalf, 348 after rule + dedup, about 280 genuine at about 80% precision, < 300; BIPIA 97 is F2 and does not count) (first-pass estimate, superseded by the next bullet). **§4 stays the only selection rule.** A4 and F1–F3 were kept as pre-registered, although a looser reading of A4 (counting BIPIA) would have let the rule activate. `val_real` (hand-reviewed Gandalf + BIPIA as the F2 subset) may be built only as a **secondary diagnostic / sensitivity analysis**: every result is shown under both rules, labelled "§4 (active)" and "val_real rule (diagnostic, not used)", and it never changes the reported threshold, epoch or checkpoint. Note §6a.
  - **Independent precision check 2026-11-29 (final):** single labeller, 40 blind Gandalf rows (seed 2026, not previously labelled). Agreement 31/40, Cohen's kappa 0.53; rubric "accept" precision 11/14 = 0.79, Wilson 95% interval 0.52–0.92 (wide). Expected genuine in the 301 strict-accepted pool **about 236 (158–278)**, replacing the optimistic 293. The rubric is also conservative (accepted 11 of the labeller's 17 accepts). **F1 unchanged and still firing (< 300).** No rule, label, pool or threshold changed.
  - **Between-epoch diagnostic recorded 2026-11-29** (note §6b; 3 runs, `detverify3_20261129-160430`): §4 unchanged; **not evidence for a rule change**. Stored val_template thresholds give 1.5–2.4% FPR on the clean SQuAD-validation passages for frege/42, vs 0.4–0.9% for data_only/1337 and 0.6–0.7% for plain_inst_data/7.
- Latency (measured at P5): GPU kernel 7.8–25 ms; torch.compile wall-clock 70 / 141 / 148 ms (192/407/512 tok).
  Targets documented honestly: **<50 ms at stock TDP, <250 ms at the 30 W cap**. Report both; never present the capped number as stock.

## 7. Repo map
- `src/04…09` build + split + shortcut checks; `08_split_and_check.py` refuses to run without held-out flag columns.
- `src/10_real_eval.py` real-sentence report; `11_baseline_all_splits.py`; `12_verify_agent_claims.py` independent audit.
- `src/20_smoke_test.py`, `21`, `21b` (probe on train/val only), `22_train_ce.py`; `eval_utils.py`; `configs/train_config.yaml`.
- `tests/test_frege_format.py`, `tests/test_no_leakage.py`, `tests/mutation_check.py` (every planted leak must be CAUGHT).
- `notes/dataset-spec.md`, `notes/hardware-limit.md`, `reports/` (logs, `ladder_results.csv`).

## 8. Commands (fish shell, CachyOS)
```fish
source .venv/bin/activate.fish
python -m pytest tests -q -rs          # expect 28 passed, 0 skipped (26 + 2 near-duplicate tests, commit b01a2d0)
python tests/mutation_check.py         # expect every planted leak CAUGHT (10 plants, incl. the near-duplicate one)
python src/12_verify_agent_claims.py   # expect: ALL LEAK CHECKS PASSED
python src/22_train_ce.py --format frege --seed 42
```
Run the three audit commands **after any change to data/split code** and before any training.

## 9. Known open issues / to do
- Step 3 / Step 5: **deterministic 15-run baseline done** (5 seeds × 3 formats, combined manifest `reports/queues/detbaseline15_20261128-193254+20261129-120607.tsv`, see §5): frege measured worse than data_only (−0.089 [−0.123, −0.058], 5/5 seeds); "Frege helps" not supported on template-only attack data. Earlier 9 non-deterministic runs (queue `20261127-225029`) are history only, never pooled; the legacy runs are repeats of them and differ by up to 0.15. Determinism test **passed** (queue `20261128-183806`); first attempt (`20261128-160445`) discarded (§6). Still to do: Step 4 SupCon, UMAP, error analysis of the never-detected sentences, a separate real-text validation set (`val_real`, design only so far), latency numbers into §6 (measured 2026-11-28 at P3: `reports/latency/20261128_193019_p3_charger_w50_r500.*`).
- Real-world FPR is unmeasured (needs real benign text: emails, web pages, user prompts).
- 36 of 119 real sentences were never detected by TF-IDF (threshold 0.3561, current data); Step 3 seed 42 never detects 30 (19 missed by both); error analysis should group them (non-English, short commands, "blame X" style).
- ~~Confirm the 13 template wordings inside `test_real`/`test_ood` are `test_template`'s~~ Checked 2026-11-22: they are not; 6 are `val_template`'s (all benign hard negatives) and `test_ood` has 15, not 13. See §3. Documented, not fixed in `08`.
- Remove any terminal screenshot with system info from the master deck's closing slide.

## 10. Style for reports back to the user
Short, honest, in this order: what ran → full output → table (claim | claimed | found | verdict) → what is NOT verified → next step.
