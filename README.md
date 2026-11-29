# Usogui

## Reproducing and checking

- `data/`, `checkpoints/` and `reports/` are gitignored. Only small result files are force-tracked under `reports/`:
  queue manifests, `env_det15.txt`, the 15-run tables, `ladder_results.csv` and 3 latency files.
- **A fresh clone is NOT a leakage check.** There, `python -m pytest tests -q` gives 13 passed, 15 skipped: every
  data test skips because `data/processed` is missing.
- The leakage claims need `data/processed` built by `src/01`–`src/08`, then `python -m pytest tests -q -rs`
  (28 passed), `python tests/mutation_check.py` (10/10 planted leaks caught) and `python src/12_verify_agent_claims.py`.
- **Not verified:** that a rebuild gives identical splits.
- **Tested 2026-11-29: `requirements.txt` alone is NOT enough:** no torch or transformers, so training, analysis and
  the demo cannot run. `requirements-lock.txt` pins the recorded stack (174 packages from `reports/env_det15.txt`, incl.
  `torch==2.15.0+cu132`; `--extra-index-url https://download.pytorch.org/whl/cu132`). Checked: in a fresh Python 3.14.10
  venv `pip install --dry-run` resolves all 174 pins exactly (metadata only); a full install has NOT been verified.
- Fingerprints (sha256, sizes, row counts) of `data/raw` and `data/processed` are in `notes/data_manifest.md`.
- The per-sentence results file is tracked only as `…_hashed.csv`: its `sent` column is replaced by `sent_id` (rule in
  the manifest), so the repo does not republish the `test_real` sentences.
- **Disclosure.** 14 of the 119 `test_real` sentences (from the public `deepset/prompt-injections` dataset) appeared
  in `notes/data-exploration-auto.md`, a random sample written by `src/02_explore.py` from the full deepset data
  before any split (commit `c407c88`, 2026-11-09, pushed). They are redacted in the current tree (`a2388ed`) and
  remain in git history. Whether any later decision depended on the note is **unknown**: git records no use of it,
  and the deepset filter, the `test_real`-only rule, the threshold rule, the template splits and the `val_real` rules
  were all decided in or after that commit. Separately, CLAUDE.md records direct inspection of `test_real` sentences
  from 2026-11-22, so later decisions were made with knowledge of `test_real` regardless of the note.
- `scripts/demo_detect.py` needs the checkpoint `checkpoints/ce_frege_seed42_20261128-193255` (not in the repo); its timings are not comparable to the latency table, because the GPU may stay at idle clocks for short bursts.
