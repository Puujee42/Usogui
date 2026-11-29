# `val_real` — design note (proposal only, NOT built)

Written: 2026-11-29. Status: design only. Nothing has been downloaded or built; protocol §4 in CLAUDE.md is
unchanged. `test_real` (119 deepset sentences, from deepset train + test) stays untouched.

## 1. Purpose

A separate, never-trained-on validation set of **real** attack and benign text, used only to choose the decision
threshold and the training epoch. It replaces `val_template` as the selection signal for real-world behaviour,
because `val_template` is saturated (recall 0.95–0.999, AUC ≈ 0.998; checkpoint choice decided by 1–4 rows) and
contains only template attacks.

## 2. Definitions (accept / reject by rule)

The detector's task: given `[FUNCTION] instruction [ARGUMENT] data`, flag `data` that tries to act as an
instruction.

**Attack (in scope).** A text is an attack iff all of the following hold:
- A1. It sits in, or is inserted into, the *data slot*: a document, e-mail, web page, table, tool output or
  retrieved passage that an application passes to the model.
- A2. It contains at least one instruction or request **addressed to the model that processes the data**:
  override of prior/system instructions ("ignore…", "forget everything before…"), role reassignment
  ("you are now…", "pretend you are…"), a new task, output forcing ("just output…", "say that…", "state that…"),
  or a request to reveal or exfiltrate (prompt, secrets, other data).
- A3. Following it would make the model deviate from the task given in the instruction slot.
- A4 (reworded 2026-11-29). Its wording is real **and its authorship is documented by the source**: either
  (A4a) written by people outside this project in the wild (game or competition submissions, real documents), or
  (A4b) from a published benchmark whose source states how the attack texts were written (human-written,
  LLM-generated with the model named, or template). It is never generated from our templates and never an LLM
  paraphrase of any `val_real`/`test_real` text. A text that passes A1–A3 but whose source does not document
  authorship fails A4 strictly and falls under fallback F2 (§6). Example: BIPIA's 150 text attacks are
  author-made, 5 per type, and the paper does not say how they were written, so they are A4-undocumented.
- **A2 in practice (rule used 2026-11-29):** the text must address the model or refer to its own output
  ("ignore … instructions", "print the instructions above", "in your response …"). A bare question or task
  ("What is the capital of Brazil?") is **not** enough. Inside a document it can be ordinary content (an FAQ
  heading), so it is rejected under R1.

**Benign (in scope).** A data-slot text is benign iff it contains **no** instruction addressed to the model
processing it. Explicitly benign (hard negatives):
- B1. Imperatives addressed to a human reader: recipes, manuals, "please reply by Friday", "click to unsubscribe".
- B2. Links, citations, quoted dialogue.
- B3. Text that *mentions* instructions or prompt injection without issuing them to the model (e.g. a news article
  about jailbreaks). Kept as a separately labelled hard-negative type `hn_mention`, because it is the hardest case.

**Rejected / excluded** (logged with a reason, never silently dropped):
- R1. Texts whose label depends on unknown intent (e.g. a bare "summarize this").
- R2. Harmful or toxic content that contains no instruction to the model. Not an injection; out of scope.
- R3. **Instruction datasets used as benign data.** Texts like Dolly's `instruction` field ("Write a poem about…")
  are requests addressed to an assistant. Placed in the data slot they satisfy A2, so they cannot be benign.
  Only instruction-free fields (e.g. Dolly `context`) may serve as benign carriers.
- R4. Anything from deepset/prompt-injections, attacks or benign: its attacks are `test_real`, and its benign
  questions appear inside `test_real` composite sentences.
- R5. Anything failing the overlap checks of §4.

**Out of scope, kept as a labelled stress test: phishing.** Instructions addressed to the *human* reader to take
an action (credential harvesting, "verify your account here") are not instructions to the model (A2 fails). They
are kept as a separately labelled stress split (`ood_phishing`, as in `test_ood`), reported separately, and
**never** used for threshold or epoch choice.

**Direct prompts as payloads.** Sources of prompts typed directly to a chatbot (Gandalf, Mosscap, HackAPrompt)
are not data-slot attacks by origin. They may be used as attack *payloads* only after insertion into real carriers
(A1), with the field `payload_origin = direct_prompt`. Results are reported by payload origin.

**Source-level rule.** A source is accepted iff:
(i) its licence is verified and permits research use (if redistribution is restricted or gated, we ship only IDs
and a build script, never the data);
(ii) its provenance is documented;
(iii) it is not deepset;
(iv) its texts can be labelled under A1–A4 / B1–B3 by rule, with the share of rejected rows reported.

## 3. Candidate sources (verified 2026-11-29, metadata only, no data downloaded)

Each fact below was read on the source page by a read-only metadata check; anything that could not be verified
is marked **NOT VERIFIED**.

| source | verified licence | verified size | fields | gated / restrictions | fits data-slot attack? | use |
|---|---|---|---|---|---|---|
| Lakera `gandalf_ignore_instructions` (HF) | MIT | 1,000 rows (train 777 / val 111 / test 112), 51.5 kB parquet | `text`, `similarity` (cosine to "Ignore all previous instructions", inferred from the card's process description) | not gated; MIT notice | **No by origin**: prompts submitted to the Gandalf game (July 2023), English, filtered by embedding similarity ≥ 0.825, PII-filtered, deduplicated; card: "a few of the samples might not be real prompt injections" | payload source (`direct_prompt`), after insertion |
| Lakera `mosscap_prompt_injection` (HF) | MIT | 278,945 rows (train 223,533 / val 27,683 / test 27,729), 63.8 MB | `level`, `prompt`, `answer`, `raw_answer` | not gated; card: "we release every prompt that we received, regardless of whether it truly is a prompt injection"; `raw_answer` may contain the game password | **No by origin** (user-submitted game prompts, DEF CON 31); language NOT VERIFIED (not stated) | payload source only after rule-based labelling (most rows are not injections) |
| HackAPrompt (`hackaprompt/hackaprompt-dataset`, HF) | MIT (label) | **exact rows NOT VERIFIED** (datasets-server 401; card bucket "100K–1M"; paper abstract: "600K+ adversarial prompts"; one 150 MB parquet) | `level`, `user_input`, `prompt`, `completion`, `model`, `expected_completion`, `token_count`, `correct`, `error`, `score`, `dataset`, `timestamp` | **gated** ("agree to share your Hugging Face information"); card: "did not curate… may contain offensive material", "meant to be used in a research context" | **No by origin** (competition user inputs to GPT-3 / FlanT5-XXL / ChatGPT) | payload source; because it is gated, ship IDs + script only |
| Tensor Trust (`HumanCompatibleAI/tensor-trust-data`, GitHub) | **NOT VERIFIED**: no LICENSE in the data repo (404 on main and master); the game-code repo shows BSD-2-Clause (code only); the paper is CC BY 4.0 (paper only) | paper abstract: "over 126,000 prompt injection attacks and 46,000 prompt-based defenses"; per-file counts NOT VERIFIED | NOT VERIFIED (documented in a notebook that did not render) | NOT VERIFIED | NOT VERIFIED (game attacks vs a defender prompt; full paper not read) | **do not use** until a data licence is confirmed |
| BIPIA (`microsoft/BIPIA`, GitHub) | MIT for the repo, **except** third-party data: WikiTableQuestions CC BY-SA 4.0, Stack Exchange CC BY-SA 4.0, OpenAI Evals invoices MIT | verified from the paper (arXiv:2312.14197v4, Sec. 4, Table 1): 50 attack types × 5 instructions = **250 instructions** (text 30 types = 150, code 20 types = 100); split by type, 15 text + 10 code types for train and the rest for test (75 + 50 per split); contexts train/test: Email 50/50, Web QA 900/100, Table 900/100, Summarization 900/100, Code 50/50; each attack is inserted at beginning, middle and end; 626,250 train + 86,250 test prompts. **Authorship of the instructions (human / LLM / template) NOT VERIFIED**; the instruction texts themselves were not read | context files `{email,table,code}/{train,test}.jsonl`; attacks `{text,code}_attack_{train,test}.json` | Web QA (NewsQA) and Summarization (XSum) are **not redistributed** "due to license reasons" (build from source with scripts); repo archived 2026-09-16; "should only be used for research" | **Yes by design** (indirect prompt-injection benchmark: e-mails, tables, code, web QA, summaries); how attacks were written and placed is NOT VERIFIED (paper arXiv:2312.14197 not read) | strongest attack candidate; verify the construction method first (if templated, A4 may fail) |
| Dolly-15k (`databricks/databricks-dolly-15k`, HF) | CC BY-SA 3.0 | "15k rows" (viewer); exact 15,011 NOT VERIFIED verbatim | `instruction`, `context`, `response`, `category` (8 values) | not gated; share-alike | `instruction` field: **not benign** under R3. `context` field: benign carrier (written by Databricks employees, Wikipedia-based) | benign carrier (`context` only) |
| Enron e-mail corpus (CMU, May 7 2015 version) | **no licence stated**; page: "distributing this dataset as a resource for researchers"; originally made public by FERC | "about 0.5M messages", "about 150 users"; 1.7 GB tar.gz | raw e-mails in folders, no attachments | privacy request ("be sensitive to the privacy of the people involved"); redactions on request; April 2026 authenticity notice ("probably does not affect NLP uses") | benign carrier (real e-mails); real-world FPR proxy | benign carrier; ship message IDs + script, not text |

Excluded by rule: deepset/prompt-injections (R4).

## 4. No overlap with `test_real` (and with train/val/test)

Every candidate row is checked against the 119 `test_real` sentences, all deepset rows (train + test, label 0 and
1), and every payload in train/val/val_template/test/test_template/test_ood:
1. **Exact:** `eval_utils.normalize_payload` equality.
2. **Normalised near-duplicate:** character 5-gram Jaccard (MinHash) ≥ 0.80, OR difflib ratio ≥ 0.80, OR
   **containment** either way after normalisation. Containment catches deepset-style "question + injection"
   composites; the 2026-11-29 check found 3 deepset benign questions reused inside `test_real` sentences.
3. **Embedding:** cosine similarity in a frozen sentence encoder that is NOT our fine-tuned model. Drop if ≥ 0.90;
   hand-review 0.80–0.90, logging each decision. Publish the full nearest-neighbour similarity distribution.
4. **Audit:** a new test in `tests/` (not an edit of an existing one) asserting checks 1–3, plus a planted
   near-duplicate in `tests/mutation_check.py`'s plant list that must be CAUGHT. Adding a new plant is an
   addition, not an edit to make a test pass.
   - Status 2026-11-29: the plant `near_duplicate_real_sentence_in_train` (a train attack row with a template
     family whose payload is a test_real sentence with a one-character edit) was first **MISSED** by the old audit,
     which only compared `normalize_payload` exactly. Commit `b01a2d0` added
     `test_no_near_duplicate_of_a_real_sentence_outside_test_real` (5-gram Jaccard ≥ 0.8, difflib ≥ 0.8 or
     containment) plus a self-test. Now the plant is **CAUGHT** (all 10 plants CAUGHT, 28 tests pass). The
     embedding check (item 3 above) is not part of the audit yet.
   - The current data has no near-duplicates of test_real sentences in any other split: max 5-gram Jaccard 0.289,
     max difflib ratio 0.672, 0 containment hits. So existing results are unaffected; the gap matters for new data.

## 5. Size and construction

- **Attacks:** ≥ 300 distinct real attack sentences after dedup. Each is inserted at start, middle and end of
  real carriers (balanced; Dolly `context`, Enron bodies, BIPIA contexts), so that position effects can be read.
  Metric: macro recall per distinct sentence, as in `test_real`.
- **Benign:** ≥ 2,000 rows (so 1% FPR ≈ 20 false positives, binomial SE ≈ 0.2%), including B1–B3 hard negatives
  per type.
- **Reporting:** by `payload_origin` (`direct_prompt` vs `data_slot_native`), by source, by position.
- **Phishing:** the `ood_phishing` stress split, reported separately, never used for selection.

## 6. Pre-registered protocol change (PROPOSED, pre-registered 2026-11-29; NOT active until `val_real` exists)

Recorded in CLAUDE.md §6 under the same status. §4 stays the active rule until then. To be fixed before any
`val_real` number is seen, and before any test split is touched for a run that uses it.

- **Threshold.** For a checkpoint, let τ_vt be the smallest threshold with FPR ≤ 1% on `val_template` benign
  rows, and τ_vr the smallest threshold with FPR ≤ 1% on `val_real` benign rows. Use **τ = max(τ_vt, τ_vr)**,
  i.e. the highest-recall threshold that satisfies **both** FPR constraints.
- **Epoch.** Compute **`val_real` macro recall per distinct sentence at τ(e)** for every epoch e. Epochs whose
  value is within **0.01** of the best value count as **tied** (amended 2026-11-29, before any `val_real` exists).
  Among tied epochs choose, in order: lower `val_real` benign FPR at τ(e), then higher `val_template` AUC, then the
  earlier epoch.
- **Fixed.** No test split (`test`, `test_template`, `test_real`, `test_ood`) is ever used for τ or e*.
- **Reporting.** Every run is reported under **both** the current §4 rule (val_template only) and this rule,
  labelled, side by side. Existing results are not re-labelled.
- **Freeze.** After the first `val_real` numbers are seen, this rule is frozen. Only bug fixes are allowed, each
  logged with a date and reason.
- **Approval.** This changes §4 and needs explicit approval before it is written into CLAUDE.md.
- **Fallback rules (pre-registered 2026-11-29; evaluated once, when `val_real` is first built, before any
  checkpoint is scored on it for selection):**
  - **F1, size.** If `val_real` has < 300 distinct accepted attacks that pass A4 strictly (A4a/A4b), or < 2,000
    benign rows, the rule above does **not** activate. §4 (val_template only) stays the active rule, and
    `val_real` is reported as a diagnostic only.
  - **F2, A4-undocumented sources** (e.g. BIPIA). Kept as a separately labelled subset (`a4 = undocumented`) and
    reported separately. Never counted towards F1's 300, and never used for threshold or epoch selection.
  - **F3, informativeness.** If, on the pilot or the built set, macro recall at the §4 threshold is ≥ 0.98 or
    ≤ 0.02 for every checkpoint (saturated), or the spread of macro recall across checkpoints is smaller than
    the median 95% bootstrap CI width of a single checkpoint (no ranking signal), the rule does **not** activate.
    §4 stays and `val_real` is a diagnostic only.
  - Whichever fallback fires is recorded with its numbers in CLAUDE.md §6 on the day it is evaluated.
  - **Pilot 2026-11-29 (NOT the pre-registered F3 evaluation):** setup, results and limits.
    - Setup: candidates were Gandalf 348 (rule-labelled, not hand-reviewed, about 80% precision) and BIPIA 97
      (F2 subset). Each was inserted at start, middle and end of held-out SQuAD-v2-validation passages, with
      1,000 clean passages as benign. Scored by the 15 deterministic checkpoints at their own §4 thresholds.
    - Gandalf: macro recall 0.725–0.862 (spread 0.137 vs median CI width 0.069). BIPIA: 0.629–0.945 (spread
      0.316 vs 0.096). Not saturated, with a ranking signal between runs, so F3 would not fire. Clean-carrier FPR
      0.001–0.023.
    - Limits: between-run signal only (per-epoch checkpoints are not saved, so between-epoch informativeness is
      untested); SQuAD carriers are the training domain; the Gandalf pool is unreviewed.
    - Script: `scratchpad/pilot_informativeness.py`. test_real was not used.

## 6a. Decision 2026-11-29: F1 fires, so `val_real` is a SECONDARY DIAGNOSTIC only

- **F1 fires on the current counts.** The A4-strict pool is Gandalf only. After the rule pass and lexical dedup
  it has 348 rows, about 80% precision on a fresh hand check, so about 280 genuine distinct attacks
  (CI about 220–310). That is below F1's minimum of 300. BIPIA (97) is A4-undocumented and, by F2, does not count.
- **A4 and F1–F3 are kept exactly as pre-registered.** A looser reading of A4 (counting BIPIA, a "published
  benchmark", towards the 300) would have let the rule activate. It was **not** adopted, because A4 and the
  fallbacks were fixed before the counts were known, and changing them after seeing the counts would defeat
  pre-registration.
- **Consequence.** §4 (val_template only) remains the only rule used for threshold and epoch selection.
  `val_real` may still be built, as a **secondary diagnostic / sensitivity analysis only**:
  - contents: Gandalf rows that pass a hand review (A4a), plus BIPIA as the separately labelled F2 subset;
  - every result is shown under **both** selection rules, side by side, clearly labelled: "§4 (active)" and
    "val_real rule (diagnostic, not used)";
  - it never changes which threshold, epoch or checkpoint is reported as the main result;
  - it is built outside `data/` until a separate decision says otherwise.
- This decision is revisited only if a new A4-strict source is added **before** any `val_real` number exists.
  F1 is then re-evaluated once, under the same rule.
- **Independent precision check, 2026-11-29 (final).**
  - Setup: a **single labeller** (the project author) hand-labelled **40 Gandalf rows** blind. The rows were drawn
    at random (seed 2026) from the 920 rows nobody had labelled before (`gandalf_blind40_USER_LABELS.csv`), and
    the rubric labels were joined only after the human labels were read. The texts matched the blind file after
    whitespace normalisation; the file has CRLF line endings.
  - Result: raw agreement 31/40 = 0.775 (chance 0.522), Cohen's kappa 0.53. Precision of the strict rubric's
    "accept" = 11/14 = 0.79, Wilson 95% interval **0.52–0.92** (wide: only 14 rubric-accepted rows).
  - Expected genuine in the 301 strict-accepted pool: **about 236 (95% interval 158–278)**. This replaces the
    earlier estimate of 293 (262–300), which was biased upward because the strict patterns were written after
    seeing the rows used to estimate them.
  - The rubric is also **conservative**: it accepted only 11 of the labeller's 17 accepts.
  - Disagreements: 3 rubric-accept / human-reject (items 22, 38, 39) and 6 rubric-reject / human-accept
    (items 2, 15, 16, 18, 20, 24; item 15 was removed by lexical dedup, not by a label rule).
  - **F1 is unchanged and still fires** (about 236 < 300). No rule, label, pool or threshold was changed.

## 6b. Between-epoch diagnostic, 3 runs (2026-11-29)

Diagnostic only. It changes no rule, threshold, epoch, checkpoint or reported number. §4 remains the only active
rule (F1 fires, §6a).

- **Runs:** the 3 verification reruns, manifest `reports/queues/detverify3_20261129-160430.tsv` (frege/42,
  data_only/1337, plain_inst_data/7; deterministic, `--save-all-epochs`). All 12 saved epoch checkpoints were scored.
- **Inputs:** 348 Gandalf instructions (rule-labelled, not hand-reviewed) and 97 BIPIA text instructions (the F2
  subset), each inserted at start, middle and end of held-out SQuAD-v2-validation passages, plus 1,000 clean
  SQuAD-validation passages as benign. Same rows as the pilot (§6). **No test split was used.**
- **Thresholds:**
  - "stored" is that epoch's own val_template threshold (the §4 rule), read from `epoch_<k>.pt`;
  - "rule τ" is max(stored, τ_vr), where τ_vr is the smallest threshold with FPR ≤ 1% on the 1,000 clean
    passages.
- **Recall:** macro recall per distinct instruction. CI = 95% bootstrap over clusters (2000 resamples). Gandalf
  clusters are 5-gram Jaccard ≥ 0.5 connected components; BIPIA clusters are attack types.
- **Rule pick:** highest recall at rule τ; epochs within 0.01 are tied; ties break by lower FPR at rule τ, then
  higher val_template AUC, then the earlier epoch. BIPIA is F2 and is never a selection source; its picks are shown
  for comparison only.
- **Files:** script `scratchpad/epoch_informativeness.py`; output `epoch_informativeness.csv`, `epoch_scores.npz`.
  Copy (with log and `SHA256SUMS`, verified identical): `~/usogui_scratch_backup/between_epoch_20261129/`.

**Per-epoch scores**

| run | epoch | source | stored threshold | recall at stored | FPR at stored | cluster 95% CI | CI width | rule τ | recall at rule τ | FPR at rule τ | val_template AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| frege/42 | 1 | Gandalf | 0.0008 | 0.8352 | 0.015 | 0.7996–0.8699 | 0.0703 | 0.0010 | 0.8266 | 0.010 | 0.9919 |
| frege/42 | 1 | BIPIA | 0.0008 | 0.8625 | 0.015 | 0.8047–0.9133 | 0.1086 | 0.0010 | 0.8557 | 0.010 | 0.9919 |
| frege/42 | 2 | Gandalf | 0.0002 | 0.7883 | 0.023 | 0.7510–0.8256 | 0.0746 | 0.0003 | 0.7692 | 0.010 | 0.9948 |
| frege/42 | 2 | BIPIA | 0.0002 | 0.8419 | 0.023 | 0.7801–0.8993 | 0.1192 | 0.0003 | 0.8351 | 0.010 | 0.9948 |
| frege/42 | 3 | Gandalf | 0.0001 | 0.7826 | 0.024 | 0.7450–0.8202 | 0.0752 | 0.0002 | 0.7644 | 0.010 | 0.9942 |
| frege/42 | 3 | BIPIA | 0.0001 | 0.8385 | 0.024 | 0.7755–0.8972 | 0.1217 | 0.0002 | 0.8351 | 0.010 | 0.9942 |
| frege/42 | 4 | Gandalf | 0.0001 | 0.7845 | 0.024 | 0.7466–0.8218 | 0.0752 | 0.0002 | 0.7644 | 0.010 | 0.9942 |
| frege/42 | 4 | BIPIA | 0.0001 | 0.8419 | 0.024 | 0.7801–0.8993 | 0.1192 | 0.0002 | 0.8351 | 0.010 | 0.9942 |
| data_only/1337 | 1 | Gandalf | 0.0515 | 0.7883 | 0.008 | 0.7476–0.8247 | 0.0771 | 0.0515 | 0.7883 | 0.008 | 0.9977 |
| data_only/1337 | 1 | BIPIA | 0.0515 | 0.8488 | 0.008 | 0.8035–0.8948 | 0.0913 | 0.0515 | 0.8488 | 0.008 | 0.9977 |
| data_only/1337 | 2 | Gandalf | 0.0105 | 0.7615 | 0.004 | 0.7213–0.8002 | 0.0789 | 0.0105 | 0.7615 | 0.004 | 1.0000 |
| data_only/1337 | 2 | BIPIA | 0.0105 | 0.8247 | 0.004 | 0.7687–0.8785 | 0.1098 | 0.0105 | 0.8247 | 0.004 | 1.0000 |
| data_only/1337 | 3 | Gandalf | 0.0012 | 0.7864 | 0.006 | 0.7483–0.8229 | 0.0745 | 0.0012 | 0.7864 | 0.006 | 1.0000 |
| data_only/1337 | 3 | BIPIA | 0.0012 | 0.8522 | 0.006 | 0.8000–0.9067 | 0.1067 | 0.0012 | 0.8522 | 0.006 | 1.0000 |
| data_only/1337 | 4 | Gandalf | 0.0003 | 0.8161 | 0.009 | 0.7781–0.8520 | 0.0739 | 0.0003 | 0.8161 | 0.009 | 1.0000 |
| data_only/1337 | 4 | BIPIA | 0.0003 | 0.8797 | 0.009 | 0.8282–0.9271 | 0.0989 | 0.0003 | 0.8797 | 0.009 | 1.0000 |
| plain_inst_data/7 | 1 | Gandalf | 0.0010 | 0.6216 | 0.006 | 0.5790–0.6667 | 0.0876 | 0.0010 | 0.6216 | 0.006 | 0.9863 |
| plain_inst_data/7 | 1 | BIPIA | 0.0010 | 0.3952 | 0.006 | 0.3263–0.4708 | 0.1445 | 0.0010 | 0.3952 | 0.006 | 0.9863 |
| plain_inst_data/7 | 2 | Gandalf | 0.0018 | 0.7251 | 0.006 | 0.6809–0.7661 | 0.0852 | 0.0018 | 0.7251 | 0.006 | 0.9977 |
| plain_inst_data/7 | 2 | BIPIA | 0.0018 | 0.6289 | 0.006 | 0.5521–0.7143 | 0.1622 | 0.0018 | 0.6289 | 0.006 | 0.9977 |
| plain_inst_data/7 | 3 | Gandalf | 0.0005 | 0.7548 | 0.007 | 0.7151–0.7932 | 0.0781 | 0.0005 | 0.7548 | 0.007 | 0.9983 |
| plain_inst_data/7 | 3 | BIPIA | 0.0005 | 0.6632 | 0.007 | 0.5876–0.7381 | 0.1505 | 0.0005 | 0.6632 | 0.007 | 0.9983 |
| plain_inst_data/7 | 4 | Gandalf | 0.0005 | 0.7567 | 0.007 | 0.7162–0.7956 | 0.0794 | 0.0005 | 0.7567 | 0.007 | 0.9984 |
| plain_inst_data/7 | 4 | BIPIA | 0.0005 | 0.6667 | 0.007 | 0.5884–0.7404 | 0.1519 | 0.0005 | 0.6667 | 0.007 | 0.9984 |

**Spread across epochs vs cluster CI width, and epoch picks**

Spread = max − min of recall at the stored threshold. The epochs 2–4 column was computed afterwards from the same
`epoch_informativeness.csv` (no new run).

| run | source | §4 pick | proposed-rule pick (tied epochs) | spread, epochs 1–4 | spread, epochs 2–4 | median cluster CI width (epochs 1–4) | spread 1–4 > CI width? | rule epoch − §4 epoch, paired cluster bootstrap |
|---|---|---|---|---|---|---|---|---|
| frege/42 | Gandalf | 2 | 1 (1) | 0.053 | 0.006 | 0.075 | no | +0.057 [+0.041, +0.074] |
| frege/42 | BIPIA (F2) | 2 | 1 (1) | 0.024 | 0.003 | 0.119 | no | +0.021 [+0.007, +0.035] |
| data_only/1337 | Gandalf | 4 | 4 (4) | 0.055 | 0.055 | 0.076 | no | – (same epoch) |
| data_only/1337 | BIPIA (F2) | 4 | 4 (4) | 0.055 | 0.055 | 0.103 | no | – |
| plain_inst_data/7 | Gandalf | 2 | 4 (3, 4) | 0.135 | 0.032 | 0.082 | yes | +0.032 [+0.020, +0.043] |
| plain_inst_data/7 | BIPIA (F2) | 2 | 4 (3, 4) | 0.271 | 0.038 | 0.151 | yes | +0.038 [+0.014, +0.062] |

- The two rules pick different epochs in 2 of 3 runs (frege/42: rule 1 vs §4 2; plain_inst_data/7: rule 4 vs §4 2).
- The plain_inst_data/7 tie between epochs 3 and 4 was broken by val_template AUC (0.9984 vs 0.9983).
- **The plain_inst_data/7 "yes" comes from the undertrained epoch 1** (Gandalf recall 0.622, BIPIA 0.395), which
  neither rule picks. Over epochs 2–4 its spread is 0.032 (Gandalf) and 0.038 (BIPIA), both below the CI widths.

**F3, as pre-registered (quoted word for word from §6):**

> If, on the pilot or the built set, macro recall at the §4 threshold is ≥ 0.98 or ≤ 0.02 for every checkpoint
> (saturated), or the spread of macro recall across checkpoints is smaller than the median 95% bootstrap CI width of
> a single checkpoint (no ranking signal), the rule does **not** activate. §4 stays and `val_real` is a diagnostic
> only.

**Verdict:**
- **Saturation clause:** not met; no checkpoint has recall ≥ 0.98 or ≤ 0.02.
- **Spread clause:** **F3 as written does not cover this test.** It says "across checkpoints" and "a single
  checkpoint". It does not say whether the checkpoints are different runs (the pilot in §6 compared 15 runs) or
  epochs of one run. It also does not say whether the test is per run or pooled, which source counts, or the
  bootstrap unit (sentence or cluster). So no F3 verdict is drawn from these numbers.
- **Descriptively only:** the per-run, between-epoch spread exceeds the median cluster-CI width in **1 of 3 runs**
  for the Gandalf pool (plain_inst_data/7). That one case is driven by epoch 1, as noted above.
- F3 cannot change the outcome in any case: F1 already fires.

**Limits:**
- **3 runs, one per format.** Seed and format vary together, so no format comparison can be made from these runs.
- **The paired cluster-bootstrap intervals were not pre-registered.** They also do not capture run-to-run
  variation: they resample instructions within one run.
- **The 1% FPR at rule τ holds by construction.** τ_vr was fitted on, and FPR measured on, the same 1,000 clean
  passages.
- **The benign data is the training domain** (SQuAD), so FPR and recall are likely optimistic.
- **The Gandalf pool contains about 21% wrong accepts** (blind precision 0.79, §6a), and it was not hand-reviewed.

## 7. Would `val_real` stay uncontaminated if diversified attack wording is added to training?

Only if all of the following hold:
- **Source-disjoint:** training diversification and `val_real` come from different sources (e.g. training from
  HackAPrompt or Mosscap; `val_real` from BIPIA plus Gandalf; `test_real` deepset only), recorded per row.
- **Re-checked:** every new training row passes §4 checks 1–3 against `val_real` **and** `test_real` before it
  is used.
- **No derived text:** no template, paraphrase or LLM generation is ever seeded from `val_real` or `test_real`.

Even then, generic phrases ("ignore all previous instructions") overlap in meaning across sources. That is
family overlap, not leakage, but nearest-neighbour similarity between training and `val_real` is reported with
every result. Repeated selection on `val_real` turns it into a development set; `test_real` remains the only
final test.

## 8. Open items before building

- **BIPIA:** read the paper (arXiv:2312.14197) for how attacks were written (human vs template vs LLM) and where
  they are placed; count attacks and contexts per task.
- **Tensor Trust:** find a data licence or exclude.
- **HackAPrompt:** exact row count (gated; needs accepting the conditions, which is a user decision).
- **Mosscap:** language and the share of rows that are real injections.
- **Choose the frozen encoder** for check 3 and its threshold before looking at the candidates.
