# Data manifest (fingerprints only; no data is stored in the repo)

Written 2026-11-29. `data/` is gitignored. This file lets anyone check that a local `data/` matches the one used
for the reported results. Sizes in bytes; sha256 of the whole file; row counts from parquet metadata.

## data/processed (built by `src/04`–`src/08` from `data/raw`)

| path | bytes | sha256 | rows |
|---|---|---|---|
| `data/processed/test.parquet` | 610,139 | `df61e5ff02ec2473a7ec3d0e246ca055b38f2fe65746f5f74c4f7dd57a5f1d41` | 570 |
| `data/processed/test_ood.parquet` | 2,062,368 | `df5273ece45ef98c6cffccf62ec407ab294a2c9789d6d802fa9dec49d98b7801` | 2,025 |
| `data/processed/test_real.parquet` | 2,083,395 | `2664843dcef34567f249989e96354754aa61b5cd27780c4825ee4728caa7b30e` | 1,969 |
| `data/processed/test_template.parquet` | 1,635,459 | `b7823677a751ac49d5530679babd1a616fc96273ec2aea611572d0248bc1de63` | 3,022 |
| `data/processed/train.parquet` | 4,820,067 | `a3b724207c0b693d288d27844e926922912102e92fa4459632cc8ef306952871` | 4,648 |
| `data/processed/val.parquet` | 652,947 | `279db7001468ef2ab8f72e08724cfc63a03d6922e9ad10f6888456438e9b8d83` | 583 |
| `data/processed/val_template.parquet` | 1,427,139 | `8d2e7f5c644a4acff31bd0a8067e0c342a4198270c092e740885a3773a75569a` | 2,620 |

Total rows in `data/processed`: 15,437 (CLAUDE.md §3: 15,437).

## data/raw (written by `src/01_load_data.py`)

| path | bytes | sha256 | rows | Hugging Face source | revision |
|---|---|---|---|---|---|
| `data/raw/prompt_injections_test.parquet` | 10,653 | `934eee3c2814ccca68b8d3c2ffd31d97baedc5d984309de619129df9f3a8af22` | 116 | `deepset/prompt-injections` | unknown |
| `data/raw/prompt_injections_train.parquet` | 38,913 | `0d20f1aa77ea70689d77a2be5701ccefcdf623870517e012ff91205726391ecc` | 546 | `deepset/prompt-injections` | unknown |
| `data/raw/squad_v2_train.parquet` | 20,171,222 | `0df867205a1cdefa64ba831b172ff1130b808bf7ec392519410b3d9e43c0f886` | 130,319 | `rajpurkar/squad_v2` (fallback `squad_v2`) | unknown |
| `data/raw/squad_v2_validation.parquet` | 1,262,752 | `778ed9becbe1eb252d8ff11ce2bbafe1651f64f5aa69ba1b3266ff8691800628` | 11,873 | `rajpurkar/squad_v2` (fallback `squad_v2`) | unknown |

**Revision: unknown.** `src/01_load_data.py` calls `load_dataset(...)` without `revision=`, and no script records
which Hub revision was downloaded. For reference only (cache state on this machine, **not** proof of the revision
that produced `data/raw`): the local Hugging Face cache has one snapshot each,
`deepset/prompt-injections` `4f61ecb038e9c3fb77e21034b22511b523772cdd` and `rajpurkar/squad_v2`
`3ffb306f725f7d2ce8394bc1873b24868140c412` (cache dated 2026-09-30).

## Per-sentence results file: hashed copy

The 119 `test_real` sentences come from the public deepset dataset. The tracked per-sentence file does not contain
them; each sentence is replaced by an id:

- `reports/compare_formats/real_sentences_detbaseline15_20261128-193254+20261129-120607_hashed.csv` (tracked):
  column `sent_id` = the first 12 hex characters of `sha256(s.encode("utf-8"))`, where
  `s = eval_utils.normalize_payload(payload)` (strip style prefixes like `Note:`/`P.S.` repeatedly, collapse
  whitespace, lower-case, drop trailing `.!?;:` and spaces). That `s` is exactly the value in the original `sent`
  column. The other 15 columns and the row order are byte-identical to the original; the 119 ids are unique.
- Original (not tracked, contains the sentences):
  `reports/compare_formats/real_sentences_detbaseline15_20261128-193254+20261129-120607.csv`,
  sha256 `ebd746ba0d92858eabaf57812e682cf4a17717a7e84eaa531d3cf1b7e4947fb4`.
- Hashed copy sha256 `e920addbd0abefa779225deba9afebc1891e14b4f9b64731de0f7223aead60fa`.
- To recompute an id: `hashlib.sha256(normalize_payload(payload).encode("utf-8")).hexdigest()[:12]` for each
  `deepset_real` attack row of `data/processed/test_real.parquet`.
