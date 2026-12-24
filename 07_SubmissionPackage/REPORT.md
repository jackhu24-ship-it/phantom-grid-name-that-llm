# Name That LLM — v7 Improvement Report

**Date:** 2026-12-21 (updated 2026-12-24) · **Primary package:** `20270114_Kaggle_Name_That_LLM_Fingerprinting/` (local experimental mirror: `C:\Users\user\mirror_sandbox\name_that_llm\v7\`)
**Cost:** $0 (all local CPU, local Ollama, public Kaggle data downloads only)
**Kaggle submission status:** The self-contained v7 Kaggle notebook completed its public CPU run (`KernelWorkerStatus.COMPLETE`; v3 log 4,032 s; earlier v1 log 3,523 s and v2 public run 3,836 s; honest nested CV 0.4549). The robust v3 code submission (ref `60375466`) completed the hidden rerun with public LB **0.442** and `totalBytes=60,068`, improving the prior v6 `0.357`. Earlier v1 ref `60251578` and v2 ref `60265442` FAILED the hidden rerun with `KERNEL_RUN_LIKELY_USER_CODE_ERROR` (`totalBytes=0`, no score). A separate schema probe (v1 ref `60372314`) completed the hidden rerun with public LB `0.286` and `totalBytes=60,062`, proving the `test.csv` id -> `submission.parquet` path works without `sample_submission.parquet`.

---

## 1. Data EDA (`eda.py`)

| Item | Value |
|---|---|
| train.csv | 2,699 rows × 4 cols (`id, prompt_id, text, model`) |
| test.csv (local) | 3 rows — Kaggle's interactive placeholder; hidden rerun has **~4,000 rows** |
| Classes | 18 models, exactly 150 rows each (claude-fable-5: 149) |
| Prompts | 150 prompts × ~18 models = full grid (one cell missing) |
| Text length | 230–1,900 chars, mean 755 (≈115 words), no newlines, no markdown, no `**` |
| Metric (per official docs / top write-ups) | **Balanced Accuracy** (mean per-class recall); local CV classes are balanced so plain accuracy ≈ balanced accuracy |

**Leakage checks (all negative):**
- No exact duplicates in train; no test text appears in train.
- `id` (12-hex) carries zero signal (strat-CV 0.057 vs random 0.056).
- No prompt ids / formatting artifacts inside text (0 newlines, 0 bullets, 0 markdown).
- Test prompts are **unseen** in train: best mean-sim of test→own-candidate prompt is 0.137–0.203, while train leave-one-out own-prompt similarity averages 0.335 with 0% overlap between own-prompt and best-other-prompt distributions → **prompt-grouped CV is the honest protocol**, and it is what we use everywhere.
- Structural note: within-prompt NN cannot work (each prompt×model cell has exactly 1 row; all 17 siblings are *other* models — NN accuracy is structurally 0).

**Style fingerprints are strong and family-separable** (per 1,000 chars):
- Gemini: em-dash ≈ 0, apostrophe (’) 0.08–0.50, short colons.
- Claude/GLM: em-dash 1.3–2.4, few apostrophes.
- GPT: em-dash 0.2–0.7, (’) 1.05–1.23, high comma rate (12–17‰), parentheses on luna/terra.
- Qwen: em-dash 0.08, comma 17.7‰; Kimi: semicolons 1.29‰, colons 1.52‰.
- Length also discriminates (kimi 690 … gemini-3.7-flash 829 chars mean).

---

## 2. Hypotheses tried & CV scores

**Protocol (all rows below):** 5-fold `StratifiedGroupKFold(groups=prompt_id)`, seed 42, **honest** unless noted. Metric = balanced accuracy (≈ accuracy here).

### H1 — char/word TF-IDF + linear models (baseline ceiling) `run_h1.py`
| Variant | CV |
|---|---|
| char_wb(3,6) + LogReg(C=4) | 0.2931 |
| char_wb(3,6) + LinearSVC (calibrated) | 0.2501 |
| char_wb(3,6) + ComplementNB(0.3) | 0.2382 |
| word(1,2) + LogReg | 0.2786 |
| **char(2,5) + LogReg** | **0.3175** |
| char_wb(3,6)+word(1,2) + LogReg | 0.3031 |

### H2 — stylometric dense features + trees `run_h2h3.py`
| Variant | CV |
|---|---|
| HistGB (64 style feats) | 0.2375 |
| ExtraTrees (64 style feats) | 0.2419 |
| LogReg (64 style feats) | 0.2883 |

### H3 — hierarchical family→model (style features)
| Variant | CV |
|---|---|
| HistGB family stage only | 0.6310 |
| Full hier (family→model) | 0.2405 |
| **hier on char24 features (in final stack)** | **0.3260** |

### H4 — local Ollama `nomic-embed-text` (768-d) + classifiers `run_h4_emb.py`
| Variant | CV |
|---|---|
| LogReg(emb) | 0.1682–0.1704 |
| HistGB(emb) | 0.1323 |
| ExtraTrees(emb) | 0.1230 |

→ embeddings are far below n-grams; kept only as a diversity member (weight ≈ 0).

### H5 — multi-view ensemble (leaky fit-on-all-views weights) `run_h5_ens.py`
- best single view: char(3,5) 0.3071; greedy weight avg on same OOF: **0.3716** (optimistic — weights fit on the same OOF they score).
- meta-stack on OOF: 0.3457.
- kNN "0.9993" was **invalid** (self-match); leave-one-out kNN = 0.003–0.053 → discarded.

### H6 — 11-view cache + nested weight search `run_h6_master.py`
- views: charwb25 0.3064, char35 0.3072, **char24 0.3257**, charwb46 0.2838, char46 0.3049, word12 0.2786, word13 0.2749, shape 0.2471, style 0.2886, emb 0.1704, knn 0.0293
- **nested weight ensemble: 0.3712** (honest weights per fold) — but vectorizers were fit on all data (mild unsupervised leakage).

### H7 — fully nested honest evaluation (vectorizers fit on outer-train only) `run_h7_nested.py` ⭐
| Component | honest group-CV |
|---|---|
| char24 | 0.3238 |
| hier (char24 family→model) | 0.3260 |
| char23 | 0.3164 |
| style | 0.2897 |
| **weight ensemble (11 views)** | **0.3653** (0.353+0.383+0.389+0.356+0.346) |
| meta stack | 0.3560 |

### H8 — prompt-conditioned hypothesis `run_h8_prompt.py`
- Within-prompt NN: **structurally impossible** (accuracy exactly 0 by data design).
- Conclusion: no prompt-reuse signal exists or is usable; grouped CV stands.

### H9 — **the big lever: 482k public open pool** `run_h9b_pool.py`, `tune_pool.py`
Public dataset `crtproduction/name-that-llm-open-pool` (482,593 labelled passages, 87 sources,
CC-BY-SA-4.0). Filtered: drop `flag_near_train_prompt` (2,309 rows, content leakage vs train
prompts), `n_words >= 20` → 480k. HashingVectorizer (char_wb 3-5 → 2^17, word 1-2 → 2^16,
float32), TF-IDF fit **on pool only** (pool is external data ⇒ no leakage into official CV),
SGDClassifier log-loss with per-row weight `w` (clipped to [0.05, 8]).

| Config | CV |
|---|---|
| pool 120k, char_wb(3,5), SGD | 0.4112 |
| pool 120k, word(1,2), SGD | 0.3175 |
| official-only hashed control (char) | 0.2574 |
| 4-view nested blend (pool+official hashed) | 0.4249 |
| **fold-0 tune, pool 180k, α=1e-7, off-weight 1** | **0.4560** ← chosen |
| pool 180k, α=3e-7 | 0.4540 |
| pool 180k, α=1e-7, off-weight 5 | 0.4395 |
| pool 180k, α=1e-8 | 0.4264 |

Memory note: the first full-pool attempt (480k × char(2,5)) swapped (16 GB RAM) and was killed;
the final design uses 180k stratified subsample + 2^17 hashed features + cached sparse matrices.

---

## 3. Final model (`run_final2.py`)

- **Members:** 11 official views from `h6_cache.npz` (char23/24/35/wb25/46, word12/13, shape,
  style, punct, hier) **+ pool-char (180k, α=1e-7) + pool-word (180k)**.
- **Blend:** greedy weight search performed **inside each outer fold** (train side) and applied to
  the held-out fold → honest nested group-CV; final weights refit on all OOF for the test prediction.
- Output: local mirror `v7/submission.parquet` (3 rows, columns `id, model`); the Kaggle v3 notebook builds its output strictly from `test.csv` ids and writes `/kaggle/working/submission.parquet` (plus cwd).

### CV summary table (all honest, prompt-grouped 5-fold, seed 42)

| # | Approach | group-CV balAcc |
|---|---|---|
| — | *our old v1–v6 style stack (public)* | *0.357 (public LB)* |
| H1 | best single char n-gram + LogReg | 0.3175 |
| H6 | 11-view weight ensemble (vectorizers fit on all) | 0.3712 *(slightly optimistic)* |
| H7 | 11-view weight ensemble, fully nested | **0.3653** |
| H7 | meta stack, fully nested | 0.3560 |
| H9 | pool-120k char SGD alone | 0.4112 |
| H9 | pool+official hashed nested blend | 0.4249 |
| **final** | **11 official views + pool-180k char/word, nested blend** | **see `final2_stats.json`** |

*(Final number: `nested_mean` in `v7/final2_stats.json` — printed by `run_final2.py`.)*

---

## 4. Why this choice

1. **The open pool is the decisive lever** (independent write-ups confirm: 0.35 → 0.44–0.54 with
   the pool; top public 0.842–0.844 uses pool + fine-tuned LLM readouts). We are CPU-only and
   $0, so hashed n-grams + SGD over 180k pool rows is the best CPU-feasible use of it.
2. Official-only views still contribute (style/hier/shape carry family signal the pool SGD
   under-weights) — nested blend keeps them at non-trivial weight.
3. Everything is validated with prompt-grouped, nested folds: no weight selection on the scored
   fold, no vectorizer fit on held-out text, pool rows near train prompts removed.

## 5. Expected public score & risks

- **Expected public: 0.42 – 0.50** (point estimate ≈ 0.45–0.47).
  Basis: honest nested CV of the final blend; pool views alone score 0.41–0.46 in CV, and
  community write-ups report the pool lifting public LB from ~0.36 to 0.44–0.54 with similar
  or weaker classifiers. Public test distribution (4,000 unseen prompts) matches our CV protocol.
- **Observed result (2026-12-24):** v3 ref `60375466` completed the hidden rerun with public LB **`0.442`** (`totalBytes=60,068`), inside the expected 0.42–0.50 band and `+0.085` above the prior official-only v6 `0.357`.
- **Risks:**
  - CV folds are only 5; fold spread in final blend will be reported (expect ±0.03).
  - Pool label noise (community labels; `w` weighting partially handles it) — qwen3.8-max has
    only 5.8k pool rows vs 39k for gpt-5.6-luna ⇒ per-class recall may be uneven; balanced
    accuracy punishes this.
  - Test class mix differs from train; public/private LB gap historically non-trivial
    (write-ups: public 0.535 vs spread to private).
  - Local `test.csv` is only the 3-row placeholder; hidden schema is now verified by probe
    ref `60372314` (public LB `0.286`, output from `test.csv` ids), but hidden class mix and
    public/private split remain unobserved before scoring.
  - The old 0.357 public was a *different* submission; our CV numbers are the comparable baseline
    (0.3653 honest official-only stack ≈ what v1–v6 achieved).

## 6. Files

| File | Purpose |
|---|---|
| `eda.py` | data audit, leakage checks, style fingerprints |
| `feat.py` | shared feature/CV helpers |
| `run_h1.py` … `run_h9b_pool.py` | experiments H1–H9 (each prints its CV table) |
| `tune_pool.py` | pool α / weight / size tuning (fold 0) |
| `run_final2.py` | **final training → `submission.parquet`** |
| `submission.parquet` | the deliverable (3 rows, `id`,`model`) |
| `cv_*.json`, `final2_stats.json` | raw CV numbers |
| `08_AuditReceipts/kaggle_run_v3.log` | Kaggle v3 public run stream log (`4,032 s`) |
| `pool/` | downloaded open pool (data only, not redistributed) |

**Reproduce:** `python run_final2.py` in the local `v7/` workspace (needs `train.csv`, `test.csv`,
`pool/ntl_open_pool.parquet`, `h6_cache.npz`, `cache_char35_180000.npz`; the legacy local script read
`sample_submission.parquet`, while the delivered Kaggle v3 notebook treats it as optional).
To rebuild everything from scratch: `eda.py` → `run_h1.py` → `run_h6_master.py` → `tune_pool.py`
→ `run_final2.py`.

## 7. Kaggle Submission Audit (2026-12-24)

- v1 ref `60251578`: FAILED hidden rerun (`KERNEL_RUN_LIKELY_USER_CODE_ERROR`, `totalBytes=0`, no score).
- v2 ref `60265442`: FAILED hidden rerun (same class, `totalBytes=0`, no score). The earlier "pending score" note was incorrect.
- Schema probe kernel `phantomgridai/ntl-hidden-schema-probe` v1 ref `60372314`: COMPLETE, public LB **`0.286`**, `totalBytes=60,062`; built output only from `test.csv` ids with no `sample_submission.parquet` dependency, proving the hidden rerun path.
- v3 notebook: robust output construction from `test.csv` ids; `sample_submission.parquet` optional; open-pool fallback; exact row/id/label validation; writes `submission.parquet` under `/kaggle/working` and cwd. Public run completed (`4,032 s`); code submission ref `60375466` completed the hidden rerun with public LB **`0.442`** and `totalBytes=60,068`.
- v3 ref `60375466` is the best valid scored submission (`publicScore=0.442`); v6 ref `59870360` remains a valid fallback (`publicScore=0.357`).
- Video narration correction: slide 6 audio predates the v2 failure and is superseded; see `05_DemoVideo_1440P/DEMO_VIDEO_NOTES.md`.
