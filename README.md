# Name That LLM Fingerprinting (v7)

> **Kaggle Community Competition ($50,000)** - Multi-scale stylometry, TF-IDF views, and open-pool hashed SGD ensemble.
> Solo submission by **Jack Hu** | Zero-cost CPU-only pipeline (`$0.00`) | Deadline `2027-01-14 23:59 UTC`

> **Revision note (2026-12-24, v0.2.0 → v0.2.1)**: Populated the previously empty demo drawer with a 7-slide, 143 s narrated 2K QHD (2560x1440) demo video (`05_DemoVideo_1440P/name_that_llm_v7_demo_1440p.mp4`) and `DEMO_VIDEO_NOTES.md`; release `name_that_llm_v7_v0.2.1.zip` supersedes `v0.2.0` (7-slide, 1280x720 video) and `v0.1.0`, both kept under `10_Releases/historical/`.
> **Revision note (2026-12-24, v0.2.1 → v0.2.2)**: Published the 7-slide, 143 s 2K QHD demo to YouTube at https://youtu.be/45ghckAtSyU , documented the Kaggle `v7` hidden-rerun failure honestly, prepared the robust `v3` notebook (no required `sample_submission.parquet`; output built only from `test.csv` ids), added explicit **Key Features** and **Roadmap** sections, and rebuilt the release archive `10_Releases/name_that_llm_v7_v0.2.2.zip` (superseding `v0.2.1`, kept under `10_Releases/historical/`). A hidden-rerun schema probe (ref `60372314`) scored `0.286`, confirming the `test.csv` -> `submission.parquet` path; v3 public run and submission follow. Slide 6 of the earlier video audio predates the v2 failure; see `05_DemoVideo_1440P/DEMO_VIDEO_NOTES.md` for the correction.
> **Revision note (2026-12-24, v0.2.2 → v0.2.3)**: Recorded the completed `v3` public run (`4,032 s`) and hidden-rerun result: code submission ref `60375466` COMPLETE, public LB **`0.442`**, `totalBytes=60,068` (up from v6 `0.357`), with `08_AuditReceipts/kaggle_run_v3.log`; rebuilt final archive `10_Releases/name_that_llm_v7_v0.2.3.zip` (superseding `v0.2.2`, kept under `10_Releases/historical/`).

![Name That LLM v7 Cover](03_CoverImage_16x9/cover_16x9.png)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Key Results](#key-results)
- [Architecture](#architecture)
- [How the Pipeline Works](#how-the-pipeline-works)
- [Quick Start](#quick-start)
- [Repository Structure (10-Drawer Standard)](#repository-structure-10-drawer-standard)
- [Verification & Evidence](#verification--evidence)
- [Security & Compliance](#security--compliance)
- [Submission & Links](#submission--links)
- [Roadmap](#roadmap)
- [Credits](#credits)

---

## Overview

`Name That LLM` challenges entrants to classify text passages into **18 LLM classes** evaluated by **Balanced Accuracy** on unseen prompts (~4,000 hidden test rows). Because test prompts are unseen during training, all local validation enforces 5-fold `StratifiedGroupKFold(groups=prompt_id)`.

The v7 ensemble combines **9 official TF-IDF / stylometric views** with **2 hashed SGD views** (`char_wb(3,5)` and `word(1,2)`) trained on **175,816** decontaminated rows from the public `crtproduction/name-that-llm-open-pool` dataset.

## Key Features

- **Multi-view fingerprints**: Nine official TF-IDF and stylometric views combined with two hashed open-pool SGD views for 18-class authorship attribution.
- **Prompt-grouped honest validation**: 5-fold `StratifiedGroupKFold(groups=prompt_id)` with nested greedy blend weights and no vectorizer fit on held-out text.
- **Decontaminated open-pool leverage**: Uses 175,816 filtered rows from the public open pool after dropping 2,309 near-train-prompt rows, lifting CV beyond official-only views.
- **CPU-only zero-cost design**: Hashed sparse features, a 180k stratified subsample, scikit-learn linear models, offline Kaggle execution (`enable_internet=false`), and `$0.00` paid spend.
- **Audit-ready package**: Complete 10-drawer delivery with CV receipts, leakage audit, narrated 2K QHD demo, and release archives.

## Key Results

- **Kaggle `v7` `v3` Public LB**: **`0.442`** (ref `60375466`, hidden rerun COMPLETE, `totalBytes=60,068`; public kernel run COMPLETE in `4,032 s`).
- **Kaggle Full Run Honest Nested CV**: **`0.4549`** (5 folds: `0.450 / 0.469 / 0.452 / 0.443 / 0.461`).
- **Local 11+2 Nested Blend (`final2_stats.json`)**: **`0.4708`** (`0.463 / 0.461 / 0.500 / 0.463 / 0.467`).
- **Prior Valid Submission (`v6`, fallback)**: **`0.357`** (ref `59870360`, official-only views).
- **Hidden-Rerun Schema Probe (ref `60372314`)**: **`0.286`** — a simple char TF-IDF baseline proving the `test.csv` id -> `submission.parquet` path with no `sample_submission.parquet` dependency (`totalBytes=60,062`).

## Architecture

- **Core Scripts**: `02_SourceCode/eda.py`, `feat.py`, `run_h1.py`..`run_h9b_pool.py`, `tune_pool.py`, `run_final2.py`, `kaggle_kernel/ntl_notebook.py`.
- **Diagrams & Matrix**: `01_Specs/01_system_topology.mmd`, `02_sequence_flow.mmd`, `03_state_machine.mmd`, `04_security_boundary.mmd`, and `table1_resource_defense_matrix.csv`.

### Four Diagrams + One Table

**Figure 1 - System topology**

```mermaid
flowchart TD
    TR["train.csv (2,699 rows, 18 classes)"] --> FE["9 Official TF-IDF + Stylometry Views"]
    OP["Open Pool (175,816 filtered rows)"] --> HV["Hashed char_wb(3,5) + word(1,2) SGD"]
    FE --> CV["5-Fold StratifiedGroupKFold (groups=prompt_id)"]
    HV --> CV
    CV --> NB["Nested Greedy Weight Blend (CV 0.4549)"]
    NB --> SUB["submission.parquet (built from test.csv ids)"]
```

**Figure 2 - Nested CV & pool training sequence**

```mermaid
sequenceDiagram
    autonumber
    participant D as train.csv + open pool
    participant V as Official Vectorizers (outer-train only)
    participant P as Pool HashingVectorizer + SGD
    participant B as Nested Weight Blend
    participant S as submission.parquet
    D->>V: Fit 9 official views per fold
    D->>P: Fit 180k pool SGD (near-train prompts dropped)
    V-->>B: Fold OOF probabilities
    P-->>B: Pool OOF probabilities
    B->>B: Greedy weight search on outer-train OOF
    B-->>S: Predict test.csv ids (v3 robust fix)
```

**Figure 3 - Execution state machine**

```mermaid
stateDiagram-v2
    [*] --> DataAudit
    DataAudit --> FeatureViews: Zero prompt leakage verified
    FeatureViews --> PoolTraining: 175,816 rows (n_words>=20)
    PoolTraining --> NestedBlend: 5-fold honest CV 0.4549
    NestedBlend --> SubmissionWrite: Built from test.csv ids
    SubmissionWrite --> [*]: Kaggle Kernel COMPLETE
```

**Figure 4 - Offline execution & decontamination boundary**

```mermaid
flowchart LR
    subgraph Kaggle["Offline Kaggle Kernel (enable_internet=false)"]
        KR["ntl_notebook.py"] --> DS["name-that-llm + open-pool dataset"]
        KR --> OUT["submission.parquet"]
    end
    NET["External Internet"] -.->|"BLOCKED: offline kernel"| Kaggle
    LEAK["Near-Train Pool Prompts"] -.->|"FILTERED: 2,309 rows dropped"| KR
```

**Table 1 - Resource and methodological defense matrix**

| Resource / Risk | Defense Mechanism | Threshold | Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| Prompt leakage | `StratifiedGroupKFold(prompt_id)` + drop `flag_near_train_prompt` | `2,309` rows dropped | `eda.py` + `kaggle_run_v1.log` | PASS |
| Memory OOM | 180k subsample + `HashingVectorizer` `2^17` `float32` | Fits 16 GB RAM / Kaggle CPU | `kaggle_run_v1.log` (`3,523 s`) | PASS |
| Hidden rerun robustness | Build output only from `test.csv` ids; optional `sample_submission`; pool fallback (`v3`) | Exact test row/id/label parity; valid labels | `ntl_notebook.py` v3 ref `60375466` (LB `0.442`, `60,068 B`) + probe `60372314` (`0.286`) | COMPLETE (LB 0.442) |
| External network | Kaggle offline mode (`enable_internet=false`) | 0 outbound calls | `kernel-metadata.json` | PASS |
| Paid API spend | CPU-only scikit-learn | `$0.00` spend | `cost_mode=zero_paid` | PASS |

## How the Pipeline Works

1. Filter `crtproduction/name-that-llm-open-pool` by dropping `flag_near_train_prompt` (`2,309` rows) and short texts (`n_words < 20`), leaving `175,816` rows.
2. Train hashed `char_wb(3,5)` and `word(1,2)` `SGDClassifier` models on the open pool.
3. Fit 9 official TF-IDF / stylometric views inside each outer fold of 5-fold `StratifiedGroupKFold(groups=prompt_id)`.
4. Run greedy nested weight search on outer-train OOF predictions and generate `submission.parquet` aligned to `test.csv` ids.

## Quick Start

```bash
cd 02_SourceCode
python eda.py
python run_final2.py
```

## Repository Structure (10-Drawer Standard)

| Drawer | Contents | Open |
| :--- | :--- | :--- |
| `01_Specs` | Competition notes, four diagrams, and defense matrix | [01_Specs](01_Specs) |
| `02_SourceCode` | v7 experiment scripts (`H1`..`H9`) and Kaggle kernel | [02_SourceCode](02_SourceCode) |
| `03_CoverImage_16x9` | 16:9 project cover image (`cover_16x9.png`) | [03_CoverImage_16x9](03_CoverImage_16x9) |
| `04_Slides_PDF` | PHANToM Grid architecture deck, 10 slides (`slides.pdf`) | [04_Slides_PDF](04_Slides_PDF) |
| `05_DemoVideo_1440P` | Narrated 2K QHD (2560x1440) demo video, 30 fps, 143 s (`name_that_llm_v7_demo_1440p.mp4`) and `DEMO_VIDEO_NOTES.md` | [05_DemoVideo_1440P](05_DemoVideo_1440P) |
| `06_LiveApp` | Kaggle notebook script (`ntl_notebook.py`) | [06_LiveApp](06_LiveApp) |
| `07_SubmissionPackage` | `REPORT.md`, `final2_stats.json`, local 3-row parquet | [07_SubmissionPackage](07_SubmissionPackage) |
| `08_AuditReceipts` | Per-hypothesis CV JSONs (`cv_h1`..`cv_h9b`) and Kaggle v1/v3 run logs | [08_AuditReceipts](08_AuditReceipts) |
| `09_ChaosReports` | Leakage audit, OOM mitigation, `v1`/`v2`/`v3` rerun audit | [09_ChaosReports](09_ChaosReports) |
| `10_Releases` | Release archive (`name_that_llm_v7_v0.2.3.zip`; earlier v0.2.2, v0.2.1 2K, v0.2.0 720p, and v0.1.0 partial kept under `historical/`) | [10_Releases](10_Releases) |

## Verification & Evidence

| Check | Result |
| :--- | :--- |
| Kaggle Kernel `v7` | `v3` public run `KernelWorkerStatus.COMPLETE` (`4,032 s`; honest nested CV `0.4549`); earlier v1 log `3,523 s`, v2 public run `3,836 s` |
| Local `run_final2.py` | `nested_mean = 0.4708` (`final2_stats.json`) |
| `v7` `v3` Public LB (ref `60375466`) | **`0.442`** — hidden rerun COMPLETE, `totalBytes=60,068` |
| Prior `v6` Public LB (ref `59870360`) | `0.357` (fallback valid submission) |
| `v7` `v1`/`v2` Submissions (refs `60251578` / `60265442`) | **FAILED hidden rerun** (`KERNEL_RUN_LIKELY_USER_CODE_ERROR`, `totalBytes=0`, no score) |
| Hidden-Rerun Schema Probe (ref `60372314`) | COMPLETE, public LB **`0.286`**, `totalBytes=60,062`; output built from `test.csv` ids without `sample_submission.parquet` |
| `v7` `v3` Run Log | `08_AuditReceipts/kaggle_run_v3.log` (Kaggle public run output, `4,032 s`) |
| Demo Video (`05_DemoVideo_1440P`) | 2K QHD 2560x1440, 30 fps, 143.43 s, H.264/AAC, 8,037,763 B, SHA-256 `9188eacd…`; midpoint sync error 0.92–1.10 / 255 |
| YouTube Demo | [Name That LLM Fingerprinting v7 — Kaggle Demo](https://youtu.be/45ghckAtSyU) — public and embeddable (oEmbed verified 2026-12-24) |
| Narration Correction | Slide 6 audio predates the v2 hidden-rerun failure; status and correction are documented in `05_DemoVideo_1440P/DEMO_VIDEO_NOTES.md` |
| 10-Drawer Completeness | 10 / 10 drawers non-empty |

See [07_SubmissionPackage/REPORT.md](07_SubmissionPackage/REPORT.md), [05_DemoVideo_1440P/DEMO_VIDEO_NOTES.md](05_DemoVideo_1440P/DEMO_VIDEO_NOTES.md) and [09_ChaosReports/ROBUSTNESS_AND_LEAKAGE_AUDIT.md](09_ChaosReports/ROBUSTNESS_AND_LEAKAGE_AUDIT.md).

## Security & Compliance

- Zero paid API calls (`cost_mode: zero_paid`, `$0.00`).
- Offline Kaggle execution (`enable_internet: false`).
- Open-pool rows near official train prompts (`2,309` rows) explicitly excluded.

## Submission & Links

| Artifact | Link |
| :--- | :--- |
| Kaggle Kernel | https://www.kaggle.com/code/phantomgridai/ntl-v7-agentic-ensemble |
| Kaggle `v3` Submission | ref `60375466` — hidden rerun COMPLETE, public LB `0.442` (`totalBytes=60,068`) |
| Competition Page | https://www.kaggle.com/competitions/name-that-llm |
| Technical Report | [07_SubmissionPackage/REPORT.md](07_SubmissionPackage/REPORT.md) |
| Demo Video (YouTube, 2K QHD) | https://youtu.be/45ghckAtSyU |
| Demo Video (2K QHD MP4) | [05_DemoVideo_1440P/name_that_llm_v7_demo_1440p.mp4](05_DemoVideo_1440P/name_that_llm_v7_demo_1440p.mp4) |

## Roadmap

- **Now (deadline 2027-01-14 23:59 UTC)**: Keep `v7` `v3` (ref `60375466`, public LB `0.442`) as the lead final-selection candidate (up to two allowed); `v6` (ref `59870360`, `0.357`) remains a valid fallback. Re-render the demo narration to remove the superseded slide 6 status claims if the video is refreshed.
- **Next**: Optionally iterate on official and pool views within the 5-per-day submission budget only if a change is expected to beat `0.442`; do not risk the valid scored submission.
- **Later**: Complete formal verification and GitHub public release after Antigravity acceptance (Rule 291), and archive final leaderboard and selection evidence in `08_AuditReceipts`.

## Credits

Built for **Name That LLM Fingerprinting** by **Jack Hu** and the PHANToM Grid agent fleet.
