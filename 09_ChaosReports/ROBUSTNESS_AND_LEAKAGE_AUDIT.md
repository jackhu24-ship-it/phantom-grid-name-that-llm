# Robustness, Leakage & Failure-Mode Audit (v7)

## 1. Leakage & Protocol Checks (`eda.py`, `run_h8_prompt.py`)

- **ID signal check**: `id` (12-hex) stratified CV is `0.057` vs random `0.056` (zero signal).
- **Formatting artifacts**: `0` newlines, `0` bullets, `0` markdown markers inside text.
- **Unseen test prompts**: Within-prompt nearest-neighbor accuracy is structurally `0` (each prompt-model cell has 1 row); prompt-grouped CV (`StratifiedGroupKFold(groups=prompt_id)`) is enforced across all experiments.
- **Open-pool decontamination**: `2,309` rows flagged as `flag_near_train_prompt` were dropped, leaving `175,816` filtered pool rows (`n_words >= 20`).

## 2. Memory & Runtime Boundary

- **OOM incident (mitigated)**: Full `480k x char(2,5)` dense/high-dim attempt exceeded 16 GB RAM and was terminated.
- **Mitigated design**: `180k` stratified pool subsample + `HashingVectorizer` (`char_wb 3-5` at `2^17`, `word 1-2` at `2^16`, `float32`), completing in `3,523 s` (v1 log), `3,836 s` (v2 public run), and `4,032 s` (v3 public log) on Kaggle CPU.

## 3. Hidden Rerun Incident (`v1` vs `v2` vs `v3`)

- **v1 (`60251578`)**: Submitted 2026-12-22 03:02 UTC; FAILED hidden rerun with `KERNEL_RUN_LIKELY_USER_CODE_ERROR` (unhandled exception, `totalBytes=0`, no score). It copied `sample_submission.parquet` and overwrote its `model` column, so placeholder row-count/order differences could break the assert.
- **v2 (`60265442`)**: Submitted 2026-12-22 08:12 UTC; also FAILED hidden rerun with the same error class. v2 built output from `test.csv` ids but still unconditionally read `sample_submission.parquet` at startup; this was not a pending score.
- **Hidden-rerun schema probe (`ntl-hidden-schema-probe` v1, ref `60372314`)**: Built output only from `test.csv` ids and did not read `sample_submission.parquet`; COMPLETE with public LB **`0.286`** and `totalBytes=60,062`. This isolates the failure path: hidden rerun accepts outputs built from `test.csv` ids without a placeholder sample submission.
- **v3 (final fix)**: Never requires `sample_submission.parquet`; builds predictions only from `test.csv` ids; optionally logs sample-submission metadata; falls back to official-only views if the open-pool dataset is unavailable; validates unique ids, non-null rows, valid labels, and exact row count; writes `submission.parquet` to `/kaggle/working` (and cwd when different). The public run completed (`4,032 s`), and code submission ref `60375466` completed the hidden rerun with public LB **`0.442`** and `totalBytes=60,068` (no error).
