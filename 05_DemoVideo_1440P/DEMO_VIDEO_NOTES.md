# Demo Video Notes — Name That LLM Fingerprinting (v7)

| Field | Value |
| :--- | :--- |
| File | `name_that_llm_v7_demo_1440p.mp4` |
| Resolution | 2560 x 1440 (2K QHD / 1440p), 16:9 |
| Frame rate | 30 fps |
| Duration | 143.43 s (2:23) |
| Video | H.264 (`libx264`, `yuv420p`, CRF 16, slow preset, faststart) |
| Audio | AAC stereo, 44.1 kHz, 192 kb/s |
| Size | 8,037,763 bytes |
| SHA-256 | `9188eacd1bdacb5b44054c676cb163224103b0e71d44e557a690c3a6003ebfb7` |
| Built | 2026-12-24 by OpenCode (7 rendered slide frames at 2560x1440 + Windows SAPI voice `Microsoft Zira Desktop`; ffmpeg) |
| YouTube | https://youtu.be/45ghckAtSyU (public and embeddable; oEmbed verified 2026-12-24) |
| Status | Delivery artifact published to YouTube. Formal verification and landing remain with Antigravity (Rule 291). |

## Production & Sync Checks

- 7 slide frames rendered at 2560 x 1440 (2K QHD; 2x linear scale / 4x pixels vs 720p; 16:9, dark theme, matplotlib/PIL) covering title, challenge, method, results, leakage controls, compliance, and reproduce/verify; CRF 16 so larger YouTube player windows stay sharp through recompression.
- Narration synthesized locally with `System.Speech.Synthesis` (no network, no paid API); each slide has 1.0 s trailing silence.
- ffprobe: container duration 143.433333 s, overall bit rate 448,306 b/s, size 8,037,763 B; video 2560x1440, 30/1 fps, h264 High, yuv420p, 4,303 frames, 285,521 b/s; audio 44100 Hz, 2 channels, aac, 143.433333 s, 153,996 b/s; `moov` atom precedes `mdat` (faststart).
- Frame alignment: frames extracted at each slide midpoint matched the source slide frames (mean absolute pixel error 0.92–1.10 / 255; `SYNC_OK`).
- Source frame script and build outputs were produced in the local temp workspace; the finished MP4 and this note are the delivered artifacts.
- Superseded 720p render (`05_DemoVideo_720P/name_that_llm_v7_demo_720p.mp4`) is retained only in the historical release archive `10_Releases/historical/name_that_llm_v7_v0.2.0_720p.zip`.

## Narration Correction (post-publish, 2026-12-24)

- The audio was recorded before Kaggle returned the v2 hidden-rerun result. Slide 6 says v2 "fixes the hidden rerun crash" with reference `60265442` and a pending public score.
- Actual result: v2 ref `60265442` FAILED the hidden rerun (`KERNEL_RUN_LIKELY_USER_CODE_ERROR`, `totalBytes=0`, no score); v1 ref `60251578` failed the same way.
- Robust v3 changes the failure path: output is built only from `test.csv` ids, `sample_submission.parquet` is optional, and open-pool loading has a fallback. A schema probe (ref `60372314`, kernel `phantomgridai/ntl-hidden-schema-probe`) proved this path on the hidden rerun and scored `0.286` (`totalBytes=60,062`).
- Final `v3` outcome: public kernel run COMPLETE in `4,032 s`; code submission ref `60375466` COMPLETE with public LB **`0.442`** and `totalBytes=60,068` (no hidden-rerun error). This improves the prior `v6` public LB `0.357`.
- The published audio is therefore superseded on this single status point. A re-rendered narration is tracked in the README Roadmap; current evidence lives in `README.md` and `07_SubmissionPackage/REPORT.md`.

## Slide Durations (30 fps)

| Slide | Topic | Duration |
| :---: | :--- | :---: |
| 1 | Title / headline | 14.73 s |
| 2 | Challenge: unseen prompts, 18 classes | 19.50 s |
| 3 | Method: multi-view n-grams + pool hashed SGD | 26.30 s |
| 4 | Results: honest nested CV ladder (0.4708) | 24.70 s |
| 5 | Leakage controls & honest evidence | 26.03 s |
| 6 | Reproducible, compliant, submitted | 23.93 s |
| 7 | Reproduce & verify / thank you | 8.23 s |

## Narration Transcript

1. Name That LLM Fingerprinting, version seven. A zero cost CPU pipeline that classifies passages from eighteen language models using multi view stylometry and a decontaminated open pool. Solo entry by Jack Hu.
2. Hidden test prompts are unseen in training, so every local check uses prompt grouped folds. The labeled training set has two thousand six hundred ninety-nine rows across eighteen classes. The hidden test rerun has about four thousand rows, and our earlier version six public score was zero point three five seven balanced accuracy.
3. Version seven's method has four steps. First, decontaminate the open pool by dropping rows near training prompts; one hundred seventy-five thousand eight hundred sixteen passages remain. Second, fit official TF I D F and stylometric views only on outer training data. Third, train hashed S G D views on a stratified pool subsample. Fourth, search blend weights strictly inside each outer fold.
4. Results climb honestly: from zero point three one seven five for the best single view, to zero point three six five three for the nested eleven view blend, to zero point four two four nine with the public pool, and zero point four seven zero eight for the final local nested blend. The full Kaggle run scores zero point four five four nine. The five folds range from zero point four six one to zero point five zero zero.
5. Leakage traps were documented, not tuned away. Prompt isolation uses grouped folds. The public pool drops two thousand three hundred nine rows flagged near training prompts. Greedy blend weights are searched inside each fold. A self match k nearest neighbor score of zero point nine nine nine three was invalid, and local embeddings scored only zero point one six eight to zero point one seven zero, receiving zero final weight.
6. Everything is reproducible and compliant. The pipeline runs on C P U only at zero dollars. The Kaggle kernel runs offline and completed in three thousand five hundred twenty three seconds. Version two of the submission fixes the hidden rerun crash by building output rows from test dot csv ids, submitted as reference six zero two six five four four two. Public score is still pending.
7. The full report, C V receipts and Kaggle run log are in the package, along with this demo video. Thank you.

## Evidence Pointers

- Headline results: `07_SubmissionPackage/final2_stats.json`, `07_SubmissionPackage/REPORT.md`
- CV receipts: `08_AuditReceipts/cv_h1.json` … `cv_h9b.json`, `08_AuditReceipts/kaggle_run_v1.log`, `08_AuditReceipts/kaggle_run_v3.log`
- Leakage audit: `09_ChaosReports/ROBUSTNESS_AND_LEAKAGE_AUDIT.md`
