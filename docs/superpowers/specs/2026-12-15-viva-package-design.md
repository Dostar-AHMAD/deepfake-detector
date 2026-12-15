# Viva package: design

Date: 2026-12-15. Approved by Dostar in conversation ("sounds right, include the retraining too").

## Intent

Dostar presents this project in a viva for the computer vision course (master's level). The instructor must see the
whole work end to end: data, two models, why those two, training, test results, and a side-by-side comparison of
accuracy, training effort, cost and serving. Dostar must also understand every step well enough to answer questions.

## Goals

- One set of result files is the single source of truth; notebook, slides, app and viva guide all read from it.
- A third model, EfficientNet-B0 retrained with degradation augmentation, turns "found a weakness" into "found and
  fixed it".
- Every comparison number is measured on this PC, not estimated by hand (energy is the one labelled upper bound).

## Non-goals

- No new website stack (React, FastAPI). The existing Streamlit app is upgraded.
- No new datasets, generators or video.
- No retraining of CLIP or of the original EfficientNet.

## Anti-goals

- Any number that differs between notebook, slides, app and RESULTS.md.
- Hiding that this extends the earlier Deep Learning course project.
- A notebook that only works with outputs pasted in by hand.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Notebook + slides + upgraded Streamlit app + viva guide, all fed by the same result files | Most work, but each piece serves a different viva moment (proof, story, live demo, preparation) | **Chosen** |
| Custom website (React or FastAPI + HTML) | Days of work on web code the examiner does not grade | Rejected |
| Slides only | Fast, but nothing runs live and nothing proves the work | Rejected |

## Deliverables

| # | Deliverable | Where | Content |
|---|---|---|---|
| 0 | Git baseline | repo root, branch `viva-package` | `.gitignore` excludes data, checkpoints, venv, notes, secrets |
| 1 | Robust EfficientNet | `src/dataset.py`, `src/train.py`, model name `efficientnet_robust` | Same recipe as EfficientNet + random JPEG, blur, noise and downscale during training, reusing the functions in `src/robustness.py`; evaluated and robustness-tested like the other two |
| 2 | Benchmark | `src/benchmark.py` → `reports/metrics/benchmark.json` | Per model: total and trained parameters, checkpoint size, weights-only size, peak GPU memory, GPU latency (batch 1), GPU throughput (batch 128), CPU latency, training time, training energy (upper bound = time × 125 W board power) |
| 3 | Frequency analysis | `src/frequency.py` → `reports/figures/` | Average FFT spectrum of real vs fake test faces, and the same after blur: explains why blur breaks EfficientNet |
| 4 | Notebook | `notebooks/deepfake_analysis.ipynb` (rebuilt in place) | Problem → data → why these models → training (real logs; training cells off by default) → live test → comparison → FFT → robustness → Grad-CAM → errors → limitations. Runs top to bottom on this PC, saved with outputs |
| 5 | Slides | `create_ppt.py` → `Deepfake_Detection_Presentation.pptx` (rebuilt in place) | About 16–18 slides with real figures; one key side-by-side comparison slide; says it extends the Deep Learning course project |
| 6 | App | `app/streamlit_app.py` (upgraded) | Upload a face → face crop → three models side by side → Grad-CAM for the EfficientNets → degradation slider; metrics read from JSON; fixes the Grad-CAM hook pile-up |
| 7 | Viva guide | `docs/VIVA_GUIDE.md` | 2-minute pitch, demo script, plain-word glossary, likely questions with short answers |
| 8 | Cleanup | README, `RESULTS.md`, config, docs | README rewritten; RESULTS.md gains the third model, benchmark and FFT; unused config and Mac comments removed; stale numbers in old docs fixed; `.DS_Store` and figures from the old Mac run removed |

## Why these two models (the story line)

EfficientNet-B0 is a specialist: an ImageNet CNN fully retrained for this one task. CLIP ViT-B/32 with a linear probe
is a generalist: a large model trained on 400M image-text pairs, kept frozen, with one small layer trained on top
(Ojha et al., CVPR 2023). Comparing them answers "train a specialist or reuse a foundation model?". The robust
EfficientNet then tests whether the specialist's weakness is fixable by training on degraded images.

## Calls made by Claude (open to correction)

- Face detection in the app uses OpenCV's YuNet detector (`cv2.FaceDetectorYN`, already in the installed OpenCV 5;
  its 230 KB model file is downloaded once from the official opencv_zoo repo and committed). Without it, a normal
  phone photo gives meaningless answers in a live demo.
- FFT analysis added: it is the cheapest way to explain the blur collapse and was already on the task list.
- Training augmentation ranges cover the test degradation levels, so the robust model's results are "seen kinds of
  damage"; RESULTS.md states this as a limitation.
- Robustness results are merged into `robustness.json` so only the new model has to be re-tested.
- Grad-CAM is shown for the EfficientNets only; CLIP is a vision transformer and needs a different explanation method.

## Unknowns

- Viva date, length and format (Dostar has not said yet). Slides are sized for about 15 minutes plus a demo.
- Checkpoints are not in git (350 MB for CLIP); they have no backup besides this disk.
