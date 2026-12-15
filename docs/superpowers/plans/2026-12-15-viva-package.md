# Viva Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the deepfake-detector project into a viva-ready package: a third (robust) model, measured cost and
serving numbers, a frequency analysis, a runnable notebook, a rebuilt slide deck, an upgraded demo app and a viva guide,
all reading the same result files.

**Architecture:** Scripts in `src/` produce JSON and PNG files under `reports/` and `experiments/`. The notebook, the
slide script, the app and the docs only read those files (or call `src/` functions), so one number has one source.

**Tech Stack:** Python 3.12, PyTorch 2.14 + CUDA, torchvision, open_clip, OpenCV 5 (YuNet), Streamlit 1.68,
nbformat/nbconvert, python-pptx, pytest. No new pip packages.

**Spec:** `docs/superpowers/specs/2026-12-15-viva-package-design.md`

## Global Constraints

- Run everything with `.venv/Scripts/python.exe` from `e:\deepfake\deepfake-detector`; tests: `.venv/Scripts/python.exe -m pytest -q`.
- Model names: `efficientnet`, `efficientnet_robust`, `clip`. Display names live once in `src/config.py` as
  `MODEL_DISPLAY_NAMES = {'efficientnet': 'EfficientNet-B0', 'efficientnet_robust': 'EfficientNet-B0 (robust)', 'clip': 'CLIP linear probe'}`.
- Class index 0 = fake, 1 = real; fake is the positive class in every metric.
- Robust training augmentation, applied to the 256 px PIL image before cropping, to half of the images:
  `DEGRADATION_AUGMENTATION = {'probability': 0.5, 'jpeg_quality': (30, 95), 'blur_sigma': (0.3, 2.0), 'noise_std': (0.01, 0.1), 'downscale_factor': (0.25, 0.9)}`.
- Training energy is an upper bound: minutes / 60 × 125 W (GTX 1660 SUPER board power limit, read from `nvidia-smi`).
- Every number in the notebook, slides, app and docs comes from `reports/metrics/*.json`, `experiments/*/training_history.json` or `experiments/*/train_log.txt`.
- Code files at most 500 lines; full descriptive names; comments explain why only; no versioned copies.
- Git: branch `viva-package`, never `main`; commit message = one-sentence summary + short "why" body; no
  `Co-Authored-By` or "Generated with" lines; never commit `task.md`, `report*.md`, `data/`, `*.pth`, `.venv/`, secrets.
- Slides credit "Dostar Ahmad · MSAI_110" and state the work extends the Deep Learning course project.
- While the GPU trains, run tests and anything else with `CUDA_VISIBLE_DEVICES=""` so they use the CPU.

## Review Focus

- A non-face or face-less upload: the app predicts on the whole image and says no face was found (Task 5 test).
- PNG with transparency, grayscale or CMYK uploads: converted to RGB before any model sees them (Task 5 test).
- Repeated uploads: Grad-CAM hooks are removed after each use, so the app does not slow down (Task 5 test).
- Re-running robustness for one model keeps the other models' results in `robustness.json` (Task 2 test).
- A missing checkpoint: the app shows the other models instead of crashing (Task 5 test).

---

### Task 1: Git baseline

**Files:**
- Create: `.gitignore`
- Delete: every `.DS_Store`, `notebooks/.ipynb_checkpoints/`

- [ ] **Step 1: Write `.gitignore`** with: `data/`, `saved_models/*.pth`, `.venv/`, `__pycache__/`, `.pytest_cache/`,
  `.ipynb_checkpoints/`, `.DS_Store`, `task.md`, `report*.md`, `.env`, `kaggle.json`, `/valid.csv`, `experiments/tensorboard/`.
- [ ] **Step 2: Delete `.DS_Store` files and notebook checkpoints.**
- [ ] **Step 3: `git init`, `git checkout -b viva-package`, `git add -A`, check `git status --short` lists no data, `.pth`, venv or `task.md`.**
- [ ] **Step 4: Run tests.** Expected: all pass (record the count).
- [ ] **Step 5: Commit** "Put the project under git as it stood after the 11 December runs" (why: baseline before the viva work, so every later change is reviewable and the old notebook and slides stay in history).

### Task 2: Robust EfficientNet and per-image predictions

**Files:**
- Create: `src/degradations.py`, `tests/test_degradations.py`
- Modify: `src/robustness.py`, `src/dataset.py`, `src/train.py`, `src/evaluate.py`, `src/config.py`, `tests/test_robustness.py`

**Interfaces:**
- Produces: `src/degradations.py` with `jpeg_compress(quality, image)`, `gaussian_blur(sigma, image)`,
  `gaussian_noise(std, image)`, `downscale(factor, image)`, `DEGRADATIONS` (moved unchanged from `robustness.py`) and
  `class RandomDegradation` with `__init__(self, settings: dict = DEGRADATION_AUGMENTATION, seed: int | None = None)` and
  `__call__(self, image: PIL.Image.Image) -> PIL.Image.Image`.
- Produces: `get_train_transforms(degrade: bool = False)`, `get_dataloaders(batch_size=None, num_workers=None, degrade_training: bool = False)`.
- Produces: `get_model('efficientnet_robust')` returns `EfficientNetB0`; `train.py --model efficientnet_robust` trains with `degrade_training=True`.
- Produces: `reports/metrics/{model}_predictions.csv` with columns `path,label,fake_probability`.
- Produces: `src/robustness.py` `update_results_file(path: Path, new_results: dict) -> dict` (merge by model name, write, return merged).
- Produces: `MODEL_DISPLAY_NAMES`, `DEGRADATION_AUGMENTATION` in `src/config.py`.

- [ ] **Step 1: Write failing tests** in `tests/test_degradations.py`:

```python
def test_random_degradation_always_on_changes_pixels_and_keeps_size():
    image = random_rgb_image(64)
    degraded = RandomDegradation({**DEGRADATION_AUGMENTATION, 'probability': 1.0}, seed=0)(image)
    assert degraded.size == image.size and degraded.mode == 'RGB'
    assert not np.array_equal(np.asarray(degraded), np.asarray(image))

def test_random_degradation_never_on_returns_image_unchanged():
    image = random_rgb_image(64)
    assert np.array_equal(np.asarray(RandomDegradation({**DEGRADATION_AUGMENTATION, 'probability': 0.0})(image)), np.asarray(image))

def test_random_degradation_pickles_for_windows_workers():
    pickle.loads(pickle.dumps(RandomDegradation()))(random_rgb_image(64))

def test_robust_train_transform_gives_model_sized_tensor():
    assert get_train_transforms(degrade=True)(random_rgb_image(256)).shape == (3, 224, 224)

def test_update_results_file_keeps_other_models(tmp_path):
    path = tmp_path / 'robustness.json'
    path.write_text(json.dumps({'clip': {'clean': {'accuracy': 0.9}}}))
    merged = update_results_file(path, {'efficientnet_robust': {'clean': {'accuracy': 0.99}}})
    assert set(merged) == {'clip', 'efficientnet_robust'} and json.loads(path.read_text()) == merged
```

  Change `tests/test_robustness.py` to import `DEGRADATIONS` from `src.degradations`.
- [ ] **Step 2: Run tests, expect ImportError failures.**
- [ ] **Step 3: Implement.** Move the four functions and `DEGRADATIONS` to `src/degradations.py` (avoids the import cycle
  robustness → dataset → robustness). `RandomDegradation` picks one of the four kinds uniformly and a uniform level in the
  configured range (JPEG quality as an integer), using its own `random.Random(seed)`. In `config.py` add the two
  constants, delete the unused `blur_*`, `noise_*`, `compression_*` keys from `AUGMENTATION`. Prepend `RandomDegradation()`
  to the train transform when `degrade=True`. `train.py`: add `efficientnet_robust` to `get_model` and CLI choices; pass
  `degrade_training=(model_name == 'efficientnet_robust')`. `evaluate.py`: add the choice, include it in
  `compare_models`, write the predictions CSV from `test_loader.dataset.samples` order. `robustness.py`: default
  `--models` all three, write via `update_results_file`, plot colours/labels from `MODEL_DISPLAY_NAMES`.
- [ ] **Step 4: Run all tests (`CUDA_VISIBLE_DEVICES=""`).** Expected: all pass.
- [ ] **Step 5: Commit** "Add a robust EfficientNet variant trained on degraded images" (why: robustness test showed blur and downscale collapse; reuses the exact test degradations; predictions CSV enables the error gallery).
- [ ] **Step 6: Start training in the background:** `mkdir -p experiments/efficientnet_robust; .venv/Scripts/python.exe src/train.py --model efficientnet_robust --epochs 10 > experiments/efficientnet_robust/train_log.txt 2>&1`. Expected: about 65–90 min, ends with `Done in ... min`.
- [ ] **Step 7 (after training): Evaluate all three** (`src/evaluate.py --model efficientnet`, `clip`, `efficientnet_robust`, each logged to `reports/metrics/{model}_eval_log.txt`). Expected: efficientnet 0.99935 and clip 0.94575 unchanged; three predictions CSVs exist.
- [ ] **Step 8: Robustness for the new model only:** `src/robustness.py --models efficientnet_robust >> reports/metrics/robustness_log.txt`. Expected: `robustness.json` has three models; `robustness.png` shows three lines.
- [ ] **Step 9: Commit results** (metrics JSON, logs, figures, `experiments/efficientnet_robust/` except checkpoints).

### Task 3: Benchmark

**Files:**
- Create: `src/benchmark.py`, `tests/test_benchmark.py`
- Output: `reports/metrics/benchmark.json`

**Interfaces:**
- Produces: `parse_training_minutes(log_path: Path) -> float | None` (last `Done in X min` match),
  `training_energy_kwh(minutes: float, watts: float = GPU_BOARD_POWER_WATTS) -> float`,
  `benchmark_model(model_name: str) -> dict` with keys `total_params, trained_params, checkpoint_mb, weights_mb,
  trained_weights_mb, gpu_peak_memory_mb, gpu_latency_ms, gpu_throughput_images_per_s, cpu_latency_ms,
  training_minutes, training_energy_kwh`.

- [ ] **Step 1: Failing tests:** `parse_training_minutes` on a temp log with `Done in 7.1 min` then `Done in 65.3 min` returns `65.3`; a log without the line returns `None`; `training_energy_kwh(60, 125) == 0.125`.
- [ ] **Step 2: Run, expect ImportError.**
- [ ] **Step 3: Implement.** `GPU_BOARD_POWER_WATTS = 125`. Sizes in MB = bytes / 1e6; `weights_mb` = all parameters and buffers × 4 bytes; `trained_weights_mb` = trained parameters × 4 bytes. GPU latency: batch 1, 20 warm-up + 100 timed runs with `torch.cuda.synchronize`; throughput: batch 128, 10 timed runs; peak memory via `torch.cuda.reset_peak_memory_stats` / `max_memory_allocated` around the batch-128 run; CPU latency: batch 1, 20 runs. Random input tensors (image loading is excluded, as in RESULTS.md). `main()` writes all three models to `benchmark.json` and prints a table.
- [ ] **Step 4: Tests pass; run `src/benchmark.py` with the GPU idle.** Expected: EfficientNet GPU latency near 5.8 ms, CLIP near 6.7 ms (within 30%).
- [ ] **Step 5: Commit** "Measure size, memory, speed and training cost of all three models" (why: the viva comparison needs serving and cost numbers, not only accuracy).

### Task 4: Frequency analysis

**Files:**
- Create: `src/frequency.py`, `tests/test_frequency.py`
- Output: `reports/figures/frequency_spectrum.png`, `reports/metrics/frequency.json`

**Interfaces:**
- Produces: `average_log_spectrum(images: Iterable[PIL.Image.Image]) -> np.ndarray` (grayscale, centred log magnitude, mean over images),
  `radial_profile(spectrum: np.ndarray) -> np.ndarray` (mean per integer radius from the centre),
  `main()` sampling 2,000 real and 2,000 fake test images (seed 42), clean and with `gaussian_blur(1.0, ·)`.

- [ ] **Step 1: Failing tests:** spectrum shape equals image size; `radial_profile(np.ones((64, 64)))` is all ones; a 1-pixel checkerboard has a higher outer-third mean of `radial_profile` than a smooth horizontal gradient.
- [ ] **Step 2: Run, expect ImportError.**
- [ ] **Step 3: Implement.** Figure: row 1 average real, average fake, fake − real (clean); row 2 the same after blur;
  right column radial profiles (real vs fake, clean vs blurred). `frequency.json` stores the high-frequency share
  (outer third of the radial profile / total) per class, clean and blurred.
- [ ] **Step 4: Tests pass; run `src/frequency.py` (CPU, fine during training).** Expected: figure written; fake − real difference visible at high frequencies and smaller after blur. If not, report the finding as it is.
- [ ] **Step 5: Commit** "Add frequency analysis of real vs fake faces" (why: explains why blur and downscaling break EfficientNet).

### Task 5: Grad-CAM fix, face crop and the upgraded app

**Files:**
- Create: `src/face_crop.py`, `tests/test_face_crop.py`, `tests/test_app.py`, `saved_models/face_detection_yunet_2023mar.onnx`, `.streamlit/config.toml`
- Modify: `src/gradcam.py`, `app/streamlit_app.py`, `.gitignore` (keep `*.pth` ignored, allow the `.onnx`)

**Interfaces:**
- Produces: `GradCAM.remove_hooks(self) -> None` (stores the two handles in `__init__`).
- Produces: `detect_and_crop_face(image: PIL.Image.Image, margin: float = 0.25) -> tuple[PIL.Image.Image, bool]` (always RGB; square crop around the most confident face with the margin; `(rgb_image, False)` when no face; detection on a copy at most 1024 px on the long side).
- Produces in the app: `available_models(models_dir: Path) -> list[str]` (model names whose `{name}_best.pth` exists, in display order).

- [ ] **Step 1: Download YuNet** from `https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx` into `saved_models/`; check it is about 230 KB and loads with `cv2.FaceDetectorYN.create`.
- [ ] **Step 2: Failing tests:**
  - `test_blank_image_has_no_face`: grey 300×300 → `(image, False)`, size unchanged.
  - `test_rgba_and_grayscale_come_back_rgb`: RGBA and `L` inputs → mode `RGB`.
  - `test_real_test_face_is_found` (skip if `data/processed/test/real` is missing): first real test image → `True`, crop at least 100 px.
  - `test_gradcam_remove_hooks_leaves_layer_clean`: after `GradCAM(model, layer).remove_hooks()`, `layer._forward_hooks` and `layer._backward_hooks` are empty.
  - `test_available_models_skips_missing_checkpoints(tmp_path)`: only `clip_best.pth` present → `['clip']`.
  - `test_app_starts_without_errors`: `AppTest.from_file('app/streamlit_app.py').run(timeout=180)` → `not at.exception`.
- [ ] **Step 3: Run, expect failures.**
- [ ] **Step 4: Implement the app** (≤ 500 lines, reuse `get_model`, `load_checkpoint`, `get_val_transforms`, `GradCAM`, `get_target_layer`, `DEGRADATIONS`, `MODEL_DISPLAY_NAMES`; delete the app's own GradCAM copy). Wide layout, four tabs:
  - **Detect:** upload an image or pick one of 8 test-set samples (4 real, 4 fake, seed 42); face crop on by default with the crop shown; one card per model: verdict, fake probability bar; Grad-CAM overlays for the two EfficientNets.
  - **Robustness lab:** choose degradation and level (the levels from `DEGRADATIONS`), see the degraded image and all three verdicts update.
  - **Compare models:** table from `{model}_metrics.json` + `benchmark.json`, robustness figure, frequency figure.
  - **How it works:** pipeline diagram (text), why these two models, link-free short explanations.
  Models are cached with `st.cache_resource`; Grad-CAM calls `remove_hooks()` after each use; metrics are read from JSON at start-up (no hard-coded numbers). `.streamlit/config.toml` sets a calm theme (dark navy primary, white background, sans-serif).
- [ ] **Step 5: Tests pass. Then run the app** (`streamlit run app/streamlit_app.py`), screenshot it with headless Chrome into `reports/figures/app_screenshot.png`, and check the screenshot shows three model cards.
- [ ] **Step 6: Commit** "Rebuild the demo app around three models, face cropping and a robustness lab" (why: old app showed one model and stale numbers; face crop makes phone photos meaningful; hook fix stops slowdown).

### Task 6: Notebook

**Files:**
- Rebuild: `notebooks/deepfake_analysis.ipynb` (built with nbformat by a scratchpad script, not committed)
- Output: `reports/figures/sample_images.png`, `error_gallery.png`, `gradcam_examples.png`, `comparison_chart.png`; delete figures from the old Mac run (`metrics_bar_chart.png`, `final_summary_card.png`, `confusion_matrix_notebook.png`, `training_curves_notebook.png`, `gradcam_*_[12].png`, `gradcam_live_notebook.png`, `augmentation_preview.png`, `dataset_distribution.png`) after the notebook writes their replacements.

- [ ] **Step 1: Build the notebook**, sections in this order, each opened by a short plain-English markdown cell:
  1. Problem and question; 2. Setup (imports from `src/`, device, `RUN_TRAINING = False`); 3. Data (counts from folders, sample grid, augmentation preview incl. degradation); 4. Why these two models (+ robust variant); 5. Training (training cells call `train_model` only if `RUN_TRAINING`; otherwise load histories and plot all three curves; training minutes from logs); 6. Live test on a seeded 2,000-image subset for all three models, shown next to the saved full-test numbers; 7. Side-by-side comparison table and chart (metrics + benchmark JSON); 8. Frequency analysis (figure + `frequency.json`); 9. Robustness table and figure, plus one image blurred step by step with all three predictions; 10. Grad-CAM on 2 real + 2 fake test images for both EfficientNets; 11. Error gallery from the predictions CSVs (EfficientNet's mistakes, and a sample of CLIP's); 12. Limitations; 13. Conclusion.
- [ ] **Step 2: Execute in place:** `jupyter nbconvert --to notebook --execute --inplace notebooks/deepfake_analysis.ipynb --ExecutePreprocessor.timeout=1200`. Expected: no error; under 10 min.
- [ ] **Step 3: Check numbers:** the subset accuracies are within 1 point of the full-test JSON; every table value matches the JSON files.
- [ ] **Step 4: Commit** "Rebuild the notebook as a runnable end-to-end walkthrough" (why: old notebook used a hand-built confusion matrix and typed-in history; viva needs proof that runs).

### Task 7: Results, README, cleanup

**Files:**
- Modify: `reports/RESULTS.md`, `README.md`, `src/config.py`, `docs/MODEL_ARCHITECTURE.md`, `docs/TECHNICAL_DEEP_DIVE.md`, `docs/TROUBLESHOOTING.md`, `requirements.txt` (comments only)

- [ ] **Step 1: RESULTS.md:** add the robust model to every table; new sections "Cost and serving" (benchmark.json) and "Why blur breaks EfficientNet" (frequency); limitation: robust training saw the same kinds of damage as the test.
- [ ] **Step 2: README:** what the project is, results in one table, how to run notebook / app / tests, folder map, link to RESULTS.md and VIVA_GUIDE.md, note that it extends the Deep Learning course project.
- [ ] **Step 3: Config cleanup:** delete settings nothing reads (check each with grep), Mac/MPS comments.
- [ ] **Step 4: Old docs:** fix stale numbers and Mac-only instructions (grep for `98.1`, `0.9995`, `MPS`, `MacBook`); remove the SSL workaround from TROUBLESHOOTING.md.
- [ ] **Step 5: Tests pass; commit** "Bring the report, README and docs up to date with the three-model results" (why: one consistent set of numbers everywhere).

### Task 8: Slides

**Files:**
- Rebuild: `create_ppt.py` → `Deepfake_Detection_Presentation.pptx`

- [ ] **Step 1: Read the `anthropic-skills:pptx` skill**, then rebuild the script: 16:9, one clean theme, real figures, numbers read from the JSON files at build time. Slides: title (extends DL project) · problem · dataset · why these two models · pipeline · training setup side by side · training curves · test results · side-by-side comparison (accuracy, errors, trained weights, training time, energy, file size, GPU memory, latency, throughput, worst robustness case) · robustness collapse · why: frequency analysis · the fix: robust model before/after · Grad-CAM · errors · live demo (app screenshot) · limitations and future work · conclusion · references.
- [ ] **Step 2: Build and render** to images (PowerPoint export via the pptx skill's method); look at every slide for overflow and overlap; fix.
- [ ] **Step 3: Commit** "Rebuild the slide deck from the current results" (why: old deck showed the Mac run, one model and text-drawn diagrams).

### Task 9: Viva guide and final check

**Files:**
- Create: `docs/VIVA_GUIDE.md`
- Modify: `task.md` (not committed)

- [ ] **Step 1: Write the guide:** 2-minute pitch; demo script (which tab, which sample, what to say); glossary in plain words (transfer learning, fine-tuning, linear probe, ROC-AUC, precision/recall, Grad-CAM, FFT, augmentation); about 25 likely questions with 2–4 line answers, all numbers from the JSON files.
- [ ] **Step 2: Final verification:** full test suite; notebook re-executes cleanly; app test passes; grep RESULTS.md, README, VIVA_GUIDE and slide text for every accuracy figure and compare with the JSON files.
- [ ] **Step 3: Update `task.md`** (remove finished items; leave the user's pending items).
- [ ] **Step 4: Commit** "Add a viva guide with pitch, demo script and likely questions" (why: Dostar must be able to explain every step).
