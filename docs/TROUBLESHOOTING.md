# Troubleshooting Guide

Common issues and solutions for the Deepfake Image Detector project.

---

## Table of Contents

1. [Kaggle API Issues](#1-kaggle-api-issues)
2. [Virtual Environment Issues](#2-virtual-environment-issues)
3. [Package Installation Issues](#3-package-installation-issues)
4. [macOS/Zsh Specific Issues](#4-macoszsh-specific-issues)
5. [Data Issues](#5-data-issues)
6. [Training Issues](#6-training-issues)
7. [Training Fixes & Optimizations Applied](#7-training-fixes--optimizations-applied)
8. [Common Training Errors](#8-common-training-errors)
9. [Issues From the Three-Model Work](#9-issues-from-the-three-model-work-windows-gtx-1660-super)

---

## 1. Kaggle API Issues

### Problem: `KeyError: 'username'`

**Error message:**
```
File ".../kaggle/api/kaggle_api_extended.py", line 688, in build_kaggle_client
    username=self.config_values['username'],
KeyError: 'username'
```

**Cause:**
Kaggle has two authentication systems:
1. **New API Tokens** (KGAT_xxx format) - Not fully supported by CLI yet
2. **Legacy API Credentials** (kaggle.json) - Works with CLI

The CLI expects the legacy format.

**Solution:**

1. Go to https://www.kaggle.com/settings
2. Scroll down to **"Legacy API Credentials"** section (NOT the new API Tokens)
3. Click **"Create New Token"**
4. Download `kaggle.json` file
5. Set it up:

```bash
# Create directory
mkdir -p ~/.kaggle

# Move the file
mv ~/Downloads/kaggle.json ~/.kaggle/

# Set permissions (required!)
chmod 600 ~/.kaggle/kaggle.json

# Verify
cat ~/.kaggle/kaggle.json
# Should show: {"username":"your_username","key":"your_key"}
```

**Verify it works:**
```bash
kaggle datasets list -s deepfake
```

---

### Problem: `kaggle.json` not found

**Solution:**

1. Search for the file:
```bash
find ~ -name "kaggle.json" 2>/dev/null
```

2. Check Downloads folder:
```bash
ls ~/Downloads/ | grep -i kaggle
```

3. If not found, download from Kaggle:
   - Go to https://www.kaggle.com/settings
   - Use **Legacy API Credentials** → **Create New Token**

---

### Problem: `command not found: kaggle`

**Solution:**

1. Activate virtual environment first:
```bash
source venv/bin/activate
```

2. Install kaggle:
```bash
pip install kaggle
```

3. Verify:
```bash
kaggle --version
```

---

## 2. Virtual Environment Issues

### This project on Windows

The environment folder is `.venv` (with a dot) in the project root.

```powershell
.venv\Scripts\Activate.ps1          # PowerShell
.venv\Scripts\activate.bat          # Command Prompt
source .venv/Scripts/activate       # Git Bash
```

You can also skip activation and call the environment's Python directly: `.venv\Scripts\python.exe src\train.py --model efficientnet`.

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The rest of this section is for macOS/Linux, where the folder was called `venv`.

### Problem: `source venv/bin/activate` not working

**Error message:**
```
-bash: venv/bin/activate: No such file or directory
```

**Solution:**

1. Check you're in the right directory:
```bash
pwd
# Should show: .../deepfake-detector
```

2. Check if venv exists:
```bash
ls -la venv/
```

3. If not, create it:
```bash
python3 -m venv venv
```

4. Then activate:
```bash
source venv/bin/activate
```

---

### Problem: Packages installed but not found

**Cause:**
Virtual environment not activated when installing.

**Solution:**

1. Always check prompt shows `(venv)`:
```
(venv) C:\...\deepfake-detector>   (Windows)   or   (venv) user@host ... %   (macOS/Linux)
  ↑
This should be visible
```

2. Verify correct environment:
```bash
which python
# Should show: .../deepfake-detector/venv/bin/python
```

3. If wrong, deactivate and reactivate:
```bash
deactivate
source venv/bin/activate
```

---

## 3. Package Installation Issues

### Problem: `pip install` fails with permission error

**Solution:**
Never use `sudo pip install`. Always use virtual environment:

```bash
source venv/bin/activate
pip install package_name
```

---

### Problem: Package conflicts

**Solution:**
```bash
pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
```

---

### Problem: PyTorch installation issues

**For Windows with an NVIDIA GPU (the main setup, CUDA 12.6):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

**For Intel Macs:**
```bash
pip install torch torchvision torchaudio
```

**For Apple Silicon Macs (M1/M2/M3, optional fallback):**
```bash
pip install torch torchvision torchaudio
# MPS (Metal Performance Shaders) is supported automatically
```

**Verify PyTorch installation:**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

---

## 4. macOS/Zsh Specific Issues

### Problem: `zsh: event not found` errors

**Cause:**
Zsh interprets special characters like `!`, `(`, `)` in commands.

**Solution:**
- Don't copy comments with special characters
- Run commands one at a time
- Or disable history expansion:
```bash
setopt NO_BANG_HIST
```

---

### Problem: Paths with spaces cause errors

**Solution:**
Escape spaces with backslash:
```bash
cd ~/Desktop/MSAI/deep\ learning\ /project\ /deepfake-detector
```

Or use quotes:
```bash
cd "/Users/macbookpro/Desktop/MSAI/deep learning /project /deepfake-detector"
```

**Best practice:** Avoid spaces in project paths!

---

## 5. Data Issues

### Problem: Dataset structure is different than expected

**Solution:**
After extracting, check structure:
```bash
ls -la
find . -type d -maxdepth 3
```

Then reorganize as needed.

---

### Problem: Not enough disk space

**Check disk space:**
```bash
df -h .
```

The 140k dataset needs ~5GB (2GB zip + extracted).

---

## 6. Training Issues

### Problem: CUDA not available

**On a Mac this is NORMAL.** On Windows with an NVIDIA GPU it is not: you probably installed the CPU-only PyTorch. Reinstall with:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

```python
import torch
print(torch.cuda.is_available())  # False is expected on a Mac, True on an NVIDIA GPU setup
```

**For Intel Macs:** Training will use CPU (slower but works)

**For Apple Silicon Macs:** Can use MPS:
```python
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
```

---

### Problem: Out of memory during training

**Solution:**

1. Reduce batch size in `config.py`:
```python
BATCH_SIZE = 16  # or even 8
```

2. Use smaller image size:
```python
IMAGE_SIZE = 160  # instead of 224
```

3. Close other applications

---

### Problem: Training is very slow

**Expected on a CPU-only machine (for example an Intel MacBook).** On the GTX 1660 SUPER, 10 epochs took 65.3 minutes (robust model: 88.2). If only the first epoch is slow, see Section 9 (cold hard disk).

**Tips:**
- Use smaller dataset subset first (1k-5k images)
- Reduce epochs for testing
- Consider using Google Colab for final training

---

## 7. Training Fixes & Optimizations Applied

These are all the issues found during QA and how they were fixed.

---

### Fix 1: SSL Certificate Error (macOS)

**Error:**
```
URLError: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED]>
```

**Safe fix:** update the certificate bundle:
```bash
pip install --upgrade certifi
```

Or skip the download: get the dataset zip manually from Kaggle and run:
```bash
python src/download_data.py --zip path/to/archive.zip
```

Do not turn off SSL certificate checking; it is unsafe and this project does not do it.

---

### Fix 2: Wrong Class Index in evaluate.py

**Bug:**
```python
# WRONG - index 1 is 'real' not 'fake'
all_probabilities.extend(probabilities[:, 1].cpu().numpy())
```

**Cause:**
PyTorch `ImageFolder` assigns labels alphabetically:
- `fake` → index 0
- `real` → index 1

**Fix Applied in `src/evaluate.py`:**
```python
# CORRECT - index 0 = fake (alphabetical order)
all_probabilities.extend(probabilities[:, 0].cpu().numpy())
```

---

### Fix 3: Wrong Probability Labels in predict.py

**Fix Applied in `src/predict.py`:**
```python
# CORRECT
'probabilities': {
    'fake': probabilities[0][0].item(),  # index 0 = fake
    'real': probabilities[0][1].item(),  # index 1 = real
}
```

---

### Fix 4: Wrong Class Names in metrics.py

**Fix Applied in `src/utils/metrics.py`:**
```python
# CORRECT
def print_classification_report(y_true, y_pred, class_names=None):
    if class_names is None:
        class_names = ['fake', 'real']  # Match ImageFolder alphabetical order
```

---

### Fix 5: Missing MPS Seed for Reproducibility

**Fix Applied in `src/utils/helpers.py`:**
```python
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
if torch.backends.mps.is_available():
    torch.mps.manual_seed(seed)  # Added MPS seed
```

---

### Fix 6: PyTorch weights_only Warning

**Fix Applied in `src/utils/helpers.py`:**
```python
checkpoint = torch.load(filepath, map_location=device, weights_only=False)
```

---

### Fix 7: Optimized Hyperparameters

**Fixes Applied in `src/config.py`:**

| Parameter | Before | After | Reason |
|-----------|--------|-------|--------|
| `BATCH_SIZE` | 16 | 32 | 32 fits a 6 GB GPU (and MPS), 2x faster |
| `LEARNING_RATE` | 1e-4 | 1e-3 | Higher LR safe when backbone frozen |
| `FINE_TUNE_LR` | 1e-5 | 1e-4 | Better fine-tuning convergence |
| `NUM_WORKERS` | 2 | 4 | Enough CPU cores to keep the GPU fed |

---

### Fix 8: Label Smoothing

**Fix Applied in `src/train.py`:**
```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

---

### Fix 9: Gradient Clipping

**Fix Applied in `src/train.py`:**
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

### Fix 10: Improved Data Augmentation

**Fix Applied in `src/dataset.py`:**
```python
transforms.RandomGrayscale(p=0.05),
transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
```

---

### Fix 11: Safety Checkpoint Saving (Every 2 Epochs)

**Fix Applied in `src/train.py`:**
```python
# Save best model
if val_acc > best_val_acc:
    save_checkpoint(..., f"{model_name}_best.pth")

# Save every 2 epochs as backup
if epoch % 2 == 0:
    save_checkpoint(..., f"{model_name}_epoch_{epoch}.pth")
```

---

## 8. Common Training Errors

### Error: RuntimeError: CUDA / MPS backend out of memory

**Fix:**
```python
# In src/config.py, reduce batch size
BATCH_SIZE = 16  # reduce from 32
```

---

### Error: DataLoader worker crashed

**Fix:**
```python
# In src/config.py
NUM_WORKERS = 0  # Disable multiprocessing
```

---

### Error: No such file or directory for checkpoint

**Cause:** Model not trained yet.

**Fix:** Train first:
```bash
python src/train.py --model efficientnet --epochs 10
```

---

### Error: CUDA/MPS tensor mismatch

```
RuntimeError: Expected all tensors to be on the same device
```

**Fix:** Already handled in train.py:
```python
model = model.to(DEVICE)
images, labels = images.to(DEVICE), labels.to(DEVICE)
```

---

## 9. Issues From the Three-Model Work (Windows, GTX 1660 SUPER)

These came up while training the robust model and the CLIP probe and building the app, notebook and slides.

| Problem | Cause | What to do |
|---|---|---|
| The first epoch is very slow (about 2 batches/s), later epochs fast (about 11 batches/s) | The images sit on a hard disk (HDD). The first pass reads 100,000 files from disk; after that Windows keeps them in RAM (32 GB) | Nothing to fix in code. Don't run other heavy disk work during the first epoch. On an SSD the difference mostly disappears |
| `Can't pickle local object` when training with `num_workers > 0` | On Windows, data-loading workers are separate processes, and every transform must be picklable. A `lambda` is not | Use `functools.partial(function, level)` instead, which is why every damage function in `src/degradations.py` takes the level as its first argument |
| `cv2.data.haarcascades` or `CascadeClassifier` missing | OpenCV 5 removed the old Haar cascade face detectors | The project uses YuNet (`cv2.FaceDetectorYN`). Its model file `saved_models/face_detection_yunet_2023mar.onnx` (232 KB) is committed in git; if it is missing, download it again from the `opencv_zoo` repository on GitHub |
| App says "No face found: the whole image is used" | No face scored above 0.7 confidence: the face is too small, turned away, or covered | Use a photo where the face is large and frontal, or turn off "Crop to the face first". The answer on an uncropped photo is less reliable, because the models only saw tightly cropped faces |
| App shows fewer than three models | The app lists only models whose `saved_models/<name>_best.pth` exists. `.pth` files are not in git (too large) | Download them from the `demo-assets` release (README, Setup), or train the missing model |
| App says "No trained models found" | No `_best.pth` file at all in `saved_models/` | As above |
| Compare tab says "No test results found" | `reports/metrics/*_metrics.json` missing | Run `python src/evaluate.py --model <name>` for each model |
| First CLIP run downloads about 350 MB | open_clip fetches OpenAI's weights the first time and caches them | Needs internet once, for training and evaluation only; the app loads the trained checkpoint and works offline |
| CLIP probe learns very slowly at learning rate 1e-3 | Its features are scaled to length 1, so the layer needs large weights to give confident answers | We use 1e-2 with cosine decay over 300 epochs; 30 epochs at 1e-3 had not converged |
| Robust model: train accuracy (98.7%) below validation accuracy (99.9%) | Half the training images are damaged on purpose; validation images are clean | Not a bug |
| Original model gets exactly 50% on blurred images | It calls every blurred face real (0% of fakes caught) | Not a bug in the test: it is the finding that led to the robust model (Deep Dive, Chapter 17) |
| Speed numbers change between runs (for example 5.8 vs 7.0 ms per image) | GPU clock speed and background programs vary | `src/benchmark.py` warms up before timing and averages many runs; quote only `reports/metrics/benchmark.json` |
| Notebook stops with a timeout | A cell ran longer than nbconvert's default limit | `jupyter nbconvert --to notebook --execute --inplace notebooks/deepfake_analysis.ipynb --ExecutePreprocessor.timeout=1200`. Keep `RUN_TRAINING = False` (the default) so it loads the saved models instead of retraining |
| Tests fight a running training job for the GPU | Both want GPU memory | Run the tests on the CPU: `CUDA_VISIBLE_DEVICES="" python -m pytest -q` (Git Bash) |
| Streamlit app reachable from other computers | Streamlit listens on all network interfaces by default | `.streamlit/config.toml` sets `server.address = "localhost"`, so only this computer can open it |

---

## Quick Debug Checklist

When something goes wrong, check these in order:

```
□ Am I in the right directory? (pwd)
□ Is virtual environment activated? (check for (venv) in prompt)
□ Is the package installed? (pip list | grep package_name)
□ Is the file/folder I need actually there? (ls -la)
□ Did I read the full error message?
□ Did I try the command one step at a time?
```

---

## QA Checklist (All Passed)

```
[OK] src/config.py         - Optimized hyperparameters
[OK] src/dataset.py        - Correct augmentation, ImageNet normalization
[OK] src/train.py          - Label smoothing, grad clipping, dual checkpoints
[OK] src/evaluate.py       - Correct class index (fake=0, real=1)
[OK] src/predict.py        - Correct probability labels
[OK] src/gradcam.py        - Correct target layer for EfficientNet
[OK] src/models/efficientnet.py   - freeze/unfreeze verified
[OK] src/utils/helpers.py  - MPS seed, weights_only fix
[OK] src/utils/metrics.py  - Correct class names
[OK] app/streamlit_app.py  - Model loading, prediction display
[OK] data/processed/train  - 100,000 images (50k real + 50k fake)
[OK] data/processed/val    - 20,000 images balanced
[OK] data/processed/test   - 20,000 images balanced
[OK] src/degradations.py   - damage functions + RandomDegradation (tests/test_degradations.py)
[OK] src/train_clip.py     - CLIP features extracted once, probe trained
[OK] src/frequency.py      - radial spectrum and band differences (tests/test_frequency.py)
[OK] src/face_crop.py      - YuNet crop matches dataset framing (tests/test_face_crop.py)
[OK] src/benchmark.py      - training time, energy, speed, memory (tests/test_benchmark.py)
[OK] src/comparison.py     - one table for app, notebook and slides (tests/test_comparison.py)
[OK] app/streamlit_app.py  - four tabs, AppTest (tests/test_app.py)
```

---

*Last updated: December 2026 — three models, robustness, app and slides*
