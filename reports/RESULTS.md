# Results: Real vs StyleGAN-Fake Face Detection

Two models, the same data split, the same test images.
All numbers below are read from files this repo produces (paths given in each section).

## 1. Summary

| Question | Answer |
|---|---|
| Which model is more accurate on clean test images? | **EfficientNet-B0: 99.935%** vs CLIP 94.575% (13 vs 1,085 errors out of 20,000) |
| Which is cheaper to train? | **CLIP**: 1,026 trained weights and 7.5 minutes, vs 4.66 million weights and 65 minutes |
| Which holds up when images are degraded? | **CLIP** under blur and downscaling; **EfficientNet** under JPEG. EfficientNet drops to coin-flip level with a 1.5 px blur or at half resolution |
| Speed per image | Similar: 5.8 ms (EfficientNet) vs 6.7 ms (CLIP) on a GTX 1660 SUPER |
| Main lesson | Near-perfect accuracy on a clean benchmark is not the same as a robust detector. EfficientNet's signal lives in fine pixel detail that ordinary image processing removes |

## 2. Setup

```mermaid
flowchart LR
    A[140k face images<br/>256x256] --> B[Train 100k<br/>Val 20k<br/>Test 20k]
    B --> C[EfficientNet-B0<br/>fine-tuned end to end]
    B --> D[CLIP ViT-B/32<br/>frozen + 1 linear layer]
    C --> E[Test metrics<br/>confusion matrix, ROC]
    D --> E
    C --> F[Robustness test<br/>JPEG, blur, noise, downscale]
    D --> F
```

### Data

| Item | Value | What it means |
|---|---|---|
| Dataset | Kaggle "140k Real and Fake Faces" (xhlulu) | Public benchmark; anyone can rerun this |
| Real images | 70,000 from FFHQ (Flickr faces) | Photos of real people |
| Fake images | 70,000 made by StyleGAN | Faces of people who do not exist |
| Split | Train 100,000 / Val 20,000 / Test 20,000, each 50% real, 50% fake | The test images are never used for training or for picking the best epoch |
| Input size | 256x256, resized to 224x224 | Standard input size for both models |
| Positive class | **fake** | "Precision" and "recall" below are about catching fakes |

### Models

| | EfficientNet-B0 | CLIP linear probe |
|---|---|---|
| Idea | Take an ImageNet-trained CNN and retrain all of it on faces | Keep a big image-text model frozen; train only one linear layer on its image features (Ojha et al., CVPR 2023) |
| Pretrained on | ImageNet (1.3M labelled photos) | 400M image-caption pairs from the web (OpenAI CLIP) |
| Total parameters | 4,664,446 | 87,850,242 |
| Trained parameters | 4,664,446 (all) | 1,026 (one 512x2 layer) |
| Training | 2 phases: 3 epochs head only (Adam, LR 1e-3), then full fine-tuning (Adam, LR 1e-4, weight decay 1e-4); cosine LR; label smoothing 0.1; early stopping on val loss (patience 5); best epoch by val accuracy | Image features computed once; linear layer trained 300 epochs (Adam, LR 1e-2, cosine decay); best epoch by val accuracy |
| Augmentation | Random crop (85-100%), flip, rotation up to 15°, color jitter, 5% grayscale, 10% random erasing | None (encoder is frozen, features are fixed) |

### Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GTX 1660 SUPER (6 GB) |
| OS | Windows 11 |
| Framework | PyTorch 2.14 + CUDA 12.6, open_clip 4.3 |
| Precision | FP32 (mixed precision was 2x slower on this GPU in a benchmark) |
| Seed | 42 |

## 3. Training

### EfficientNet-B0

Log: `experiments/efficientnet/train_log.txt`, history: `experiments/efficientnet/training_history.json`.

| Epoch | Phase | Train acc | Val acc | Val loss |
|---|---|---|---|---|
| 1 | head only | 73.43% | 81.08% | 0.483 |
| 2 | head only | 76.14% | 81.58% | 0.477 |
| 3 | head only | 77.89% | 84.20% | 0.446 |
| 4 | full fine-tuning | 93.14% | 99.37% | 0.212 |
| 5 | full fine-tuning | 97.57% | 99.73% | 0.205 |
| 6 | full fine-tuning | 98.40% | 99.71% | 0.205 |
| 7 | full fine-tuning | 98.89% | 99.72% | 0.204 |
| 8 | full fine-tuning | 99.18% | 99.90% | 0.201 |
| 9 | full fine-tuning | 99.46% | 99.90% | 0.200 |
| 10 | full fine-tuning | 99.55% | **99.94%** | 0.200 |

Training time: 65.3 minutes. Best epoch: 10 (this checkpoint is used for all tests below).

![EfficientNet training curves](../experiments/efficientnet/training_curves.png)

| Observation | What it means |
|---|---|
| Head-only training stops near 84% | ImageNet features alone do not separate real from StyleGAN faces well; the network has to learn new features |
| One epoch of full fine-tuning jumps to 99.4% | The useful signal is fine image texture that frozen ImageNet features do not capture; the whole network has to adapt |
| Validation accuracy is above training accuracy | Training images are augmented (cropped, rotated, partly erased) and dropout is on, so training is the harder task |
| Validation loss stays near 0.20 | With label smoothing 0.1 the lowest possible loss is 0.199, so the model is at its floor, not stuck |
| No early stop | Validation loss kept improving slightly, so all 10 epochs ran |

### CLIP linear probe

Log: `experiments/clip/train_log.txt`, history: `experiments/clip/training_history.json`.

| Epoch | Train acc | Val acc | Val loss |
|---|---|---|---|
| 1 | 80.57% | 85.57% | 0.369 |
| 10 | 92.67% | 92.64% | 0.196 |
| 50 | 94.41% | 94.29% | 0.149 |
| 100 | 94.62% | 94.61% | 0.142 |
| 150 | 94.71% | **94.69%** | 0.140 |
| 300 | 94.77% | 94.67% | 0.139 |

Feature extraction: 7.1 minutes (once, for 120,000 images). Training the linear layer: under 30 seconds for 300 epochs.
Best epoch: 150.

![CLIP training curves](../experiments/clip/training_curves.png)

| Observation | What it means |
|---|---|
| Accuracy is flat from epoch 100 to 300 | The probe has converged; more training would not help |
| Train and validation accuracy are equal (94.8% vs 94.7%) | Not overfitting. The limit is what the frozen CLIP features contain, not the training |
| A first run (30 epochs, LR 1e-3, no decay) stopped at 90.09% while still improving | Too few steps for a layer on length-1 features. Rerun with LR 1e-2 and cosine decay over 300 epochs (log kept in `archive/clip_30_epochs/`) |

## 4. Test results (20,000 images)

Metrics: `reports/metrics/{model}_metrics.json`. Logs: `reports/metrics/{model}_eval_log.txt`.

| Metric | EfficientNet-B0 | CLIP linear probe | What it means |
|---|---|---|---|
| Accuracy | **99.935%** | 94.575% | Share of all 20,000 test images classified correctly |
| Fakes caught (recall) | 99.90% | 94.75% | Share of the 10,000 fakes the model flags as fake |
| Precision (fake) | 99.97% | 94.42% | When the model says "fake", how often it is right |
| F1 score | 99.93% | 94.58% | One number that balances precision and recall |
| ROC-AUC | 0.999999 | 0.9878 | 1.0 = the fake score ranks every fake above every real image |
| Fakes missed | 10 | 525 | Fakes that would slip through |
| Real faces flagged | 3 | 560 | Real people wrongly called fake |
| Trained parameters | 4,664,446 | 1,026 | Weights learned for this task |
| Latency | 5.8 ms / image | 6.7 ms / image | GTX 1660 SUPER, batch of 1, image already loaded |

| EfficientNet-B0 | CLIP linear probe |
|---|---|
| ![EfficientNet confusion matrix](figures/efficientnet_confusion_matrix.png) | ![CLIP confusion matrix](figures/clip_confusion_matrix.png) |
| ![EfficientNet ROC curve](figures/efficientnet_roc_curve.png) | ![CLIP ROC curve](figures/clip_roc_curve.png) |

## 5. Robustness to image degradation

Each test image is degraded before it reaches the model. Neither model saw JPEG, blur, noise or downscaling during training.

| Degradation | Levels | What it imitates |
|---|---|---|
| JPEG | quality 90, 70, 50, 30 | Re-saving / messaging apps |
| Blur | Gaussian sigma 0.5, 1, 1.5, 2 px | Out-of-focus or smoothed images |
| Noise | Gaussian std 0.02, 0.05, 0.1 (0-1 pixel scale) | Low-light camera noise |
| Downscale | factor 0.75, 0.5, 0.25, then back up | Thumbnails, low-resolution uploads |

Degradation is applied to the original 256 px image, before the usual resize to 224 px.
Results: `reports/metrics/robustness.json`, log: `reports/metrics/robustness_log.txt`.

Each cell is test accuracy, with ROC-AUC in brackets. **Bold** = better model at that level.

| Degradation | Level | EfficientNet-B0 | CLIP linear probe |
|---|---|---|---|
| none | | **99.9%** (1.000) | 94.6% (0.988) |
| JPEG quality | 90 | **99.7%** (1.000) | 84.6% (0.981) |
| JPEG quality | 70 | **98.7%** (0.999) | 86.5% (0.955) |
| JPEG quality | 50 | **97.2%** (0.996) | 81.6% (0.956) |
| JPEG quality | 30 | **91.2%** (0.978) | 70.0% (0.937) |
| Blur sigma | 0.5 | **99.8%** (1.000) | 93.9% (0.987) |
| Blur sigma | 1.0 | 55.0% (0.931) | **91.6%** (0.975) |
| Blur sigma | 1.5 | 50.0% (0.709) | **86.1%** (0.951) |
| Blur sigma | 2.0 | 50.0% (0.663) | **77.1%** (0.912) |
| Noise std | 0.02 | **96.2%** (0.993) | 82.1% (0.951) |
| Noise std | 0.05 | **88.5%** (0.948) | 81.7% (0.922) |
| Noise std | 0.1 | 57.2% (0.643) | **76.8%** (0.880) |
| Downscale factor | 0.75 | 75.3% (0.983) | **92.1%** (0.978) |
| Downscale factor | 0.5 | 50.0% (0.807) | **89.8%** (0.963) |
| Downscale factor | 0.25 | 50.0% (0.695) | **77.6%** (0.911) |

![Robustness](figures/robustness.png)

| Observation | What it means |
|---|---|
| EfficientNet stays above 91% under JPEG at every level | Compression keeps the cues it relies on |
| EfficientNet falls to 50-55% with a blur of 1 px or more, or at half resolution, and calls almost every image "real" (fakes caught: 10% at blur 1.0, 0% at downscale 0.5) | Its near-perfect clean score comes from very fine pixel patterns that StyleGAN leaves behind. Blur and resizing erase exactly those |
| In those cases its ROC-AUC (0.93 at blur 1.0, 0.98 at downscale 0.75) is far above its accuracy | Fakes still score higher than real faces, but almost all scores fall below the 0.5 cut-off. Part of the loss is the cut-off, not lost information |
| Strong noise (0.1) makes EfficientNet call real faces fake (fakes caught stays 93%, accuracy 57%) | Added noise looks like the fine-grained patterns it learned as "fake" |
| CLIP declines gradually everywhere; its worst case is 70.0% (JPEG 30) | Its features describe the image at a coarser level, so small pixel changes matter less |
| CLIP's errors under JPEG and noise are real faces called fake (fakes caught stays 92-99%) | Compressed or noisy real photos look "unusual" to the probe |
| Neither model saw these degradations in training | Training EfficientNet with blur, resize and JPEG augmentation is the clear next step |

## 6. Comparison with the earlier EfficientNet run

The model was first trained on a MacBook Pro (Apple MPS). That run's reported precision and recall were
computed for the "real" class, not "fake". Below they are recomputed for "fake" from the same predictions.
Earlier files are kept in `archive/mac_run/`.

| | Earlier run (MacBook Pro, Apple MPS) | This run (GTX 1660 SUPER) | What it means |
|---|---|---|---|
| Best validation accuracy | 97.99% (epoch 8) | 99.94% (epoch 10) | |
| Test accuracy | 98.125% | 99.935% | Errors drop from 375 to 13 |
| Fakes caught (recall) | 96.40% (360 missed) | 99.90% (10 missed) | The big gain is in catching fakes |
| Precision (fake) | 99.84% (15 real flagged) | 99.97% (3 real flagged) | |
| F1 score | 98.09% | 99.93% | |
| ROC-AUC | 0.9995 | 0.999999 | |

What changed between the runs:

| Change | Why |
|---|---|
| Training crop: `Resize(256) + RandomCrop(224)` became `RandomResizedCrop(224, scale 0.85-1.0)` | Test images are the full 256 px image shrunk to 224 px. The old crop showed the model faces at a larger scale than at test time. The new crop includes the full image, so training and test scales match |
| Metrics computed with "fake" as the positive class | The question is "did we catch the fake?" |
| Hardware: Apple MPS to NVIDIA CUDA, same batch size (32) and seed (42) | |

The scale fix is the most likely cause of the gain, but it was not tested in isolation (no separate ablation run).

## 7. Limitations

| Limitation | What it means |
|---|---|
| All fakes come from one generator (StyleGAN), all real faces from one source (FFHQ) | The models may partly learn "FFHQ vs StyleGAN" differences rather than "real vs fake" in general |
| Not tested on diffusion images (e.g. Stable Diffusion), face swaps or video deepfakes | Expect much lower accuracy there; published work shows detectors trained on one generator often fail on others |
| Test images come from the same sources as training images | 99.9% here does not mean 99.9% on images from the internet |
| Faces in the dataset are already aligned and cropped | Real photos need face detection and cropping before the model sees them |
| One training run per model (seed 42), no error bars | Very small differences (e.g. 99.90% vs 99.94% between epochs) may be run-to-run noise |
| CLIP model is the small ViT-B/32 with one linear layer | The original paper used the larger ViT-L/14; a bigger encoder may close part of the gap |
| Latency excludes loading and resizing the image | Real end-to-end time per image is higher |

## 8. Reproduce

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python src/download_data.py --zip path/to/archive.zip   # or no --zip to download with kagglehub
python src/train.py --model efficientnet --epochs 10
python src/evaluate.py --model efficientnet
python src/train_clip.py
python src/evaluate.py --model clip
python src/robustness.py
```

| Output | Path |
|---|---|
| Training logs, history, curves | `experiments/{efficientnet,clip}/` |
| Test metrics (JSON) and evaluation logs | `reports/metrics/` |
| Confusion matrices, ROC curves, robustness plot | `reports/figures/` |
