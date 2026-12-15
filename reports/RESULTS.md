# Results: Real vs StyleGAN-Fake Face Detection

Three models, the same data split, the same test images.
All numbers below are read from files this repo produces (paths given in each section).

## 1. Summary

| Question | Answer |
|---|---|
| Which model is most accurate on clean test images? | **EfficientNet-B0: 99.935%**, robust EfficientNet 99.910%, CLIP 94.575% (13, 18 and 1,085 mistakes out of 20,000) |
| Which is cheapest to train? | **CLIP**: 1,026 trained weights and 7.5 minutes, against 4.66 million weights and 65 minutes (88 for the robust model) |
| Which holds up when images are damaged? | **Robust EfficientNet**: never below 94.8% at any tested level. The original EfficientNet drops to coin-flip level with a 1.5 px blur or at half resolution; CLIP declines gradually to 70.0% |
| Why does the original fail? | A Fourier analysis shows the largest real-vs-fake gap in the fine-detail bands (band 5 of 6); a 1 px blur removes 75-81% of the gap in the two finest bands (section 6) |
| Which is cheapest to serve? | **EfficientNet** (either): 1,047 images/s against CLIP's 322 on the GPU, 13 ms against 30 ms per image on the CPU, 18.8 MB against 351 MB of weights (section 8) |
| Main lesson | Near-perfect accuracy on a clean benchmark is not a robust detector. Training on damaged images fixes nearly all of the weakness at the same serving cost |

## 2. Setup

```mermaid
flowchart LR
    A[140k face images<br/>256x256] --> B[Train 100k<br/>Val 20k<br/>Test 20k]
    B --> C[EfficientNet-B0<br/>fine-tuned end to end]
    B --> R[EfficientNet-B0 robust<br/>same, half the training images damaged]
    B --> D[CLIP ViT-B/32<br/>frozen + 1 linear layer]
    C --> E[Test metrics<br/>confusion matrix, ROC]
    R --> E
    D --> E
    C --> F[Robustness test<br/>JPEG, blur, noise, downscale]
    R --> F
    D --> F
    F --> G[Frequency analysis<br/>why blur hurts]
    E --> H[Benchmark<br/>size, memory, speed, cost]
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

| | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|---|
| Idea | Take an ImageNet-trained CNN and retrain all of it on faces | The same, but half of the training images are damaged first (Wang et al., CVPR 2020) | Keep a big image-text model frozen; train only one linear layer on its image features (Ojha et al., CVPR 2023) |
| Pretrained on | ImageNet (1.3M labelled photos) | ImageNet | 400M image-caption pairs from the web (OpenAI CLIP) |
| Total parameters | 4,664,446 | 4,664,446 | 87,850,242 |
| Trained parameters | 4,664,446 (all) | 4,664,446 (all) | 1,026 (one 512x2 layer) |
| Training | 2 phases: 3 epochs head only (Adam, LR 1e-3), then full fine-tuning (Adam, LR 1e-4, weight decay 1e-4); cosine LR; label smoothing 0.1; early stopping on val loss (patience 5); best epoch by val accuracy | Same | Image features computed once; linear layer trained 300 epochs (Adam, LR 1e-2, cosine decay); best epoch by val accuracy |
| Augmentation | Random crop (85-100%), flip, rotation up to 15°, color jitter, 5% grayscale, 10% random erasing | Same, plus: with probability 0.5, one random damage on the 256 px image first: JPEG quality 30-95, blur sigma 0.3-2 px, noise std 0.01-0.1, or downscale 0.25-0.9 (`src/degradations.py`) | None (encoder is frozen, features are fixed) |

The EfficientNet-B0 head is new: 1280 → 512 → 2 with dropout (656,898 weights) on the 4.0M-weight ImageNet backbone.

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

### EfficientNet-B0 (robust)

Log: `experiments/efficientnet_robust/train_log.txt`, history: `experiments/efficientnet_robust/training_history.json`.

| Epoch | Phase | Train acc | Val acc | Val loss |
|---|---|---|---|---|
| 1 | head only | 70.91% | 78.85% | 0.503 |
| 2 | head only | 73.42% | 80.22% | 0.495 |
| 3 | head only | 74.95% | 83.25% | 0.462 |
| 4 | full fine-tuning | 89.81% | 98.92% | 0.220 |
| 5 | full fine-tuning | 95.29% | 99.58% | 0.209 |
| 6 | full fine-tuning | 96.59% | 99.65% | 0.206 |
| 7 | full fine-tuning | 97.45% | 99.72% | 0.204 |
| 8 | full fine-tuning | 98.11% | 99.84% | 0.201 |
| 9 | full fine-tuning | 98.48% | **99.92%** | 0.201 |
| 10 | full fine-tuning | 98.73% | 99.91% | 0.200 |

Training time: 88.2 minutes. Best epoch: 9.

![Robust EfficientNet training curves](../experiments/efficientnet_robust/training_curves.png)

| Observation | What it means |
|---|---|
| Every epoch is a few points behind the original model in training accuracy | Damaged training images are a harder task, as intended |
| Validation accuracy (clean images) ends at 99.92%, as high as the original | Learning from damaged images did not cost accuracy on clean images |
| 88 vs 65 minutes | Epoch 1 took 24 minutes because the 100,000 images were read from a cold hard disk; later epochs took 6-9 minutes. The extra image processing adds little (about 0.7 ms per image) |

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

| Metric | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe | What it means |
|---|---|---|---|---|
| Accuracy | **99.935%** | 99.910% | 94.575% | Share of all 20,000 test images classified correctly |
| Fakes caught (recall) | 99.90% | **99.95%** | 94.75% | Share of the 10,000 fakes the model flags as fake |
| Precision (fake) | **99.97%** | 99.87% | 94.42% | When the model says "fake", how often it is right |
| F1 score | **99.93%** | 99.91% | 94.58% | One number that balances precision and recall |
| ROC-AUC | **0.999999** | 0.9999 | 0.9878 | 1.0 = the fake score ranks every fake above every real image |
| Fakes missed | 10 | **5** | 525 | Fakes that would slip through |
| Real faces flagged | **3** | 13 | 560 | Real people wrongly called fake |
| Trained parameters | 4,664,446 | 4,664,446 | 1,026 | Weights learned for this task |

Speed, memory and size are in section 8 (measured by `src/benchmark.py`). Every prediction is saved per image in
`reports/metrics/{model}_predictions.csv`; these files were re-created on 15 December with identical metrics for the
two original models.

| EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|
| ![EfficientNet confusion matrix](figures/efficientnet_confusion_matrix.png) | ![Robust EfficientNet confusion matrix](figures/efficientnet_robust_confusion_matrix.png) | ![CLIP confusion matrix](figures/clip_confusion_matrix.png) |
| ![EfficientNet ROC curve](figures/efficientnet_roc_curve.png) | ![Robust EfficientNet ROC curve](figures/efficientnet_robust_roc_curve.png) | ![CLIP ROC curve](figures/clip_roc_curve.png) |

| Observation | What it means |
|---|---|
| The robust model makes 18 mistakes instead of 13 | On clean images the two EfficientNets are practically equal (0.025 points apart) |
| It misses fewer fakes (5 vs 10) but flags more real faces (13 vs 3) | Its scores lean slightly more towards "fake"; a different threshold would trade one for the other |

## 5. Robustness to image degradation

Each test image is degraded before it reaches the model. The original EfficientNet and CLIP never saw JPEG, blur,
noise or downscaling during training; the robust EfficientNet saw them at random levels (section 7).

| Degradation | Levels | What it imitates |
|---|---|---|
| JPEG | quality 90, 70, 50, 30 | Re-saving / messaging apps |
| Blur | Gaussian sigma 0.5, 1, 1.5, 2 px | Out-of-focus or smoothed images |
| Noise | Gaussian std 0.02, 0.05, 0.1 (0-1 pixel scale) | Low-light camera noise |
| Downscale | factor 0.75, 0.5, 0.25, then back up | Thumbnails, low-resolution uploads |

Degradation is applied to the original 256 px image, before the usual resize to 224 px.
Results: `reports/metrics/robustness.json`, log: `reports/metrics/robustness_log.txt`.

Each cell is test accuracy, with ROC-AUC in brackets. **Bold** = best model at that level.

| Degradation | Level | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|---|---|
| none | | **99.9%** (1.000) | **99.9%** (1.000) | 94.6% (0.988) |
| JPEG quality | 90 | 99.7% (1.000) | **99.8%** (1.000) | 84.6% (0.981) |
| JPEG quality | 70 | 98.7% (0.999) | **99.5%** (1.000) | 86.5% (0.955) |
| JPEG quality | 50 | 97.2% (0.996) | **99.2%** (1.000) | 81.6% (0.956) |
| JPEG quality | 30 | 91.2% (0.978) | **98.4%** (0.999) | 70.0% (0.937) |
| Blur sigma | 0.5 | 99.8% (1.000) | **99.9%** (1.000) | 93.9% (0.987) |
| Blur sigma | 1.0 | 55.0% (0.931) | **99.7%** (1.000) | 91.6% (0.975) |
| Blur sigma | 1.5 | 50.0% (0.709) | **99.0%** (0.999) | 86.1% (0.951) |
| Blur sigma | 2.0 | 50.0% (0.663) | **97.7%** (0.998) | 77.1% (0.912) |
| Noise std | 0.02 | 96.2% (0.993) | **99.4%** (1.000) | 82.1% (0.951) |
| Noise std | 0.05 | 88.5% (0.948) | **98.2%** (0.999) | 81.7% (0.922) |
| Noise std | 0.1 | 57.2% (0.643) | **94.8%** (0.993) | 76.8% (0.880) |
| Downscale factor | 0.75 | 75.3% (0.983) | **99.7%** (1.000) | 92.1% (0.978) |
| Downscale factor | 0.5 | 50.0% (0.807) | **99.4%** (1.000) | 89.8% (0.963) |
| Downscale factor | 0.25 | 50.0% (0.695) | **96.3%** (0.995) | 77.6% (0.911) |
| **Worst case** | | 50.0% | **94.8%** | 70.0% |

![Robustness](figures/robustness.png)

| Observation | What it means |
|---|---|
| The original EfficientNet stays above 91% under JPEG at every level | Compression keeps the cues it relies on |
| It falls to 50-55% with a blur of 1 px or more, or at half resolution, and calls almost every image "real" (fakes caught: 10% at blur 1.0, 0% at downscale 0.5) | Its near-perfect clean score comes from very fine pixel patterns that StyleGAN leaves behind. Blur and resizing erase exactly those (section 6) |
| In those cases its ROC-AUC (0.93 at blur 1.0, 0.98 at downscale 0.75) is far above its accuracy | Fakes still score higher than real faces, but almost all scores fall below the 0.5 cut-off. Part of the loss is the cut-off, not lost information |
| Strong noise (0.1) makes it call real faces fake (fakes caught stays 93%, accuracy 57%) | Added noise looks like the fine-grained patterns it learned as "fake" |
| CLIP declines gradually everywhere; its worst case is 70.0% (JPEG 30) | Its features describe the image at a coarser level, so small pixel changes matter less |
| CLIP's errors under JPEG and noise are real faces called fake (fakes caught stays 92-99%) | Compressed or noisy real photos look "unusual" to the probe |
| The robust EfficientNet is best at every level and never drops below 94.8% (noise 0.1, where it flags real faces: precision 91.9%) | Training on damaged images taught it cues that survive damage (section 7) |

## 6. Why: frequency analysis

`src/frequency.py` compares the average Fourier spectrum (how much coarse and fine detail an image has) of 2,000
real and 2,000 fake test faces, in 6 bands from coarsest to finest, before and after a 1 px blur.
Results: `reports/metrics/frequency.json`, figure: `reports/figures/frequency_spectrum.png`.

| Band (1 = coarsest, 6 = finest) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Clean: fake minus real (log-magnitude) | -0.031 | -0.064 | -0.067 | -0.066 | -0.075 | -0.057 |
| After 1 px blur | -0.032 | -0.064 | -0.059 | -0.044 | -0.019 | -0.011 |

![Frequency spectrum](figures/frequency_spectrum.png)

| Observation | What it means |
|---|---|
| Fakes have less energy than real faces in every band; the gap peaks in band 5 (-0.075) | StyleGAN reproduces the face but not all of a camera photo's fine texture (as Durall et al., CVPR 2020, report for GANs) |
| A 1 px blur shrinks the gap in band 5 from -0.075 to -0.019 (75% gone) and in band 6 from -0.057 to -0.011 (81% gone), and leaves the coarse bands unchanged | Blur erases exactly the difference the original EfficientNet relied on, which explains its collapse to 50% |
| This is a difference in class averages | It agrees with the robustness test and Grad-CAM, but does not prove what the network looks at |

## 7. The fix: robust EfficientNet

Same network, same two-phase recipe, same seed. Only the training data changes: half of the training images get one
random damage first (`RandomDegradation`, `src/degradations.py`), following Wang et al. (CVPR 2020).

| Damage | Random range in training | Levels in the robustness test |
|---|---|---|
| JPEG quality | 30-95 | 90, 70, 50, 30 |
| Blur sigma | 0.3-2.0 px | 0.5, 1, 1.5, 2 |
| Noise std | 0.01-0.1 | 0.02, 0.05, 0.1 |
| Downscale factor | 0.25-0.9 | 0.75, 0.5, 0.25 |

| | EfficientNet-B0 | EfficientNet-B0 (robust) | What it means |
|---|---|---|---|
| Clean test accuracy | 99.935% | 99.910% | 5 more mistakes in 20,000 |
| Fakes missed / real faces flagged | 10 / 3 | 5 / 13 | It leans slightly more towards "fake" |
| Worst case under damage | 50.0% | 94.8% | The weakness is almost gone |
| Accuracy at blur 1 px | 55.0% | 99.7% | |
| Accuracy at half resolution | 50.0% | 99.4% | |
| Training time | 65.3 min | 88.2 min | JPEG and blur run on the CPU; the first epoch also read from a cold hard disk |
| Serving cost | Same | Same | Same network and weights size |

The robust model saw the same kinds of damage that it is tested on (at random levels), so this shows the weakness can
be fixed, not robustness to damage it has never seen (section 10).

**Known flaw in this run:** the 4 data-loading workers each held a copy of the damage transform's random generator in the same state, so they drew the same damage sequence. The model therefore saw about a quarter as many distinct damages as intended, and the damage draws did not follow seed 42. A final code review found this; `src/degradations.py` now draws from each worker's own seed (`test_random_degradation_follows_each_workers_seed`). The reported model was trained before the fix; retraining would give it more varied damage and is not expected to change the conclusion.

## 8. Cost and serving

Measured by `src/benchmark.py` on the GTX 1660 SUPER (125 W power limit) and the CPU of the same machine.
Results: `reports/metrics/benchmark.json`, log: `reports/metrics/benchmark_log.txt`.

| | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe | What it means |
|---|---|---|---|---|
| Trained weights | 4,664,446 | 4,664,446 | 1,026 | What training has to change |
| Total weights | 4,664,446 | 4,664,446 | 87,850,242 | What every prediction has to run |
| Training time | 65.3 min | 88.2 min | 7.5 min | From each training log |
| Training energy | 0.136 kWh | 0.184 kWh | 0.016 kWh | Time × 125 W; an upper bound, not a measurement |
| Weights file | 18.8 MB | 18.8 MB | 351.4 MB (trained part 4 KB) | CLIP's file holds the whole frozen encoder |
| GPU peak memory (batch 128) | 1,441 MB | 1,441 MB | 834 MB | CLIP needs less: a ViT holds only 50 tokens per layer |
| GPU time per image (batch 1) | 6.7 ms | 6.6 ms | 6.8 ms | One image at a time, the GPU mostly waits on overhead |
| GPU throughput (batch 128) | 1,047 images/s | 1,048 images/s | 322 images/s | Many images at once: CLIP does about 11× the arithmetic |
| CPU time per image | 13.7 ms | 13.0 ms | 29.8 ms | Without a GPU, EfficientNet is about 2× faster |

Speed numbers come only from this benchmark (warm-up, then averaged runs); single timings in the evaluation logs vary
between runs.

## 9. Comparison with the earlier EfficientNet run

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

## 10. Limitations

| Limitation | What it means |
|---|---|
| All fakes come from one generator (StyleGAN), all real faces from one source (FFHQ) | The models may partly learn "FFHQ vs StyleGAN" differences rather than "real vs fake" in general |
| Not tested on diffusion images (e.g. Stable Diffusion), face swaps or video deepfakes | Expect much lower accuracy there; published work shows detectors trained on one generator often fail on others |
| Test images come from the same sources as training images | 99.9% here does not mean 99.9% on images from the internet |
| Faces in the dataset are already aligned and cropped | Real photos need face detection and cropping before the model sees them |
| One training run per model (seed 42), no error bars | Very small differences (e.g. 99.90% vs 99.94% between epochs) may be run-to-run noise |
| CLIP model is the small ViT-B/32 with one linear layer | The original paper used the larger ViT-L/14; a bigger encoder may close part of the gap |
| The robust model's damage draws were repeated across the 4 data-loading workers (fixed in code after training, section 7) | It saw less varied damage than designed, and its run is not exactly repeatable from seed 42 |
| The robust model was trained on the same four kinds of damage it is tested on | It shows the weakness can be fixed, not robustness to unseen damage; holding one kind out of training would test that |
| Speed excludes loading and resizing the image | Real end-to-end time per image is higher |

## 11. Reproduce

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python src/download_data.py --zip path/to/archive.zip   # or no --zip to download with kagglehub
python src/train.py --model efficientnet --epochs 10
python src/evaluate.py --model efficientnet
python src/train_clip.py
python src/evaluate.py --model clip
python src/train.py --model efficientnet_robust --epochs 10
python src/evaluate.py --model efficientnet_robust
python src/robustness.py
python src/frequency.py
python src/benchmark.py
```

| Output | Path |
|---|---|
| Training logs, history, curves | `experiments/{efficientnet,efficientnet_robust,clip}/` |
| Test metrics (JSON) and evaluation logs | `reports/metrics/` |
| Confusion matrices, ROC curves, robustness and frequency plots | `reports/figures/` |
