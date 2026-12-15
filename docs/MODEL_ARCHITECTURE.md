# Model Architecture — Complete Reference (Three Models)

**Project:** Deepfake Image Detection  
**Models:** EfficientNet-B0 (Sections 1–14), EfficientNet-B0 robust (Section 15), CLIP ViT-B/32 linear probe (Section 16)  
**Program:** MSAI — extends my Deep Learning semester project for the Computer Vision course

---

## Table of Contents

1. [What is EfficientNet-B0?](#1-what-is-efficientnet-b0)
2. [Complete Architecture Diagram](#2-complete-architecture-diagram)
3. [Layer-by-Layer Breakdown](#3-layer-by-layer-breakdown)
4. [What is MBConv? (The Core Building Block)](#4-what-is-mbconv)
5. [What is Squeeze-and-Excite?](#5-what-is-squeeze-and-excite)
6. [Our Custom Classifier Head](#6-our-custom-classifier-head)
7. [Parameter Count](#7-parameter-count)
8. [Transfer Learning Strategy](#8-transfer-learning-strategy)
9. [Phase 1 — Frozen Training](#9-phase-1--frozen-training)
10. [Phase 2 — Full Fine-Tuning](#10-phase-2--full-fine-tuning)
11. [Data Augmentation](#11-data-augmentation)
12. [Training Configuration](#12-training-configuration)
13. [Final Results](#13-final-results)
14. [Quick Reference Card](#14-quick-reference-card)
15. [Model 3 — EfficientNet-B0 (Robust)](#15-model-3--efficientnet-b0-robust)
16. [Model 2 — CLIP ViT-B/32 Linear Probe](#16-model-2--clip-vit-b32-linear-probe)
17. [The Three Models Side by Side](#17-the-three-models-side-by-side)

---

## 1. What is EfficientNet-B0?

EfficientNet-B0 is a **Convolutional Neural Network** introduced by Google Brain in 2019.  
It is the **smallest and most efficient** model in the EfficientNet family (B0 to B7).

### The Problem It Solves

Traditional CNNs scale in only ONE direction to get better accuracy:

```
Option 1 — Deeper:   Add more layers
Option 2 — Wider:    Add more channels (filters)
Option 3 — Bigger:   Use larger input images

Problem: Scaling one dimension alone is inefficient and wasteful.
```

### EfficientNet Solution — Compound Scaling

EfficientNet scales **all three dimensions together** in a balanced way:

```
                    Depth × Width × Resolution
                          (all at once)

EfficientNet-B0 : baseline (smallest)  ← We use this
EfficientNet-B1 : slightly bigger
EfficientNet-B2 : bigger
...
EfficientNet-B7 : largest (best accuracy, slowest)
```

### Why EfficientNet-B0 for Our Project?

| Model | Parameters | ImageNet Accuracy | Training Speed |
|-------|-----------|-------------------|----------------|
| ResNet-50 | 25.6M | 76.1% | Slow |
| VGG-16 | 138M | 71.5% | Very Slow |
| **EfficientNet-B0** | **5.3M** | **77.1%** | **Fast** ✅ |
| EfficientNet-B7 | 66M | 84.4% | Very Slow |

EfficientNet-B0 gives the **best accuracy per parameter** — perfect for training on a single consumer GPU (our run used a GTX 1660 SUPER).

---

## 2. Complete Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          INPUT IMAGE                                    │
│                       (224 × 224 × 3)                                  │
│                    3 channels: R, G, B                                  │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[0]  ──  STEM CONV                                             │
│                                                                         │
│  Conv2d(3 → 32, kernel=3×3, stride=2, padding=1)                       │
│  BatchNorm2d(32)                                                        │
│  SiLU Activation                                                        │
│                                                                         │
│  Input : 224 × 224 × 3     Output : 112 × 112 × 32                     │
│  Params: 928                                                            │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[1]  ──  STAGE 1                                               │
│                                                                         │
│  1 × MBConv1  (expansion=1, kernel=3×3, stride=1)                      │
│  Channels: 32 → 16                                                      │
│  Learns: Basic edges, color gradients                                   │
│                                                                         │
│  Input : 112 × 112 × 32    Output : 112 × 112 × 16                     │
│  Params: 1,448                                                          │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[2]  ──  STAGE 2                                               │
│                                                                         │
│  2 × MBConv6  (expansion=6, kernel=3×3, stride=2 then 1)               │
│  Channels: 16 → 24                                                      │
│  Learns: Simple textures, gradients                                     │
│                                                                         │
│  Input : 112 × 112 × 16    Output : 56 × 56 × 24                       │
│  Params: 16,714                                                         │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[3]  ──  STAGE 3                                               │
│                                                                         │
│  2 × MBConv6  (expansion=6, kernel=5×5, stride=2 then 1)               │
│  Channels: 24 → 40                                                      │
│  Learns: Skin texture, surface patterns                                 │
│                                                                         │
│  Input : 56 × 56 × 24      Output : 28 × 28 × 40                       │
│  Params: 46,640                                                         │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[4]  ──  STAGE 4                                               │
│                                                                         │
│  3 × MBConv6  (expansion=6, kernel=3×3, stride=2 then 1)               │
│  Channels: 40 → 80                                                      │
│  Learns: Shape features, face contours                                  │
│                                                                         │
│  Input : 28 × 28 × 40      Output : 14 × 14 × 80                       │
│  Params: 242,930                                                        │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[5]  ──  STAGE 5                                               │
│                                                                         │
│  3 × MBConv6  (expansion=6, kernel=5×5, stride=1)                      │
│  Channels: 80 → 112                                                     │
│  Learns: Eye/nose/mouth regions                                         │
│                                                                         │
│  Input : 14 × 14 × 80      Output : 14 × 14 × 112                      │
│  Params: 543,148                                                        │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[6]  ──  STAGE 6  ← HEAVIEST STAGE (43% of all params)        │
│                                                                         │
│  4 × MBConv6  (expansion=6, kernel=5×5, stride=2 then 1)               │
│  Channels: 112 → 192                                                    │
│  Learns: Complex facial features, blending boundaries                   │
│                                                                         │
│  Input : 14 × 14 × 112     Output : 7 × 7 × 192                        │
│  Params: 2,026,348                                                      │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[7]  ──  STAGE 7                                               │
│                                                                         │
│  1 × MBConv6  (expansion=6, kernel=3×3, stride=1)                      │
│  Channels: 192 → 320                                                    │
│  Learns: High-level face representation                                 │
│                                                                         │
│  Input : 7 × 7 × 192       Output : 7 × 7 × 320                        │
│  Params: 717,232                                                        │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  features[8]  ──  HEAD CONV                                             │
│                                                                         │
│  Conv2d(320 → 1280, kernel=1×1, stride=1)                              │
│  BatchNorm2d(1280)                                                      │
│  SiLU Activation                                                        │
│                                                                         │
│  Input : 7 × 7 × 320       Output : 7 × 7 × 1280                       │
│  Params: 412,160                                                        │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  GLOBAL AVERAGE POOLING                                                 │
│                                                                         │
│  Takes the average of each 7×7 feature map                             │
│  7 × 7 × 1280  →  1 × 1 × 1280  =  1280-dim vector                    │
│                                                                         │
│  No parameters — just an averaging operation                            │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  OUR CUSTOM CLASSIFIER HEAD                                             │
│  (We replaced the original ImageNet 1000-class head)                   │
│                                                                         │
│  Dropout(p=0.30)           ← Prevents overfitting                      │
│  Linear(1280 → 512)        ← 655,360 params                            │
│  ReLU()                    ← Non-linearity                             │
│  Dropout(p=0.15)           ← Lighter dropout                           │
│  Linear(512 → 2)           ← 1,026 params                              │
│                                                                         │
│  Output: [logit_fake, logit_real]                                      │
│          → Softmax → [P(fake), P(real)]                                │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         PREDICTION                                      │
│                                                                         │
│  If P(fake) > P(real) → "FAKE"                                         │
│  If P(real) > P(fake) → "REAL"                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Layer-by-Layer Breakdown

| Index | Name | Operation | Input Shape | Output Shape | Params |
|-------|------|-----------|-------------|--------------|--------|
| features[0] | Stem Conv | Conv2d(3→32, k=3, s=2) + BN + SiLU | 224×224×3 | 112×112×32 | 928 |
| features[1] | Stage 1 | 1 × MBConv1 (expand=1, k=3, s=1) | 112×112×32 | 112×112×16 | 1,448 |
| features[2] | Stage 2 | 2 × MBConv6 (expand=6, k=3, s=2) | 112×112×16 | 56×56×24 | 16,714 |
| features[3] | Stage 3 | 2 × MBConv6 (expand=6, k=5, s=2) | 56×56×24 | 28×28×40 | 46,640 |
| features[4] | Stage 4 | 3 × MBConv6 (expand=6, k=3, s=2) | 28×28×40 | 14×14×80 | 242,930 |
| features[5] | Stage 5 | 3 × MBConv6 (expand=6, k=5, s=1) | 14×14×80 | 14×14×112 | 543,148 |
| features[6] | Stage 6 | 4 × MBConv6 (expand=6, k=5, s=2) | 14×14×112 | 7×7×192 | 2,026,348 |
| features[7] | Stage 7 | 1 × MBConv6 (expand=6, k=3, s=1) | 7×7×192 | 7×7×320 | 717,232 |
| features[8] | Head Conv | Conv2d(320→1280, k=1) + BN + SiLU | 7×7×320 | 7×7×1280 | 412,160 |
| — | Global Avg Pool | Average each 7×7 map | 7×7×1280 | 1280-dim | 0 |
| classifier | Our Head | Dropout→Linear→ReLU→Dropout→Linear | 1280-dim | 2-dim | 656,898 |
| **TOTAL** | | | | | **4,664,446** |

> **Note:**  
> `k` = kernel size, `s` = stride, `expand` = expansion ratio, `BN` = BatchNorm, `s=2` halves spatial size

---

## 4. What is MBConv?

**MBConv** = Mobile Inverted Bottleneck Convolution.  
It is the **core building block** of EfficientNet, borrowed from MobileNetV2.

### Inside One MBConv6 Block

```
Input Tensor  (e.g. 40 channels)
       │
       ▼
┌──────────────────────────────────────────┐
│  STEP 1 — EXPAND (1×1 Conv)             │
│  40 → 240 channels  (×6 expansion)      │
│  BatchNorm + SiLU                        │
│  Purpose: Create rich feature space      │
└─────────────────┬────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────┐
│  STEP 2 — DEPTHWISE CONV (5×5 or 3×3)  │
│  240 channels → 240 channels            │
│  One filter per channel (not cross)     │
│  BatchNorm + SiLU                        │
│  Purpose: Spatial feature extraction    │
└─────────────────┬────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────┐
│  STEP 3 — SQUEEZE & EXCITE              │
│  Learn which channels matter most       │
│  (Attention mechanism)                  │
└─────────────────┬────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────┐
│  STEP 4 — PROJECT (1×1 Conv)            │
│  240 → 80 channels  (compress back)     │
│  BatchNorm  (no activation here)        │
│  Purpose: Reduce to target channels     │
└─────────────────┬────────────────────────┘
                  │
            ┌─────┴──────┐
            │            │
            │  + Skip    │  (Add input directly to output
            │ Connection │   only when shapes match)
            └─────┬──────┘
                  │
                  ▼
            Output Tensor (80 channels)
```

### Why Depthwise Conv? — Efficiency

```
Regular Conv2d (3×3, 40 input → 80 output):
  Parameters = 3 × 3 × 40 × 80 = 28,800

Depthwise Separable Conv (same result):
  Depthwise :  3 × 3 × 40       =    360
  Pointwise :  1 × 1 × 40 × 80  =  3,200
  Total      :                     3,560   ← 8x fewer parameters!
```

### MBConv1 vs MBConv6

| | MBConv1 | MBConv6 |
|--|---------|---------|
| Expansion ratio | ×1 (no expansion) | ×6 (expand then compress) |
| Used in | Stage 1 only | All other stages |
| Intermediate channels | Same as input | 6× input channels |

---

## 5. What is Squeeze-and-Excite?

Squeeze-and-Excite (SE) is an **attention mechanism** that learns which channels (feature maps) are most useful.

```
Feature maps (e.g. 240 channels, 14×14 each)
       │
       ▼
SQUEEZE — Global Average Pool
  14 × 14 × 240  →  1 × 1 × 240  (one number per channel)
       │
       ▼
EXCITATION — Two FC layers
  240  →  10  →  240
  (compress then expand)
  Sigmoid activation → values between 0 and 1
       │
       ▼
SCALE — Multiply
  Each channel multiplied by its learned importance score

  Channel 5  score = 0.92  → this channel matters a lot
  Channel 18 score = 0.12  → this channel is less useful
  Channel 99 score = 0.87  → this channel matters a lot
       │
       ▼
Output: Same shape, but important channels amplified
```

> **Why this matters for deepfakes:**  
> SE allows the model to learn that certain feature maps (e.g. those detecting blending boundaries or skin texture inconsistencies) are more important than others — automatically.

---

## 6. Our Custom Classifier Head

The original EfficientNet-B0 ends with:
```
Linear(1280 → 1000)   ← ImageNet: 1000 classes
```

We replaced it with:
```python
nn.Sequential(
    nn.Dropout(p=0.30),       # Drop 30% of neurons randomly
    nn.Linear(1280, 512),     # 1280-dim → 512-dim
    nn.ReLU(inplace=True),    # Non-linearity
    nn.Dropout(p=0.15),       # Lighter dropout
    nn.Linear(512, 2),        # 512-dim → 2-dim [fake, real]
)
```

### Why This Design?

```
Dropout(0.30):
  Randomly disables 30% of neurons during training
  Forces the network to not rely on any single neuron
  Reduces overfitting significantly

Linear(1280 → 512):
  Compresses the 1280-dim feature vector
  Learns which combinations of features indicate fake/real
  512 is a good middle ground (not too big, not too small)

ReLU:
  Adds non-linearity
  Without this, the two linear layers collapse into one

Dropout(0.15):
  Lighter second dropout
  Additional regularization before final decision

Linear(512 → 2):
  Final classification layer
  2 outputs: one for fake, one for real
  The higher logit wins after Softmax
```

### Output Interpretation

```
Raw output (logits): [-1.2, 3.4]
After Softmax:       [0.021, 0.979]

→ P(fake) = 2.1%
→ P(real) = 97.9%
→ Prediction: REAL (confidence: 97.9%)
```

> **Class Index Convention** (PyTorch ImageFolder alphabetical order):  
> Index 0 = `fake`  
> Index 1 = `real`

---

## 7. Parameter Count

### By Component

| Component | Parameters | % of Total |
|-----------|-----------|------------|
| features[0] — Stem Conv | 928 | 0.02% |
| features[1] — Stage 1 | 1,448 | 0.03% |
| features[2] — Stage 2 | 16,714 | 0.36% |
| features[3] — Stage 3 | 46,640 | 1.00% |
| features[4] — Stage 4 | 242,930 | 5.21% |
| features[5] — Stage 5 | 543,148 | 11.65% |
| features[6] — Stage 6 ⭐ | 2,026,348 | 43.45% |
| features[7] — Stage 7 | 717,232 | 15.38% |
| features[8] — Head Conv | 412,160 | 8.84% |
| **Our Classifier Head** | **656,898** | **14.09%** |
| **TOTAL** | **4,664,446** | **100%** |

### Visual Distribution

```
features[6] Stage 6  ████████████████████████████████████  43.45%
features[7] Stage 7  ████████████                          15.38%
Our Classifier       ████████████                          14.09%
features[8] Head     ███████                                8.84%
features[5] Stage 5  █████████                             11.65%
features[4] Stage 4  ███                                    5.21%
features[3] Stage 3  █                                      1.00%
features[2] Stage 2  ▌                                      0.36%
features[1] Stage 1  ▏                                      0.03%
features[0] Stem     ▏                                      0.02%
```

> Stage 6 alone holds **43%** of all parameters — it is where the most complex feature learning happens.

---

## 8. Transfer Learning Strategy

### Why Transfer Learning?

```
Training from scratch needs:         Transfer Learning needs:
  - Millions of images                 - Thousands of images ✅
  - Weeks of training                  - Hours of training ✅
  - Expensive GPUs                     - One consumer GPU works fine ✅
  - Risk of poor generalization        - Starts with strong features ✅
```

### The Key Insight

EfficientNet-B0 was trained on **ImageNet** (1.2M images, 1000 classes).  
It already knows how to detect:

```
Early layers  (features[0-2]):
  Edges, colors, gradients, basic textures
  → Universal — useful for ANY image task

Middle layers (features[3-5]):
  Shapes, patterns, skin textures, face parts
  → Semi-universal — very useful for face analysis

Deep layers   (features[6-8]):
  Complex face features, object parts, high-level patterns
  → Task-specific — we fine-tune these for deepfake artifacts
```

We do NOT train from scratch — we **transfer** these learned features and then adapt them for deepfake detection.

---

## 9. Phase 1 — Frozen Training

**Duration:** Epochs 1 – 3  
**Learning Rate:** 1e-3  
**Optimizer:** Adam

### What is Frozen?

```
features[0]  Stem Conv    ❌ FROZEN  — weights locked, no gradient
features[1]  Stage 1      ❌ FROZEN  — weights locked, no gradient
features[2]  Stage 2      ❌ FROZEN  — weights locked, no gradient
features[3]  Stage 3      ❌ FROZEN  — weights locked, no gradient
features[4]  Stage 4      ❌ FROZEN  — weights locked, no gradient
features[5]  Stage 5      ❌ FROZEN  — weights locked, no gradient
features[6]  Stage 6      ❌ FROZEN  — weights locked, no gradient
features[7]  Stage 7      ❌ FROZEN  — weights locked, no gradient
features[8]  Head Conv    ❌ FROZEN  — weights locked, no gradient
──────────────────────────────────────────────────────────────────
Our Classifier            ✅ TRAINS  — only this updates
  Dropout → Linear(1280→512) → ReLU → Dropout → Linear(512→2)
```

### Parameters in Phase 1

```
Frozen     : 4,007,548 params  (86% of total)
Trainable  :   656,898 params  (14% of total)
```

### Why Do This First?

```
Problem if we unfreeze everything from the start:
  - Classifier has random weights
  - Random gradients flow back into backbone
  - Destroys carefully learned ImageNet features
  - Training becomes unstable

Solution — Phase 1:
  - Only train the classifier (random weights → good weights)
  - Backbone stays intact with ImageNet knowledge
  - After 3 epochs: classifier has learned to USE existing features
  - Now safe to unfreeze backbone
```

### How It Works in Code

```python
# src/models/efficientnet.py
def freeze_backbone(self):
    for param in self.backbone.features.parameters():
        param.requires_grad = False

# src/train.py — Phase 1 optimizer
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE   # 1e-3
)
```

---

## 10. Phase 2 — Full Fine-Tuning

**Duration:** Epochs 4 – 10  
**Learning Rate:** 1e-4 (10x smaller than Phase 1)  
**Optimizer:** Adam (new instance, reset)

### What is Unfrozen?

```python
model.unfreeze_backbone()   # num_layers=None → ALL layers unfrozen
```

```
features[0]  Stem Conv    ✅ UNFROZEN  — now trains
features[1]  Stage 1      ✅ UNFROZEN  — now trains
features[2]  Stage 2      ✅ UNFROZEN  — now trains
features[3]  Stage 3      ✅ UNFROZEN  — now trains
features[4]  Stage 4      ✅ UNFROZEN  — now trains
features[5]  Stage 5      ✅ UNFROZEN  — now trains
features[6]  Stage 6      ✅ UNFROZEN  — now trains
features[7]  Stage 7      ✅ UNFROZEN  — now trains
features[8]  Head Conv    ✅ UNFROZEN  — now trains
──────────────────────────────────────────────────────────────────
Our Classifier            ✅ TRAINS   — continues training
```

### Parameters in Phase 2

```
Frozen     :         0 params  (0% of total)
Trainable  : 4,664,446 params  (100% of total)
```

### Why Lower Learning Rate (1e-4)?

```
If LR = 1e-3 (same as Phase 1):
  Large weight updates
  Destroys the ImageNet features we want to keep
  Network forgets what it learned from 1.2M images
  Performance drops catastrophically

If LR = 1e-4 (10x smaller):
  Small, careful weight updates
  Backbone features adapt slowly and gently
  Model fine-tunes toward deepfake patterns
  ImageNet knowledge preserved + deepfake patterns learned
```

### What Fine-Tuning Achieves

```
Before Phase 2:
  Backbone detects: general image features (edges, textures, shapes)
  
After Phase 2:
  Backbone detects: deepfake-specific artifacts
    - GAN blending boundaries
    - Unnatural skin texture smoothness
    - Eye reflection inconsistencies
    - Frequency-domain artifacts
```

---

## 11. Data Augmentation

### What Augmentation Is (and Is NOT)

```
❌ NOT this:
  100,000 images → augmentation → 200,000 images saved on disk

✅ THIS:
  100,000 training images on disk (never changes)
       ↓
  Each batch load during training:
  Random transform applied in RAM (on-the-fly)
       ↓
  Model sees augmented version
       ↓
  Next epoch: same image, different random transform
```

### Our Augmentation Pipeline

Applied **only during training** — never on validation or test:

| Transform | Probability | Effect |
|-----------|-------------|--------|
| `RandomHorizontalFlip` | 50% | Mirror left-right |
| `RandomRotation(±15°)` | Always | Slight tilt |
| `ColorJitter(0.4, 0.4, 0.4, 0.1)` | Always | Brightness, contrast, saturation, hue |
| `RandomResizedCrop(224, scale=(0.85, 1.0))` | Always | Random crop of 85-100% of the image, resized to 224 |
| `RandomGrayscale` | 5% | Convert to grayscale |
| `RandomErasing` | 10% | Random rectangular occlusion |
| `GaussianBlur` | 10% | Slight blur |
| `Normalize(ImageNet mean/std)` | Always | Standardize pixel values |

### Why Augmentation Helps

```
Without augmentation (10 epochs):
  Model sees each image exactly 10 times (same)
  → Memorizes training set → Overfitting

With augmentation (10 epochs):
  Model sees each image 10 times (different version each time)
  → Learns robust features → Better generalization
  
Effectively: 100,000 images × 10 epochs = 1,000,000 unique variations
```

---

## 12. Training Configuration

### Hyperparameters

| Parameter | Value | Reason |
|-----------|-------|--------|
| Input Size | 224 × 224 | EfficientNet-B0 standard |
| Batch Size | 32 | Fits in GPU memory (CUDA, or Apple MPS / CPU as fallback) |
| Total Epochs | 10 | Sufficient with transfer learning |
| Phase 1 Epochs | 3 | Enough to train classifier |
| Phase 2 Epochs | 7 | Fine-tune backbone |
| Phase 1 LR | 1e-3 | Higher — safe with frozen backbone |
| Phase 2 LR | 1e-4 | Lower — protect ImageNet weights |
| Weight Decay | 1e-4 | L2 regularization |
| Optimizer | Adam | Adaptive learning rate |
| LR Scheduler | CosineAnnealingLR | Smooth LR decay |
| Loss Function | CrossEntropyLoss | Multi-class classification |
| Label Smoothing | 0.1 | Prevents overconfidence |
| Gradient Clipping | max_norm=1.0 | Prevents exploding gradients |
| Early Stopping | patience=5 | Stop if no improvement |
| Dropout (head) | 0.30 / 0.15 | Regularization |

### Loss Function — CrossEntropy with Label Smoothing

```
Standard CrossEntropy targets:
  Real image → [0.0, 1.0]  (100% sure it's real)
  Fake image → [1.0, 0.0]  (100% sure it's fake)

With Label Smoothing (0.1):
  Real image → [0.05, 0.95]  (slightly less confident)
  Fake image → [0.95, 0.05]  (slightly less confident)

Why? Prevents model from becoming overconfident
     Better calibrated probabilities
     Reduces overfitting
```

### Cosine Annealing LR Schedule

```
LR value
  │\
  │ \
  │  \
  │   \___
  │       \_____
  │             \______
  └──────────────────── Epoch

Starts high → gradually decreases → near zero at end
Helps escape local minima early, fine-grained at end
```

---

## 13. Final Results

### Training Summary

| Phase | Epochs | LR | Layers Trained | Best Val Acc |
|-------|--------|-----|----------------|-------------|
| Phase 1 | 1 – 3 | 1e-3 | Classifier only (656K params) | 84.20% |
| Phase 2 | 4 – 10 | 1e-4 | ALL (4.66M params) | **99.94%** |

### Checkpoint History

| Checkpoint | Epoch | Val Accuracy | Val Loss |
|------------|-------|-------------|----------|
| efficientnet_epoch_2.pth | 2 | 81.58% | 0.477 |
| efficientnet_epoch_4.pth | 4 | 99.37% | 0.212 |
| efficientnet_epoch_6.pth | 6 | 99.71% | 0.205 |
| efficientnet_epoch_8.pth | 8 | 99.90% | 0.201 |
| **efficientnet_best.pth** ⭐ (= epoch 10) | **10** | **99.94%** | **0.200** |

> **Note:** Validation accuracy kept improving to the last epoch, so the best checkpoint is epoch 10.  
> We still load `efficientnet_best.pth` (chosen by validation accuracy) for inference, not simply the last epoch.
>
> The robust EfficientNet is in Section 15, the CLIP linear probe in Section 16, and all three side by side in Section 17.

### Test Set Results

| Metric | Score | Meaning |
|--------|-------|---------|
| **Accuracy** | **99.935%** | 19,987 / 20,000 correct |
| **Precision** | **99.97%** | When model says FAKE, it's right 99.97% of the time (fake is the positive class) |
| **Recall** | **99.90%** | Model catches 99.90% of ALL fake images |
| **F1-Score** | **99.93%** | Balanced precision-recall score |
| **ROC-AUC** | **0.999999** | Near-perfect class separation |

### Confusion Matrix

```
                    PREDICTED
                  Fake   │   Real
               ──────────┼──────────
  Actual Fake │   9,990  │    10    │  ← Only 10 fakes missed!
  Actual Real │       3  │  9,997   │
               ──────────┴──────────

TP = 9,990  (Fake correctly identified)
FN =    10  (Fake wrongly called Real — only 0.10%!)
FP =     3  (Real wrongly called Fake)
TN = 9,997  (Real correctly identified)
```

---

## 14. Quick Reference Card

```
┌──────────────────────────────────────────────────────────────┐
│             EFFICIENTNET-B0 QUICK REFERENCE                  │
├──────────────────────────────────────────────────────────────┤
│  Total layers (features)    :  9  (features[0] to [8])      │
│  Total MBConv blocks        :  16 blocks across 7 stages     │
│  Total parameters           :  4,664,446  (~4.7M)           │
├──────────────────────────────────────────────────────────────┤
│  PHASE 1  (Epochs 1–3)                                       │
│    Frozen    : ALL 9 feature stages                          │
│    Trainable : Classifier only (656,898 params = 14%)        │
│    LR        : 1e-3                                          │
├──────────────────────────────────────────────────────────────┤
│  PHASE 2  (Epochs 4–10)                                      │
│    Frozen    : Nothing (0 params frozen)                     │
│    Trainable : ALL 9 stages + Classifier (4,664,446 = 100%)  │
│    LR        : 1e-4  (10x smaller to protect ImageNet)       │
├──────────────────────────────────────────────────────────────┤
│  HEAVIEST STAGE  : features[6] Stage 6  (2,026,348 = 43%)   │
│  FEATURE VECTOR  : 1280-dim (after Global Avg Pool)          │
│  CLASSIFIER HEAD : 1280 → 512 → 2                            │
├──────────────────────────────────────────────────────────────┤
│  BEST CHECKPOINT : Epoch 10 (Val Acc: 99.94%)               │
│  TEST ACCURACY   : 99.935%                                   │
│  TEST RECALL     : 99.90%  (catches 9,990 / 10,000 fakes)   │
│  TEST ROC-AUC    : 0.999999                                  │
└──────────────────────────────────────────────────────────────┘
```

---

## 15. Model 3 — EfficientNet-B0 (Robust)

The robust model has **exactly the same architecture** as model 1: same backbone, same 1280 → 512 → 2 head, same 4,664,446 weights, same two-phase training. Only its training images differ.

| | EfficientNet-B0 | EfficientNet-B0 (robust) |
|---|---|---|
| Architecture | Sections 2–7 | Identical |
| Training images | Standard augmentation (Section 11) | The same, plus: half the images get one random damage first (JPEG 30–95, blur σ 0.3–2 px, noise std 0.01–0.1, or downscale 0.25–0.9) |
| Training time | 65.3 min | 88.2 min |
| Best checkpoint | Epoch 10, val 99.94% | Epoch 9, val 99.92% |
| Test accuracy (clean) | 99.935% (13 mistakes) | 99.910% (18 mistakes) |
| Worst accuracy under damage | 50.0% (blur, downscale) | 94.84% (noise std 0.1) |
| Weights file | `saved_models/efficientnet_best.pth` | `saved_models/efficientnet_robust_best.pth` |

Why the same architecture: changing only the data makes the comparison clean. Any difference in results comes from the damage training. The full story (the collapse, the fix, the frequency evidence) is in `docs/TECHNICAL_DEEP_DIVE.md`, Chapters 17 and 18.

---

## 16. Model 2 — CLIP ViT-B/32 Linear Probe

CLIP's image encoder is a **Vision Transformer**, not a CNN. It cuts the image into patches and lets every patch look at every other patch through self-attention. It was pre-trained by OpenAI on 400 million image–caption pairs to match images with their captions. We keep it frozen and train one linear layer on its output.

### Architecture Diagram

```
Input image (224 × 224 × 3), ImageNet-normalised
        │
        ▼  imagenet_to_clip_normalization  (switch to CLIP's mean/std, no weights)
        │
        ▼  Patch embedding: Conv 32×32, stride 32, 3 → 768 channels, no bias
        │     7 × 7 = 49 patches → 49 tokens of 768 numbers
        │
        ▼  + class token (1 × 768)  → 50 tokens
        ▼  + position embedding (50 × 768)
        ▼  LayerNorm (ln_pre)
        │
        ▼  12 × transformer block  (each: LayerNorm → 12-head self-attention → add;
        │                                 LayerNorm → MLP 768 → 3,072 → 768 → add)
        │
        ▼  LayerNorm (ln_post) on the class token only
        ▼  Projection 768 → 512
        │
        ▼  Scale to length 1 (L2 normalisation)          ── FROZEN up to here ──
        │
        ▼  Linear 512 → 2                                ── TRAINED (1,026 weights) ──
        │
Output: 2 logits [fake, real]
```

### Parameter Count by Component (measured)

| Component | Shape | Weights | Trained? |
|---|---|---|---|
| Patch embedding (`conv1`) | 768 × 3 × 32 × 32 | 2,359,296 | No |
| Class token | 768 | 768 | No |
| Position embedding | 50 × 768 | 38,400 | No |
| LayerNorm before the blocks (`ln_pre`) | 2 × 768 | 1,536 | No |
| 12 transformer blocks | 12 × 7,087,872 | 85,054,464 | No |
| LayerNorm after the blocks (`ln_post`) | 2 × 768 | 1,536 | No |
| Projection (`proj`) | 768 × 512 | 393,216 | No |
| **Encoder total** | | **87,849,216** | **No** |
| Linear probe (`classifier`) | 512 × 2 + 2 | 1,026 | **Yes** |
| **Model total** | | **87,850,242** | 0.001% trained |

### Inside One Transformer Block (7,087,872 weights)

| Part | What it does | Weights |
|---|---|---|
| LayerNorm 1 | Rescales each token's 768 numbers to mean 0, spread 1, then applies a learned scale and shift | 1,536 |
| Self-attention, 12 heads | Every token builds a query, key and value (768 → 3 × 768); attention weights = softmax(Q·Kᵀ / √64); the output is projected back to 768 | 2,362,368 |
| LayerNorm 2 | As above | 1,536 |
| MLP | 768 → 3,072 → 768 with QuickGELU in between, applied to each token on its own | 4,722,432 |

Each part is added back to its input (a residual connection): `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`. The residual path lets gradients and information pass straight through 12 layers, the same reason MBConv blocks use skip connections (Section 4).

### Why Linear Probe, Not Fine-Tuning

| | Linear probe (ours) | Full fine-tuning of CLIP |
|---|---|---|
| Weights trained | 1,026 | 87,850,242 |
| Training time | 7.5 min (features extracted once) | About 3 hours for 10 epochs (estimate) |
| What it tests | Do CLIP's general features already separate real from fake? | Can CLIP be reshaped into a fake detector? |
| Risk | Cannot learn new low-level cues | Can damage the pre-trained features (feature distortion) |

The probe follows Ojha et al. (CVPR 2023), who found that a linear probe on frozen CLIP features generalises to new fake generators better than end-to-end training. Every training type, from zero-shot to LoRA to full fine-tuning, is explained in `docs/TECHNICAL_DEEP_DIVE.md`, Chapter 16.

### Results

| | Value |
|---|---|
| Best validation accuracy | 94.69% (epoch 150 of 300) |
| Test accuracy | 94.575% (1,085 mistakes: 525 fakes missed, 560 real faces flagged) |
| ROC-AUC | 0.9878 |
| Worst accuracy under damage | 70.0% (JPEG quality 30) |

---

## 17. The Three Models Side by Side

| | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|---|
| Network family | CNN | CNN | Vision Transformer |
| Pre-trained on | ImageNet (1.28 M labelled photos) | ImageNet | 400 M image–caption pairs |
| Input | 224 × 224, ImageNet normalisation | Same | Same, switched to CLIP normalisation inside the model |
| Feature vector | 1,280 | 1,280 | 512, scaled to length 1 |
| Head | 1280 → 512 → 2 with dropout | Same | 512 → 2 |
| Total weights | 4,664,446 | 4,664,446 | 87,850,242 |
| Trained weights | 4,664,446 (100%) | 4,664,446 (100%) | 1,026 (0.001%) |
| Training recipe | Head 3 epochs at 1e-3, then all weights at 1e-4 (LP-FT) | Same + damage augmentation | Probe only: Adam 1e-2, 300 epochs on cached features |
| Training time | 65.3 min | 88.2 min | 7.5 min |
| Test accuracy | 99.935% | 99.910% | 94.575% |
| Worst case under damage | 50.0% | 94.84% | 70.0% |
| GPU throughput (batch 128) | 1,047 images/s | 1,048 images/s | 322 images/s |
| Weights file | 18.8 MB | 18.8 MB | 351.4 MB |
| Grad-CAM | Yes | Yes | No (no convolutional feature map) |

---

## Related Files

| File | Purpose |
|------|---------|
| `src/models/efficientnet.py` | Model class — freeze/unfreeze/forward |
| `src/models/clip_probe.py` | Frozen CLIP encoder + linear layer |
| `src/train.py` | Two-phase training loop (both EfficientNets) |
| `src/train_clip.py` | CLIP feature extraction + probe training |
| `src/degradations.py` | Damage augmentation for the robust model |
| `src/config.py` | All hyperparameters |
| `src/dataset.py` | Augmentation pipeline |
| `src/evaluate.py` | Metrics computation |
| `src/gradcam.py` | Grad-CAM explainability |
| `saved_models/efficientnet_best.pth` | Best trained weights (Epoch 10) |
| `saved_models/efficientnet_robust_best.pth` | Robust model weights (Epoch 9) |
| `saved_models/clip_best.pth` | CLIP encoder + probe (Epoch 150) |
| `experiments/efficientnet/training_history.json` | Full 10-epoch history |
| `reports/metrics/*_metrics.json` | Test set results per model |
| `reports/metrics/benchmark.json` | Cost and speed per model |

---

*Last updated: December 2026 — three models, MSAI Computer Vision course*
