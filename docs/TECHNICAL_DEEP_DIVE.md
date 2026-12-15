# Deepfake Image Detection: Technical Deep Dive

## Document Information
- **Project**: Deepfake Image Detector (Semester Project)
- **Purpose**: Complete technical reference for understanding the entire project
- **Approach**: Zero assumed knowledge — everything explained from basics
- **Last Updated**: December 2026 — three models (EfficientNet-B0, robust EfficientNet-B0, CLIP linear probe), robustness, frequency analysis, face cropping, cost and serving

---

# TABLE OF CONTENTS

1. [Chapter 1: Understanding the Problem](#chapter-1-understanding-the-problem)
   - What is a Deepfake?
   - History of Deepfakes
   - Types of Deepfakes
   - Why Detection Matters
   - Our Project Goal

2. [Chapter 2: Digital Images Fundamentals](#chapter-2-digital-images-fundamentals)
   - What is a Digital Image?
   - Pixels and Color Channels
   - Image as Numbers
   - Image Formats and Quality

3. [Chapter 3: Introduction to Neural Networks](#chapter-3-introduction-to-neural-networks)
   - What is Machine Learning?
   - What is a Neural Network?
   - How Neurons Work
   - Layers in a Neural Network
   - Forward Propagation
   - Loss Functions
   - Backpropagation and Learning

4. [Chapter 4: Convolutional Neural Networks (CNN)](#chapter-4-convolutional-neural-networks-cnn)
   - Why CNNs for Images?
   - Convolution Operation
   - Filters/Kernels
   - Feature Maps
   - Pooling Layers
   - Fully Connected Layers
   - Complete CNN Architecture

5. [Chapter 5: Transfer Learning](#chapter-5-transfer-learning)
   - What is Transfer Learning?
   - Why Transfer Learning Works
   - Pre-trained Models
   - Fine-tuning vs Feature Extraction
   - When to Use Transfer Learning

6. [Chapter 6: EfficientNet Architecture](#chapter-6-efficientnet-architecture)
   - The Problem EfficientNet Solves
   - Compound Scaling
   - MBConv Blocks
   - Why EfficientNet for Our Project

7. [Chapter 7: Binary Classification](#chapter-7-binary-classification)
   - What is Classification?
   - Binary vs Multi-class
   - Probability and Sigmoid
   - Decision Threshold

8. [Chapter 8: Evaluation Metrics](#chapter-8-evaluation-metrics)
   - Accuracy
   - Precision
   - Recall
   - F1-Score
   - Confusion Matrix
   - ROC Curve and AUC

9. [Chapter 9: Python Environment Setup](#chapter-9-python-environment-setup)
   - What is a Virtual Environment?
   - Why Virtual Environments Matter
   - Package Management with pip
   - Our Required Libraries
   - Setting Up the Environment

10. [Chapter 10: Data Pipeline Concepts](#chapter-10-data-pipeline-concepts)
    - Dataset Options for Deepfake Detection
    - Data Organization Strategy
    - Train/Validation/Test Split
    - PyTorch Dataset and DataLoader
    - Data Augmentation
    - Image Preprocessing

11. [Chapter 11: Training - What We Did](#chapter-11-training---what-we-did)
    - Training Strategy (Two-Phase)
    - Hyperparameters Used
    - Training Results
    - Learning Curves

12. [Chapter 12: Evaluation Results](#chapter-12-evaluation-results)
    - Test Set Performance
    - Confusion Matrix
    - ROC Curve
    - Analysis

13. [Chapter 13: Explainability - Grad-CAM](#chapter-13-explainability---grad-cam)
    - How Grad-CAM Works
    - Our Implementation
    - What It Shows

14. [Chapter 14: Web Application (Streamlit)](#chapter-14-web-application-streamlit)
    - The four tabs
    - How a prediction is made
    - Design choices

15. [Chapter 15: Vision Transformers and CLIP](#chapter-15-vision-transformers-and-clip)
    - How a ViT reads an image (patches, tokens, self-attention)
    - How CLIP was pre-trained (contrastive learning)
    - CLIP's own normalisation

16. [Chapter 16: Ways to Adapt a Pre-trained Model (CLIP Training Types)](#chapter-16-ways-to-adapt-a-pre-trained-model-clip-training-types)
    - Zero-shot, k-NN probe, linear probe
    - Parameter-efficient fine-tuning (LoRA, adapters, prompts)
    - Partial and full fine-tuning, LP-FT, feature distortion
    - Why we chose the linear probe for CLIP

17. [Chapter 17: Robust Training (Model 3)](#chapter-17-robust-training-model-3)
    - The collapse under blur
    - Training on damaged images
    - Results and trade-off

18. [Chapter 18: Frequency Analysis](#chapter-18-frequency-analysis--why-blur-breaks-the-original-model)
    - Frequencies in an image
    - What blur removes, in numbers

19. [Chapter 19: Face Cropping for Real-World Photos](#chapter-19-face-cropping-for-real-world-photos)
    - Domain shift
    - YuNet and the measured crop

20. [Chapter 20: Cost and Serving](#chapter-20-cost-and-serving)
    - Training cost, energy, speed, memory
    - Which model to deploy

21. [Chapter 21: Project Summary](#chapter-21-project-summary)
    - Results, structure, commands, references

---

# CHAPTER 1: UNDERSTANDING THE PROBLEM

## 1.1 What is a Deepfake?

### Simple Definition
A **deepfake** is a fake image, video, or audio that looks and sounds real but was created or manipulated using artificial intelligence (AI).

The word "deepfake" comes from:
- **Deep** = Deep Learning (a type of AI)
- **Fake** = Not real, manipulated

### Real-World Example
Imagine you have a video of Person A talking. Using deepfake technology, someone can:
- Replace Person A's face with Person B's face
- Make it look like Person B said those words
- The result looks completely real to human eyes

This is dangerous because:
- You could make a politician say something they never said
- You could put someone's face in inappropriate content
- You could create fake evidence
- You could spread misinformation

### Technical Definition
A deepfake is **synthetic media** where a person's likeness (face, voice, body) is replaced or manipulated using **deep learning algorithms**, particularly:
- Autoencoders
- Generative Adversarial Networks (GANs)
- Diffusion Models

---

## 1.2 History of Deepfakes

### Timeline

```
2014: GAN Invented
      └── Ian Goodfellow introduces Generative Adversarial Networks
      └── Foundation technology for generating realistic images

2017: "Deepfakes" Term Born
      └── Reddit user "deepfakes" posts AI-generated face-swap videos
      └── Uses autoencoder-based face swapping
      └── Technology becomes publicly accessible

2018: First Detection Efforts
      └── Researchers begin working on detection methods
      └── FaceForensics dataset released

2019-2020: Rapid Advancement
      └── StyleGAN creates ultra-realistic fake faces
      └── Deepfake quality improves dramatically
      └── Detection becomes harder

2021-2023: Diffusion Models Era
      └── Stable Diffusion, Midjourney, DALL-E
      └── Anyone can generate realistic images from text
      └── New challenge for detection

2024-Present: Arms Race
      └── Generators get better
      └── Detectors try to catch up
      └── Ongoing research battle
```

### Why History Matters for Your Project
Understanding the evolution helps you understand:
1. Different fake generation methods exist
2. Older detectors may not catch newer fakes
3. Your detector needs to handle multiple fake types
4. This is an active research area

---

## 1.3 Types of Deepfakes

### Category 1: Face Manipulation

#### 1.3.1 Face Swap
**What it is**: Replace one person's face with another person's face.

```
Original Video: Person A talking
                    ↓
              Face Swap AI
                    ↓
Result Video: Person A's body + Person B's face
```

**How it works (simplified)**:
1. AI learns what Person A's face looks like from many angles
2. AI learns what Person B's face looks like from many angles
3. AI removes Person A's face from each video frame
4. AI generates Person B's face in the same position, angle, lighting
5. AI blends the new face onto the body

**Technical method**: Autoencoder-based face swap
- An autoencoder learns to compress a face into a small representation
- Then reconstruct it back
- By sharing parts of the network between two people, you can swap faces

**Detection clues**:
- Blending boundaries around face
- Skin tone mismatch
- Lighting inconsistencies
- Eye/teeth artifacts

#### 1.3.2 Face Reenactment
**What it is**: Make a person's face move/express in ways they never did.

```
Source Video: Person A making expressions
Target Video: Person B sitting still
                    ↓
            Reenactment AI
                    ↓
Result: Person B making Person A's expressions
```

**Examples**:
- **Face2Face**: Transfers facial expressions in real-time
- **NeuralTextures**: More detailed texture transfer
- **First Order Motion Model**: General motion transfer

**Detection clues**:
- Unnatural mouth movements
- Expression doesn't match audio
- Temporal inconsistencies (flickering)

#### 1.3.3 Lip Sync Manipulation
**What it is**: Change mouth movements to match different audio.

```
Original: Person saying "Hello"
New Audio: "I hate you"
                ↓
          Lip Sync AI
                ↓
Result: Person appears to say "I hate you"
```

**Technical method**:
- AI learns mapping between audio sounds and mouth shapes
- Generates new mouth region frame by frame
- Blends into original video

**Detection clues**:
- Mouth region artifacts
- Audio-visual sync issues
- Unnatural lip movements

#### 1.3.4 Face Morphing
**What it is**: Blend two faces into one combined face.

```
Face A + Face B → Morphed Face (looks like both)
```

**Use case for fraud**:
- Create passport photo that matches two people
- Both can use the same ID document

**Detection clues**:
- Ghosting artifacts
- Unusual feature combinations

---

### Category 2: Fully Synthetic Faces

#### 1.3.5 GAN-Generated Faces
**What it is**: Create a completely new face that doesn't belong to any real person.

```
Random Noise → GAN → Realistic Face
(no real person input needed)
```

**Famous example**: thispersondoesnotexist.com
- Every refresh shows a new AI-generated face
- These people never existed

**Technical method**: StyleGAN, StyleGAN2, StyleGAN3
- Generative Adversarial Network learns from millions of real faces
- Can generate infinite new realistic faces

**Detection clues**:
- Background anomalies
- Asymmetric earrings/accessories
- Hair artifacts
- Unusual eye reflections

#### 1.3.6 Diffusion-Generated Images
**What it is**: Generate images from text descriptions using diffusion models.

```
Text: "A photo of a woman with blonde hair smiling"
                    ↓
           Diffusion Model
                    ↓
         Realistic photo generated
```

**Models**: Stable Diffusion, Midjourney, DALL-E, Imagen

**Technical method**: 
- Start with random noise
- Gradually remove noise while following text guidance
- End with coherent image

**Detection clues**:
- Hand/finger anomalies
- Text rendering errors
- Unusual textures at close inspection
- Semantic inconsistencies

---

### Category 3: Other Manipulations

#### 1.3.7 Attribute Manipulation
**What it is**: Change specific attributes of a face.

Examples:
- Add/remove glasses
- Change hair color
- Add/remove beard
- Change age
- Change gender appearance

**Models**: StarGAN, AttGAN, FaceApp

#### 1.3.8 Face De-identification
**What it is**: Modify face to hide identity while keeping it realistic.

Used for: Privacy protection, anonymization

But can be misused to evade identification.

---

## 1.4 Why Detection Matters

### Real-World Threats

#### Threat 1: Political Manipulation
- Fake videos of politicians saying controversial things
- Election interference
- Diplomatic incidents
- Example: Fake video could start international conflict

#### Threat 2: Financial Fraud
- Fake video calls impersonating executives
- "CEO" instructs wire transfer
- Actual case: Company lost $25 million to deepfake video call

#### Threat 3: Personal Harassment
- Non-consensual intimate imagery
- Reputation destruction
- Blackmail and extortion

#### Threat 4: Legal System
- Fake evidence in court
- Alibi fabrication
- Witness testimony discrediting

#### Threat 5: Journalism and Trust
- Fake news becomes undetectable
- "Liar's dividend" — real evidence dismissed as fake
- Erosion of trust in all media

### The Detection Challenge

```
Problem: Human eyes cannot reliably detect modern deepfakes

Study results:
- Humans detect deepfakes with ~50-60% accuracy
- This is barely better than random guessing
- AI detectors can achieve 90%+ accuracy

Therefore: We need automated AI detection systems
```

---

## 1.5 Our Project Goal

### What We Are Building

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   INPUT: Any face image (photo, screenshot, etc.)       │
│                         ↓                               │
│   ┌─────────────────────────────────────────────────┐   │
│   │          DEEPFAKE DETECTION SYSTEM              │   │
│   │                                                 │   │
│   │  1. Face Detection & Preprocessing              │   │
│   │  2. Feature Extraction (EfficientNet-B0)        │   │
│   │  3. Classification (Real vs Fake)               │   │
│   │  4. Confidence Scoring                          │   │
│   │  5. Explainability (Grad-CAM)                   │   │
│   └─────────────────────────────────────────────────┘   │
│                         ↓                               │
│   OUTPUT:                                               │
│   - Prediction: REAL or FAKE                            │
│   - Confidence: 87.3%                                   │
│   - Heatmap: showing suspicious regions                 │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### Specific Objectives

1. **Train EfficientNet-B0** with transfer learning:
   - Pretrained on ImageNet
   - Fine-tuned for deepfake detection
   - Best speed/accuracy balance

2. **Achieve measurable results**:
   - Accuracy, Precision, Recall, F1-Score
   - ROC-AUC curve
   - Confusion matrix analysis

3. **Build explainability**:
   - Grad-CAM visualization
   - Show WHERE the model detects fakeness

4. **Deploy as web application**:
   - Upload image
   - Get instant prediction
   - See explanation

5. **Professional documentation**:
   - GitHub-ready
   - Reproducible
   - Well-documented

### What Success Looks Like

```
User uploads suspicious image
        ↓
System processes in 1-2 seconds
        ↓
Result displayed:

┌──────────────────────────────────────┐
│  Analysis Complete                   │
│                                      │
│  Prediction: FAKE                    │
│  Confidence: 91.2%                   │
│                                      │
│  Model used: EfficientNet-B0         │
│                                      │
│  [Original Image] [Grad-CAM Heatmap] │
│                                      │
│  Suspicious regions detected:        │
│  - Face boundary                     │
│  - Eye region                        │
│                                      │
│  Note: This is a probabilistic       │
│  assessment, not definitive proof.   │
└──────────────────────────────────────┘
```

---

# CHAPTER 2: DIGITAL IMAGES FUNDAMENTALS

Before understanding how AI "sees" images, you must understand what a digital image actually is.

## 2.1 What is a Digital Image?

### The Basic Concept

A digital image is a **grid of tiny colored squares** called **pixels**.

When you zoom in enough on any digital photo, you see these squares:

```
Normal view:        Zoomed in:
┌──────────┐        ┌───┬───┬───┬───┐
│          │        │   │   │   │   │
│  🙂      │   →    ├───┼───┼───┼───┤
│          │        │   │   │   │   │
└──────────┘        ├───┼───┼───┼───┤
                    │   │   │   │   │
                    └───┴───┴───┴───┘
                    Each box = 1 pixel
```

### Image Resolution

Resolution tells you how many pixels are in the image.

```
Resolution: Width × Height

Example: 1920 × 1080
- 1920 pixels horizontally (width)
- 1080 pixels vertically (height)
- Total: 1920 × 1080 = 2,073,600 pixels (about 2 megapixels)

Common resolutions:
- 224 × 224 = 50,176 pixels (typical CNN input)
- 640 × 480 = 307,200 pixels (VGA)
- 1920 × 1080 = 2,073,600 pixels (Full HD)
- 3840 × 2160 = 8,294,400 pixels (4K)
```

**For our project**: We will resize all images to **224 × 224 pixels** because:
1. Smaller = faster training
2. EfficientNet-B0 expects this size
3. Still enough detail for face analysis

---

## 2.2 Pixels and Color Channels

### What is a Pixel?

A pixel is the **smallest unit** of a digital image. Each pixel has a **color value**.

### Grayscale Images

In a grayscale (black and white) image:
- Each pixel has ONE number
- Range: 0 to 255
- 0 = pure black
- 255 = pure white
- Values in between = shades of gray

```
Grayscale pixel values example (5×5 image):

  0   50  100  150  200
 50   75  125  175  225
100  125  150  175  200
150  175  175  150  125
200  225  200  125   50

Visual representation:
██░░░░░░░░   (0 = black, 255 = white)
```

### Color Images (RGB)

Color images use **three channels**:
- **R** = Red (0-255)
- **G** = Green (0-255)  
- **B** = Blue (0-255)

Each pixel now has THREE numbers:

```
One pixel example:
┌─────────────────────┐
│  R = 255 (max red)  │
│  G = 128 (half)     │  → This pixel appears ORANGE
│  B = 0   (no blue)  │
└─────────────────────┘

Color mixing:
(255, 0, 0)     = Pure Red
(0, 255, 0)     = Pure Green
(0, 0, 255)     = Pure Blue
(255, 255, 0)   = Yellow (Red + Green)
(255, 0, 255)   = Magenta (Red + Blue)
(0, 255, 255)   = Cyan (Green + Blue)
(255, 255, 255) = White (all colors)
(0, 0, 0)       = Black (no colors)
(128, 128, 128) = Gray
```

### Why 0-255?

Computers store information in **bits** (0 or 1).

- 8 bits = 1 byte
- 8 bits can represent 2^8 = 256 different values
- So we use 0 to 255 (256 values)

This is called **8-bit color depth**.

---

## 2.3 Image as Numbers (The Key Insight)

### This is Crucial to Understand

**An image is just a bunch of numbers arranged in a grid.**

This is why computers can process images — they're just doing math on numbers.

### Image Shape/Dimensions

For a color image, we describe it with three dimensions:

```
Image shape: (Height, Width, Channels)

Example: A 224×224 RGB image
Shape: (224, 224, 3)

- 224 rows (height)
- 224 columns (width)  
- 3 channels (R, G, B)

Total numbers: 224 × 224 × 3 = 150,528 numbers
```

### Visual Representation

```
A 4×4 RGB image structure:

        Channel 0 (Red)     Channel 1 (Green)   Channel 2 (Blue)
        ┌───┬───┬───┬───┐   ┌───┬───┬───┬───┐   ┌───┬───┬───┬───┐
Row 0   │ 45│120│200│ 80│   │ 30│100│150│ 60│   │ 20│ 80│100│ 40│
        ├───┼───┼───┼───┤   ├───┼───┼───┼───┤   ├───┼───┼───┼───┤
Row 1   │100│150│180│ 90│   │ 80│130│160│ 70│   │ 60│110│140│ 50│
        ├───┼───┼───┼───┤   ├───┼───┼───┼───┤   ├───┼───┼───┼───┤
Row 2   │ 70│140│190│ 85│   │ 50│120│155│ 65│   │ 40│100│120│ 45│
        ├───┼───┼───┼───┤   ├───┼───┼───┼───┤   ├───┼───┼───┼───┤
Row 3   │ 55│130│170│ 75│   │ 40│110│145│ 55│   │ 30│ 90│110│ 35│
        └───┴───┴───┴───┘   └───┴───┴───┴───┘   └───┴───┴───┴───┘

To get pixel at position (row=1, col=2):
- Red value: 180
- Green value: 160
- Blue value: 140
- Combined color: RGB(180, 160, 140) = light brownish/tan color
```

### In Python/NumPy

```python
import numpy as np

# A grayscale image (height=3, width=3)
gray_image = np.array([
    [0,   128, 255],
    [64,  192, 32],
    [100, 150, 200]
])
# Shape: (3, 3)

# A color image (height=2, width=2, channels=3)
color_image = np.array([
    [[255, 0, 0],    [0, 255, 0]],      # Row 0: Red pixel, Green pixel
    [[0, 0, 255],    [255, 255, 0]]     # Row 1: Blue pixel, Yellow pixel
])
# Shape: (2, 2, 3)
```

### Normalization

Neural networks work better with smaller numbers. Instead of 0-255, we often convert to 0-1 or -1 to 1:

```
Original pixel value: 128
Normalized (0-1): 128 / 255 = 0.502
Normalized (-1 to 1): (128 / 255) * 2 - 1 = 0.004

Why normalize?
1. Gradient descent works better with small values
2. All features on similar scale
3. Faster convergence during training
```

---

## 2.4 Image Formats and Quality

### Common Formats

| Format | Compression | Quality | Use Case |
|--------|-------------|---------|----------|
| PNG | Lossless | Perfect | Screenshots, graphics |
| JPEG/JPG | Lossy | Good-High | Photos, web images |
| BMP | None | Perfect | Raw, large files |
| WebP | Both options | Good-High | Modern web |
| TIFF | Usually lossless | Perfect | Professional/medical |

### Lossy vs Lossless

**Lossless** (PNG, BMP):
- No information lost
- Larger file size
- Exact pixel values preserved

**Lossy** (JPEG):
- Some information discarded
- Smaller file size
- Slight quality degradation
- Introduces **compression artifacts**

### Why This Matters for Deepfake Detection

```
Important insight:

JPEG compression artifacts can:
1. Hide deepfake artifacts (making detection harder)
2. Be mistaken for deepfake artifacts (false positives)
3. Be different between real and fake images (model might learn wrong patterns)

Solution in our project:
- Apply random JPEG compression during training (augmentation)
- This makes model robust to compression variations
```

### Metadata

Images contain hidden information called **metadata** (EXIF data):
- Camera model
- Date taken
- GPS location
- Software used

Some deepfake tools strip or modify metadata, which can be a detection clue (but not reliable).

---

# CHAPTER 3: INTRODUCTION TO NEURAL NETWORKS

## 3.1 What is Machine Learning?

### Traditional Programming vs Machine Learning

```
TRADITIONAL PROGRAMMING:
┌──────────┐     ┌──────────┐     ┌──────────┐
│  Input   │ --> │  Rules   │ --> │  Output  │
│  (Data)  │     │ (Program)│     │ (Answer) │
└──────────┘     └──────────┘     └──────────┘

You write the rules explicitly.
Example: if pixel_brightness > 128 then "bright" else "dark"


MACHINE LEARNING:
┌──────────┐     ┌──────────┐     ┌──────────┐
│  Input   │ --> │    ML    │ --> │  Rules   │
│  (Data)  │     │Algorithm │     │ (Model)  │
│  Output  │     │          │     │          │
│ (Labels) │     │          │     │          │
└──────────┘     └──────────┘     └──────────┘

The algorithm LEARNS the rules from examples.
You provide: input images + correct labels (real/fake)
Algorithm figures out: what patterns distinguish them
```

### Types of Machine Learning

```
Machine Learning
       │
       ├── Supervised Learning (we use this)
       │   └── You provide labeled data
       │   └── Model learns input → output mapping
       │   └── Example: Image → "Real" or "Fake"
       │
       ├── Unsupervised Learning
       │   └── No labels provided
       │   └── Model finds patterns/clusters
       │   └── Example: Group similar images
       │
       └── Reinforcement Learning
           └── Learn through trial and error
           └── Rewards and punishments
           └── Example: Game playing AI
```

**Our project uses Supervised Learning** because we have labeled data:
- Real images (label = 0)
- Fake images (label = 1)

---

## 3.2 What is a Neural Network?

### Inspiration: The Human Brain

```
Human brain:
- ~86 billion neurons
- Neurons connect to each other
- Information flows through connections
- Learning = changing connection strengths

Artificial Neural Network:
- Mathematical model inspired by brain
- Artificial "neurons" (just math operations)
- Connections have "weights" (numbers)
- Learning = adjusting weights
```

### The Artificial Neuron (Perceptron)

A single artificial neuron does this:

```
        Inputs              Weights           
          │                    │              
    x₁ ───┼─── w₁ ───┐        │              
          │          │        │              
    x₂ ───┼─── w₂ ───┼──→ [Σ + b] ──→ [activation] ──→ output
          │          │        │              
    x₃ ───┼─── w₃ ───┘        │              
          │                   │              
                            bias             

Step 1: Multiply each input by its weight
        x₁×w₁ + x₂×w₂ + x₃×w₃

Step 2: Add bias term
        x₁×w₁ + x₂×w₂ + x₃×w₃ + b

Step 3: Apply activation function
        output = activation(x₁×w₁ + x₂×w₂ + x₃×w₃ + b)
```

### Concrete Example

```
Imagine a neuron deciding if a face is "suspicious"

Inputs (features extracted from image):
- x₁ = 0.8 (face boundary smoothness)
- x₂ = 0.3 (skin texture consistency)
- x₃ = 0.9 (eye reflection pattern)

Learned weights:
- w₁ = 2.0  (boundary is very important)
- w₂ = 0.5  (texture somewhat important)
- w₃ = 1.5  (eyes quite important)

Bias: b = -2.0

Calculation:
weighted_sum = (0.8 × 2.0) + (0.3 × 0.5) + (0.9 × 1.5) + (-2.0)
             = 1.6 + 0.15 + 1.35 - 2.0
             = 1.1

After activation (sigmoid):
output = sigmoid(1.1) = 0.75

Interpretation: 75% confidence this is suspicious
```

---

## 3.3 Activation Functions

### Why Do We Need Activation Functions?

Without activation functions, a neural network is just linear math:
```
output = w₁x₁ + w₂x₂ + ... + b
```

No matter how many layers, it's still a linear function. This can't learn complex patterns.

Activation functions add **non-linearity**, allowing the network to learn complex patterns.

### Common Activation Functions

#### ReLU (Rectified Linear Unit)
```
ReLU(x) = max(0, x)

If x > 0: output = x
If x ≤ 0: output = 0

Graph:
       │    /
       │   /
       │  /
───────┼─/─────
       │
       
Pros: Simple, fast, works well
Cons: "Dead neurons" if always negative
Usage: Hidden layers (most common)
```

#### Sigmoid
```
Sigmoid(x) = 1 / (1 + e^(-x))

Output range: 0 to 1

Graph:
    1 ─────────────────
      │           ____/
      │       ___/
    0.5      /
      │   __/
      │__/
    0 ─────────────────

Pros: Output is probability (0-1)
Cons: Vanishing gradients for extreme values
Usage: Binary classification output
```

#### Softmax
```
Softmax converts multiple values into probabilities that sum to 1

Example:
Raw outputs: [2.0, 1.0, 0.5]
After softmax: [0.59, 0.24, 0.17]
Sum: 0.59 + 0.24 + 0.17 = 1.0

Usage: Multi-class classification output
```

---

## 3.4 Layers in a Neural Network

A neural network has multiple layers of neurons:

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Input     │    │   Hidden    │    │   Hidden    │    │   Output    │
│   Layer     │───→│   Layer 1   │───→│   Layer 2   │───→│   Layer     │
│             │    │             │    │             │    │             │
│  (features) │    │ (learns     │    │ (learns     │    │ (prediction)│
│             │    │  simple     │    │  complex    │    │             │
│             │    │  patterns)  │    │  patterns)  │    │             │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
     Raw              Low-level         High-level          Final
    pixels            features          features           decision
   (edges, colors)  (textures, shapes) (face parts)     (real/fake)
```

### Layer Types

1. **Input Layer**: Receives raw data (image pixels)
2. **Hidden Layers**: Process and transform data (learn features)
3. **Output Layer**: Produces final prediction

### "Deep" Learning

When a network has **many hidden layers**, it's called "deep":
```
Shallow: Input → Hidden → Output (1 hidden layer)
Deep:    Input → Hidden → Hidden → Hidden → ... → Output (many layers)

More layers = can learn more complex patterns
But: harder to train, needs more data
```

---

## 3.5 Forward Propagation

Forward propagation is how data flows through the network to make a prediction.

```
Example: 3-layer network for binary classification

Input: [0.5, 0.8, 0.2] (3 features)

Layer 1 (2 neurons):
┌────────────────────────────────────────────────┐
│ Neuron 1: (0.5×0.3) + (0.8×0.5) + (0.2×0.1) + 0.1 = 0.67 │
│           ReLU(0.67) = 0.67                              │
│                                                          │
│ Neuron 2: (0.5×0.2) + (0.8×0.4) + (0.2×0.3) + 0.2 = 0.68 │
│           ReLU(0.68) = 0.68                              │
└─────────────────────────────────────────────────┘

Layer 1 output: [0.67, 0.68]

Layer 2 (output, 1 neuron):
┌─────────────────────────────────────────────────┐
│ Neuron: (0.67×0.6) + (0.68×0.4) + 0.1 = 0.774   │
│         Sigmoid(0.774) = 0.68                   │
└─────────────────────────────────────────────────┘

Final output: 0.68

Interpretation: 68% probability of being "Fake"
```

---

## 3.6 Loss Functions

### What is Loss?

Loss (or cost) measures **how wrong** the prediction is.

```
Loss = difference between prediction and actual answer

If prediction = 0.68 and actual = 1 (fake):
    Loss = some_function(0.68, 1)
    
Goal: Make loss as SMALL as possible
```

### Binary Cross-Entropy Loss (We Use This)

For binary classification (real/fake):

```
BCE Loss = -[y × log(p) + (1-y) × log(1-p)]

Where:
- y = actual label (0 or 1)
- p = predicted probability

Example 1: Correct confident prediction
- Actual: y = 1 (fake)
- Predicted: p = 0.95
- Loss = -[1 × log(0.95) + 0 × log(0.05)]
       = -log(0.95)
       = 0.051 (small loss = good!)

Example 2: Wrong confident prediction
- Actual: y = 1 (fake)
- Predicted: p = 0.1
- Loss = -[1 × log(0.1) + 0 × log(0.9)]
       = -log(0.1)
       = 2.303 (large loss = bad!)
```

### Intuition

```
BCE Loss behavior:

When actual = 1 (fake):
- Predicting 0.99 → Loss ≈ 0.01 (very good)
- Predicting 0.5  → Loss ≈ 0.69 (uncertain)
- Predicting 0.01 → Loss ≈ 4.6  (very bad)

The loss heavily penalizes confident wrong predictions.
```

---

## 3.7 Backpropagation and Learning

### The Learning Process

```
Training Loop:

1. Forward Pass
   └── Input data flows through network
   └── Network makes prediction
   
2. Calculate Loss
   └── Compare prediction to actual label
   └── Compute loss value
   
3. Backward Pass (Backpropagation)
   └── Calculate how much each weight contributed to error
   └── Compute gradients (derivatives)
   
4. Update Weights
   └── Adjust weights to reduce loss
   └── Use optimizer (like Adam)
   
5. Repeat for all training data
   └── One complete pass = one "epoch"
   └── Usually train for many epochs
```

### Gradient Descent

```
Imagine you're blindfolded on a hilly terrain, trying to reach the lowest point:

      Loss
        │  \
        │   \    You are here: ●
        │    \        ↓
        │     \      Gradient tells you
        │      \     which direction is "down"
        │       \___●___
        │              \_____
        │                    \___
        └─────────────────────────→ Weight value

Strategy:
1. Feel the slope (compute gradient)
2. Take a step downhill (update weight)
3. Repeat until you reach the bottom (minimum loss)

Weight update formula:
new_weight = old_weight - learning_rate × gradient
```

### Learning Rate

```
Learning rate controls step size:

Too large (0.1):
- Big jumps
- Might overshoot minimum
- Unstable training

Too small (0.00001):
- Tiny steps
- Very slow training
- Might get stuck

Just right (0.001, 0.0001):
- Steady progress
- Reaches minimum
- Stable training

Typical values: 0.001, 0.0001, 0.00001
```

### Optimizers

Optimizers are algorithms that decide how to update weights.

```
SGD (Stochastic Gradient Descent):
- Simple: weight = weight - lr × gradient
- Can be slow
- Might get stuck in local minima

Adam (Adaptive Moment Estimation):
- Adapts learning rate for each parameter
- Maintains momentum (remembers past gradients)
- Usually works well out of the box
- Most popular choice

We will use Adam in our project.
```

---

# CHAPTER 4: CONVOLUTIONAL NEURAL NETWORKS (CNN)

## 4.1 Why CNNs for Images?

### The Problem with Regular Neural Networks for Images

```
Image: 224 × 224 × 3 = 150,528 pixels

If we flatten and use regular neural network:
Input layer: 150,528 neurons
Hidden layer: 1000 neurons
Connections: 150,528 × 1000 = 150,528,000 parameters!

Problems:
1. WAY too many parameters
2. Easy to overfit
3. Ignores spatial structure
4. Doesn't understand "nearby pixels are related"
```

### CNN Solution: Local Connectivity + Weight Sharing

```
CNNs solve this by:

1. Looking at small regions at a time (local connectivity)
   - Instead of connecting to ALL pixels
   - Connect to small patches (3×3, 5×5)
   
2. Using the same weights across the image (weight sharing)
   - One "filter" slides across entire image
   - Dramatically fewer parameters
   
3. Preserving spatial structure
   - Understands that nearby pixels are related
   - Learns position-independent features
```

---

## 4.2 Convolution Operation

### What is Convolution?

Convolution is a mathematical operation where a small matrix (filter/kernel) slides across the image, computing dot products.

```
Simple example (grayscale image):

Input image (5×5):          Filter (3×3):
┌───┬───┬───┬───┬───┐      ┌───┬───┬───┐
│ 1 │ 2 │ 3 │ 4 │ 5 │      │ 1 │ 0 │ -1│
├───┼───┼───┼───┼───┤      ├───┼───┼───┤
│ 6 │ 7 │ 8 │ 9 │10 │      │ 1 │ 0 │ -1│
├───┼───┼───┼───┼───┤      ├───┼───┼───┤
│11 │12 │13 │14 │15 │      │ 1 │ 0 │ -1│
├───┼───┼───┼───┼───┤      └───┴───┴───┘
│16 │17 │18 │19 │20 │
├───┼───┼───┼───┼───┤
│21 │22 │23 │24 │25 │
└───┴───┴───┴───┴───┘

Step 1: Place filter at top-left
┌───┬───┬───┐
│ 1 │ 2 │ 3 │ × Filter
├───┼───┼───┤
│ 6 │ 7 │ 8 │
├───┼───┼───┤
│11 │12 │13 │
└───┴───┴───┘

Calculation:
(1×1) + (2×0) + (3×-1) +
(6×1) + (7×0) + (8×-1) +
(11×1) + (12×0) + (13×-1)
= 1 + 0 - 3 + 6 + 0 - 8 + 11 + 0 - 13
= -6

Step 2: Slide filter one position right, repeat...

Output (feature map): 3×3 matrix of computed values
```

### Visualization of Sliding

```
Position 1:        Position 2:        Position 3:
┌───────────┐      ┌───────────┐      ┌───────────┐
│███│   │   │      │   │███│   │      │   │   │███│
│███│   │   │      │   │███│   │      │   │   │███│
│███│   │   │      │   │███│   │      │   │   │███│
│   │   │   │      │   │   │   │      │   │   │   │
│   │   │   │      │   │   │   │      │   │   │   │
└───────────┘      └───────────┘      └───────────┘
     ↓                  ↓                  ↓
  output[0,0]       output[0,1]       output[0,2]

Then move down and repeat for rows...
```

---

## 4.3 Filters/Kernels

### What Do Filters Detect?

Different filters detect different patterns:

```
EDGE DETECTION (Vertical edges):
┌────┬────┬────┐
│ -1 │  0 │  1 │
├────┼────┼────┤
│ -1 │  0 │  1 │
├────┼────┼────┤
│ -1 │  0 │  1 │
└────┴────┴────┘
High response where left is dark, right is bright

EDGE DETECTION (Horizontal edges):
┌────┬────┬────┐
│ -1 │ -1 │ -1 │
├────┼────┼────┤
│  0 │  0 │  0 │
├────┼────┼────┤
│  1 │  1 │  1 │
└────┴────┴────┘
High response where top is dark, bottom is bright

BLUR (Averaging):
┌─────┬─────┬─────┐
│ 1/9 │ 1/9 │ 1/9 │
├─────┼─────┼─────┤
│ 1/9 │ 1/9 │ 1/9 │
├─────┼─────┼─────┤
│ 1/9 │ 1/9 │ 1/9 │
└─────┴─────┴─────┘
Averages neighboring pixels = blur effect

SHARPEN:
┌────┬────┬────┐
│  0 │ -1 │  0 │
├────┼────┼────┤
│ -1 │  5 │ -1 │
├────┼────┼────┤
│  0 │ -1 │  0 │
└────┴────┴────┘
Enhances center pixel relative to neighbors
```

### Learned Filters

In CNNs, **we don't manually design filters**. The network **learns** the best filters during training!

```
Training process:
1. Initialize filters with random values
2. Forward pass: apply filters to images
3. Compute loss
4. Backpropagation: compute gradients for filter values
5. Update filter values
6. Repeat until filters detect useful patterns

What CNNs learn:
- Early layers: edges, colors, simple textures
- Middle layers: shapes, patterns, object parts
- Deep layers: complex features, face parts, entire objects
```

---

## 4.4 Feature Maps

### What is a Feature Map?

When a filter is applied to an image, the output is called a **feature map** (or activation map).

```
One filter → One feature map

Input image (224×224×3) + Filter (3×3×3) → Feature map (222×222×1)

Multiple filters → Multiple feature maps

If we have 32 filters:
Input (224×224×3) → 32 feature maps (222×222×32)

Each feature map captures a different pattern:
- Feature map 1: vertical edges
- Feature map 2: horizontal edges
- Feature map 3: diagonal edges
- Feature map 4: red color blobs
- etc.
```

### Stacking Feature Maps

```
Layer by layer:

Input: (224, 224, 3)
          ↓
Conv Layer 1 (32 filters): (222, 222, 32)
          ↓
Conv Layer 2 (64 filters): (220, 220, 64)
          ↓
Conv Layer 3 (128 filters): (218, 218, 128)
          ↓
... and so on

Each layer:
- Takes previous feature maps as input
- Applies new filters
- Outputs new feature maps
- Learns increasingly complex patterns
```

---

## 4.5 Pooling Layers

### Why Pooling?

Pooling reduces the spatial size of feature maps:

```
Benefits:
1. Reduces computation (smaller feature maps)
2. Provides translation invariance (slight shifts don't matter)
3. Controls overfitting (fewer parameters)
```

### Max Pooling

```
Max Pooling (2×2, stride 2):
Take the maximum value in each 2×2 region

Input (4×4):                Output (2×2):
┌────┬────┬────┬────┐       ┌────┬────┐
│  1 │  3 │  2 │  1 │       │  6 │  8 │
├────┼────┼────┼────┤   →   ├────┼────┤
│  6 │  2 │  8 │  4 │       │  9 │  7 │
├────┼────┼────┼────┤       └────┴────┘
│  4 │  9 │  1 │  5 │
├────┼────┼────┼────┤
│  2 │  3 │  7 │  2 │
└────┴────┴────┴────┘

Max of [1,3,6,2] = 6
Max of [2,1,8,4] = 8
Max of [4,9,2,3] = 9
Max of [1,5,7,2] = 7

Result: 4×4 → 2×2 (size reduced by half)
```

### Global Average Pooling

```
Global Average Pooling:
Average across entire spatial dimension

Input: (7×7×512) feature maps
Global Avg Pool: Take average of each 7×7 map
Output: (1×1×512) = (512,) vector

Used at the end of EfficientNet
Replaces fully connected layers
Reduces parameters significantly
```

---

## 4.6 How CNNs Work for Deepfake Detection

```
Layer by layer feature extraction:

Layer 1 (Conv): Detects low-level features
├── Edges
├── Color gradients
├── Simple textures
└── Basic shapes

Middle Layers (Conv): Detects mid-level features
├── Eye shapes
├── Nose outlines
├── Skin texture patterns
└── Hair patterns

Deep Layers (Conv): Detects high-level features
├── Face regions
├── Blending boundaries
├── Texture inconsistencies
└── Artifact patterns

Classifier: Combine all features for decision
├── "Eyes look unnatural" + "Skin too smooth" + "Boundary visible"
└── → Probably FAKE

Final output: Probability score
```

---

# CHAPTER 5: TRANSFER LEARNING

## 5.1 What is Transfer Learning?

### The Core Idea

```
Transfer Learning = Use knowledge learned from one task for another task

Analogy:
- You learned to ride a bicycle
- Later, learning a motorcycle is easier
- You TRANSFER balance/steering skills

In Deep Learning:
- Model trained on ImageNet (1M+ images, 1000 classes)
- We reuse it for deepfake detection (different task)
- Model TRANSFERS visual feature knowledge
```

### Why Not Train From Scratch?

```
Training from scratch:
- Need millions of images
- Need weeks of training
- Need expensive GPUs
- Risk of poor generalization

Transfer learning:
- Need thousands of images (10x-100x less)
- Need hours/days of training
- Can work on CPU (slower but possible)
- Better generalization (pre-learned features)
```

---

## 5.2 Why Transfer Learning Works

### Hierarchical Feature Learning

```
Early CNN layers learn UNIVERSAL features:
┌─────────────────────────────────────────┐
│  Layer 1-2: Edges, colors, gradients    │
│  - These are useful for ANY image task  │
│  - Cat, car, face, landscape - all have │
│    edges and colors                     │
└─────────────────────────────────────────┘

Middle layers learn MORE SPECIFIC features:
┌─────────────────────────────────────────┐
│  Layer 3-5: Textures, shapes, patterns  │
│  - Still fairly universal               │
│  - Fur texture, wheel shape, eye shape  │
└─────────────────────────────────────────┘

Later layers learn TASK-SPECIFIC features:
┌─────────────────────────────────────────┐
│  Layer 6+: High-level concepts          │
│  - Cat ears, car wheels, face regions   │
│  - More specific to original task       │
└─────────────────────────────────────────┘
```

### The Transfer

```
For Deepfake Detection:

Pre-trained on ImageNet:
├── Already knows: edges, textures, shapes, faces
├── Already knows: skin texture, eye patterns, etc.
└── We DON'T need to learn these from scratch

What we need to learn:
├── Deepfake-specific artifacts
├── Blending boundary patterns
├── Generator fingerprints
└── Fake-vs-real distinguishing features

Transfer learning lets us:
├── KEEP the universal feature knowledge
└── FINE-TUNE for deepfake-specific patterns
```

---

## 5.3 Pre-trained Models

### What is a Pre-trained Model?

```
Pre-trained model = Neural network already trained on a large dataset

Most common: ImageNet pre-training
├── Dataset: 1.2 million images
├── Classes: 1000 categories
├── Training: Weeks on multiple GPUs
├── Result: Model knows general visual features
```

### How to Get Pre-trained Models

```python
# In PyTorch:
import torchvision.models as models

# Load pre-trained EfficientNet-B0
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

# The model now has ImageNet-trained weights
# Ready for transfer learning!
```

---

## 5.4 Fine-tuning vs Feature Extraction

### Two Approaches

```
APPROACH 1: Feature Extraction (Freeze backbone)
┌─────────────────────────────────────────────────┐
│                                                 │
│  Pre-trained CNN backbone     New classifier   │
│  ┌───────────────────────┐   ┌───────────────┐ │
│  │                       │   │               │ │
│  │   FROZEN              │ → │  TRAINABLE    │ │
│  │   (weights locked)    │   │  (learns)     │ │
│  │                       │   │               │ │
│  └───────────────────────┘   └───────────────┘ │
│                                                 │
│  Pros:                                          │
│  - Very fast training                           │
│  - Works with small datasets                    │
│  - Less risk of overfitting                     │
│                                                 │
│  Cons:                                          │
│  - Limited adaptation                           │
│  - May not learn task-specific features         │
│                                                 │
└─────────────────────────────────────────────────┘

APPROACH 2: Fine-tuning (Train some/all layers)
┌─────────────────────────────────────────────────┐
│                                                 │
│  Pre-trained CNN backbone     New classifier   │
│  ┌───────────────────────┐   ┌───────────────┐ │
│  │ FROZEN │  TRAINABLE   │   │               │ │
│  │ early  │  later       │ → │  TRAINABLE    │ │
│  │ layers │  layers      │   │               │ │
│  │        │              │   │               │ │
│  └───────────────────────┘   └───────────────┘ │
│                                                 │
│  Pros:                                          │
│  - Better task adaptation                       │
│  - Learns task-specific features                │
│  - Usually higher accuracy                      │
│                                                 │
│  Cons:                                          │
│  - Slower training                              │
│  - Risk of overfitting                          │
│  - Needs more data                              │
│                                                 │
└─────────────────────────────────────────────────┘
```

> Chapter 16 extends these two approaches to the full ladder used with CLIP-style models: zero-shot, k-NN, linear probe, LoRA and adapters, partial and full fine-tuning.

### Our Strategy (Two-Stage)

```
STAGE 1: Feature Extraction (Phase 1)
├── Freeze entire EfficientNet-B0 backbone
├── Train only new classifier head
├── Fast training (3 epochs)
├── Learning rate: 1e-3

STAGE 2: Fine-tuning (Phase 2)
├── Unfreeze all layers of backbone
├── Train classifier + backbone layers
├── More epochs with early stopping
├── Learning rate: 1e-4 (much smaller!)

Why two stages?
├── Stage 1: Classifier learns to use existing features
├── Stage 2: Backbone adapts features for our task
├── Starting with Stage 2 alone might break pre-trained features
```

---

## 5.5 When to Use Transfer Learning

### Decision Guide

```
FOR DEEPFAKE DETECTION:
✓ Dataset: 140k images → TRANSFER LEARNING
✓ Task: Face images → Related to ImageNet faces
✓ Resources: one consumer GPU (GTX 1660 SUPER) → TRANSFER LEARNING
✓ Goal: Good generalization → TRANSFER LEARNING

VERDICT: Transfer learning is ideal for our project!
```

---

# CHAPTER 6: EFFICIENTNET ARCHITECTURE

## 6.1 The Problem EfficientNet Solves

```
Traditional scaling (making networks bigger):

Option 1: Deeper (more layers)
├── More layers stacked
└── Problem: Diminishing returns, vanishing gradients

Option 2: Wider (more channels)
├── 64 filters → 128 → 256 → 512
└── Problem: Quickly becomes slow

Option 3: Higher resolution
├── 224×224 → 299×299 → 331×331
└── Problem: Quadratic compute increase

Each option alone is inefficient!
```

## 6.2 EfficientNet Solution: Compound Scaling

```
EfficientNet scales ALL THREE dimensions together optimally:

                    Depth × Width × Resolution
                         (balanced)

EfficientNet-B0: baseline (smallest)
EfficientNet-B1: slightly bigger
EfficientNet-B2: bigger
...
EfficientNet-B7: largest

Scaling formula (simplified):
depth: d = α^φ
width: w = β^φ  
resolution: r = γ^φ

Where φ is the compound coefficient
α, β, γ are constants found by neural architecture search
```

## 6.3 EfficientNet-B0 Architecture

```
EfficientNet-B0 structure:

Input: (224, 224, 3)
           │
           ▼
    ┌─────────────────┐
    │  Stem Conv      │
    │  (initial)      │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  MBConv Blocks  │  ← The secret sauce!
    │  (16 blocks)    │
    │  with varying   │
    │  expansion and  │
    │  squeeze-excite │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  Head Conv      │
    │  Global Avg Pool│
    │  Classifier     │
    └────────┬────────┘
             │
             ▼
        Output
```

## 6.4 MBConv Block (Mobile Inverted Bottleneck)

```
MBConv (the building block):

Input
   │
   ▼
┌──────────────────┐
│ Expansion Conv   │  1×1 conv, increase channels
│ (if expand > 1)  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Depthwise Conv   │  3×3 or 5×5, one filter per channel
│                  │  (very efficient!)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Squeeze-Excite   │  Learn channel importance
│ (attention)      │  (which channels matter?)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Projection Conv  │  1×1 conv, reduce channels
└────────┬─────────┘
         │
         ▼
   ┌─────┴─────┐
   │  + Skip   │  (if input/output same size)
   │ Connection│
   └─────┬─────┘
         │
         ▼
      Output
```

### Key Innovations:

**Depthwise Separable Convolution:**
```
Regular Conv (3×3, 64 input channels, 128 output):
- Parameters: 3 × 3 × 64 × 128 = 73,728

Depthwise Separable Conv:
- Depthwise: 3 × 3 × 64 = 576 (one filter per channel)
- Pointwise: 1 × 1 × 64 × 128 = 8,192
- Total: 8,768 parameters
- Savings: ~8.4x fewer parameters!
```

**Squeeze-and-Excite (SE) Block:**
```
Purpose: Learn which channels are most important

Process:
1. Global Average Pool: (C, H, W) → (C, 1, 1)
2. FC layer: reduce channels
3. ReLU activation
4. FC layer: restore channels
5. Sigmoid: get importance weights (0-1)
6. Multiply: scale original channels by importance

Result: Network learns to emphasize useful channels
and suppress less useful ones.
```

## 6.5 Why EfficientNet-B0 for Our Project

```
EfficientNet-B0 advantages:
├── Pre-trained on ImageNet
├── Only ~5.3M parameters (small!)
├── Fast inference
├── Best accuracy/compute trade-off
├── Works well on a single consumer GPU (also runs on Apple MPS/CPU)
└── Great for transfer learning

Stats:
Model           Parameters    Top-1 Accuracy (ImageNet)
EfficientNet-B0  5.3M         77.1%  ← excellent accuracy with few params!

EfficientNet-B0 is the sweet spot:
├── Small enough to train on one consumer GPU
├── Accurate enough for real-world use
├── Fast enough for web app inference
└── RECOMMENDED for this project
```

## 6.6 Our EfficientNet-B0 Configuration

```
Our model setup:

EfficientNet-B0 backbone (pretrained ImageNet)
           │
           ▼
    ┌─────────────────────┐
    │  Features (frozen    │  ← Phase 1: frozen
    │  in Phase 1)        │  ← Phase 2: unfrozen
    │                     │
    │  Output: 1280 dims  │
    └────────┬────────────┘
             │
             ▼
    ┌─────────────────────┐
    │  Custom Classifier  │
    │                     │
    │  Dropout(0.3)       │
    │  Linear(1280→512)   │
    │  ReLU               │
    │  Dropout(0.15)      │
    │  Linear(512→2)      │
    └────────┬────────────┘
             │
             ▼
    [fake_prob, real_prob]

Training strategy:
├── Phase 1 (3 epochs): Backbone frozen, LR=1e-3
├── Phase 2 (remaining): All unfrozen, LR=1e-4
└── Early stopping: patience=5
```

---

# CHAPTER 7: BINARY CLASSIFICATION

## 7.1 What is Classification?

```
Classification = Assigning a category (class) to an input

Examples:
├── Email → Spam / Not Spam
├── Image → Cat / Dog / Bird
├── Face → Real / Fake
└── Review → Positive / Negative
```

## 7.2 Binary vs Multi-class

```
BINARY CLASSIFICATION (2 classes):
├── Our project: Real vs Fake
├── Output: Probabilities for each class
├── If P(Fake) > 0.5 → Fake
├── If P(Fake) ≤ 0.5 → Real

MULTI-CLASS CLASSIFICATION (3+ classes):
├── Example: Cat vs Dog vs Bird
├── Output: Probability for each class
├── [0.1, 0.7, 0.2] → Dog (highest)
├── Uses Softmax (probabilities sum to 1)
```

## 7.3 Probability and Sigmoid

```
Sigmoid function converts any number to 0-1 range:

σ(x) = 1 / (1 + e^(-x))

Examples:
σ(-5) = 0.007  (very low)
σ(-2) = 0.12
σ(0)  = 0.5    (neutral)
σ(2)  = 0.88
σ(5)  = 0.993  (very high)

For deepfake detection:
├── Model outputs raw score (logit): 2.5
├── Sigmoid(2.5) = 0.924
└── Interpretation: 92.4% probability of being Fake
```

## 7.4 Decision Threshold

```
Default threshold = 0.5

P(Fake) > 0.5 → Predict "Fake"
P(Fake) ≤ 0.5 → Predict "Real"

But threshold can be adjusted based on needs:

Higher threshold (0.7):
├── More conservative
├── Only flag as fake if very confident
├── Fewer false positives
└── More false negatives

Lower threshold (0.3):
├── More aggressive
├── Flag as fake even with some doubt
├── More false positives
└── Fewer false negatives

For deepfake detection:
├── If cost of missing a fake is high → lower threshold
├── If cost of false accusation is high → higher threshold
```

---

# CHAPTER 8: EVALUATION METRICS

## 8.1 Confusion Matrix

```
The foundation of all classification metrics:

                    PREDICTED
                 Fake    |    Real
              ┌─────────┬──────────┐
       Fake   │   TP    │    FN    │
ACTUAL        ├─────────┼──────────┤
       Real   │   FP    │    TN    │
              └─────────┴──────────┘

TP = True Positive  (Correctly identified Fake)
TN = True Negative  (Correctly identified Real)
FP = False Positive (Real image wrongly called Fake)
FN = False Negative (Fake image missed, called Real)

Example with numbers:
                    PREDICTED
                 Fake    |    Real
              ┌─────────┬──────────┐
       Fake   │   85    │    15    │  (100 actual fakes)
ACTUAL        ├─────────┼──────────┤
       Real   │   10    │    90    │  (100 actual reals)
              └─────────┴──────────┘

TP=85, FN=15, FP=10, TN=90
```

## 8.2 Accuracy

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)

         = Correct predictions / Total predictions

Example: (85 + 90) / (85 + 15 + 10 + 90)
       = 175 / 200
       = 0.875 = 87.5%

Limitation:
├── Can be misleading with imbalanced data
├── If 95% are Real, predicting all "Real" gives 95% accuracy
└── But that's useless for finding fakes!
```

## 8.3 Precision

```
Precision = TP / (TP + FP)

          = "Of all predicted Fakes, how many are actually Fake?"

Example: 85 / (85 + 10) = 85 / 95 = 0.895 = 89.5%

High precision means:
├── Few false accusations
├── When model says "Fake", it's usually right
└── Important when false positives are costly
```

## 8.4 Recall (Sensitivity)

```
Recall = TP / (TP + FN)

       = "Of all actual Fakes, how many did we catch?"

Example: 85 / (85 + 15) = 85 / 100 = 0.85 = 85%

High recall means:
├── Few fakes slip through
├── Model catches most fakes
└── Important when missing fakes is costly
```

## 8.5 F1-Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

   = Harmonic mean of precision and recall

Example: 2 × (0.895 × 0.85) / (0.895 + 0.85)
       = 2 × 0.761 / 1.745
       = 0.872 = 87.2%

Why F1?
├── Balances precision and recall
├── Better than accuracy for imbalanced data
├── Single number to optimize
└── Commonly used in competitions
```

## 8.6 ROC Curve and AUC

```
ROC = Receiver Operating Characteristic

Plots True Positive Rate vs False Positive Rate at different thresholds

True Positive Rate (TPR) = Recall = TP / (TP + FN)
False Positive Rate (FPR) = FP / (FP + TN)

ROC Curve:
     1 ┤        ●───────────
       │      ●/
   TPR │    ●/
       │  ●/
       │●/
     0 ┼──────────────────────
       0                    1
                FPR

Perfect classifier: Goes straight up then right (area = 1.0)
Random classifier: Diagonal line (area = 0.5)

AUC = Area Under Curve
├── AUC = 0.5: Random guessing
├── AUC = 0.7-0.8: Fair
├── AUC = 0.8-0.9: Good
├── AUC = 0.9-1.0: Excellent
└── AUC = 1.0: Perfect

Why AUC is useful:
├── Threshold-independent
├── Measures overall ranking ability
├── Good for comparing models
└── Standard metric for binary classification
```

## 8.7 Metrics Summary for Our Project

```
For Deepfake Detection, report ALL of these:

1. Accuracy      - Overall correctness
2. Precision     - How reliable "Fake" predictions are
3. Recall        - How many fakes we catch
4. F1-Score      - Balance of precision/recall
5. ROC-AUC       - Overall classification quality
6. Confusion Matrix - Detailed breakdown

Most important for deepfake detection:
├── Recall (don't want to miss fakes)
├── AUC (overall performance)
└── F1 (balanced metric)
```

---

# CHAPTER 9: PYTHON ENVIRONMENT SETUP

## 9.1 What is a Virtual Environment?

### The Problem Without Virtual Environments

```
Imagine this scenario:

Project A needs:
├── numpy version 1.19
├── pandas version 1.2
└── tensorflow version 2.3

Project B needs:
├── numpy version 1.21
├── pandas version 1.4
└── tensorflow version 2.8

If you install packages globally (system-wide):
├── You can only have ONE version of each package
├── Project A might break when you update for Project B
├── Dependency conflicts everywhere!
└── "It works on my machine" problems
```

### The Solution: Virtual Environments

```
A virtual environment is an ISOLATED Python installation.

Each project gets its own:
├── Python interpreter
├── Installed packages
├── Package versions
└── No interference with other projects

┌─────────────────────────────────────────────────┐
│                  Your Computer                  │
│                                                 │
│  ┌──────────────┐    ┌──────────────┐          │
│  │  Project A   │    │  Project B   │          │
│  │  venv/       │    │  venv/       │          │
│  │              │    │              │          │
│  │ numpy 1.19   │    │ numpy 1.21   │          │
│  │ pandas 1.2   │    │ pandas 1.4   │          │
│  │ tf 2.3       │    │ tf 2.8       │          │
│  │              │    │              │          │
│  │ (isolated)   │    │ (isolated)   │          │
│  └──────────────┘    └──────────────┘          │
│                                                 │
│  No conflicts! Each project has its own world. │
└─────────────────────────────────────────────────┘
```

---

## 9.2 Package Management with pip

### requirements.txt File

```
This file lists all packages your project needs.

Format:
package_name==version

Anyone can recreate your environment:
pip install -r requirements.txt
```

---

## 9.3 Our Required Libraries

### Core Libraries Explained

```
┌─────────────────┬────────────────────────────────────────────┐
│    Library      │              What it does                  │
├─────────────────┼────────────────────────────────────────────┤
│ torch           │ PyTorch - main deep learning framework     │
│                 │ Tensors, neural networks, training         │
├─────────────────┼────────────────────────────────────────────┤
│ torchvision     │ Image datasets, transforms, pretrained     │
│                 │ models (EfficientNet-B0)                   │
├─────────────────┼────────────────────────────────────────────┤
│ numpy           │ Numerical computing, arrays                │
│                 │ Foundation for scientific Python           │
├─────────────────┼────────────────────────────────────────────┤
│ Pillow (PIL)    │ Image loading, saving, basic processing    │
│                 │ Open images, resize, convert formats       │
├─────────────────┼────────────────────────────────────────────┤
│ matplotlib      │ Plotting and visualization                 │
│                 │ Training curves, confusion matrix          │
├─────────────────┼────────────────────────────────────────────┤
│ scikit-learn    │ Machine learning utilities                 │
│                 │ Metrics, train/test split, preprocessing   │
├─────────────────┼────────────────────────────────────────────┤
│ tqdm            │ Progress bars                              │
│                 │ See training progress                      │
├─────────────────┼────────────────────────────────────────────┤
│ streamlit       │ Web app framework                          │
│                 │ Build demo UI quickly                      │
├─────────────────┼────────────────────────────────────────────┤
│ albumentations  │ Advanced image augmentation                │
│                 │ Fast, many transforms                      │
└─────────────────┴────────────────────────────────────────────┘
```

---

## 9.4 Setting Up the Environment

### Step-by-Step Commands

```bash
# Step 1: Navigate to project directory
cd deepfake-detector

# Step 2: Create virtual environment
python3 -m venv venv

# Step 3: Activate virtual environment
source venv/bin/activate          # macOS/Linux
venv\Scripts\activate             # Windows

# Step 4: Upgrade pip
pip install --upgrade pip

# Step 5: Install requirements
# Windows/NVIDIA GPU (CUDA 12.6): install PyTorch first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
# (On a Mac, plain `pip install -r requirements.txt` is enough; Apple MPS is used as a fallback)

# Step 6: Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

---

# CHAPTER 10: DATA PIPELINE CONCEPTS

## 10.1 Dataset

### Our Dataset: Kaggle 140k Real and Fake Faces

```
For our project:

Dataset: Kaggle "140k Real and Fake Faces"
├── Already cropped face images
├── Easy to download (python src/download_data.py, or --zip path/to/archive.zip)
├── Good quality
├── 70k real + 70k fake

Split:
├── Train: 100,000 images (50k real + 50k fake)
├── Validation: 20,000 images (10k real + 10k fake)
├── Test: 20,000 images (10k real + 10k fake)
```

---

## 10.2 Data Organization Strategy

### Folder Structure

```
data/
├── raw/                    # Original downloaded data
│   ├── real/
│   └── fake/
│
└── processed/              # After preprocessing + split
    ├── train/
    │   ├── real/
    │   └── fake/
    ├── val/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
```

### Why This Structure?

```
1. PyTorch ImageFolder compatibility:
   └── torchvision.datasets.ImageFolder expects:
       root/class_name/image.jpg
   └── Our structure matches this perfectly!

2. Clear separation:
   └── Raw data preserved (can always re-process)
   └── Processed data ready for training
```

---

## 10.3 Train/Validation/Test Split

### Why Three Splits?

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   TRAINING SET (100,000 images = 71.4% of 140k)                 │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │ Model LEARNS from this data                             │   │
│   │ Sees these images during training                       │   │
│   │ Adjusts weights to reduce loss                          │   │
│   └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│   VALIDATION SET (15%)                                          │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │ Model is EVALUATED during training                      │   │
│   │ Used to tune hyperparameters                            │   │
│   │ Monitor for overfitting                                 │   │
│   │ Model does NOT learn from this                          │   │
│   └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│   TEST SET (20,000 images = 14.3%)                              │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │ FINAL evaluation only                                   │   │
│   │ Never seen during training                              │   │
│   │ Used ONCE at the very end                               │   │
│   │ Gives unbiased performance estimate                     │   │
│   └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 10.4 PyTorch Dataset and DataLoader

### ImageFolder (Our Approach)

```python
from torchvision.datasets import ImageFolder
from torchvision import transforms

# Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Load dataset - automatically uses folder names as labels!
train_dataset = ImageFolder(
    root='data/processed/train',
    transform=transform
)

# Folder structure:
# data/processed/train/
#   ├── fake/     → label 0 (alphabetical)
#   └── real/     → label 1
```

### DataLoader

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=32,      # Process 32 images at a time
    shuffle=True,       # Randomize order each epoch
    num_workers=4,      # Parallel data loading
)
```

---

## 10.5 Data Augmentation

### What is Data Augmentation?

```
Data augmentation = Creating "new" training samples by 
modifying existing ones.

Original image → Apply random transforms → "New" image

Why it works:
├── More diverse training data
├── Model learns to be invariant to transforms
├── Reduces overfitting
├── Free data (no new collection needed)
```

### Our Augmentation Pipeline

```
┌─────────────────────┬────────────────────────────────────────┐
│   Augmentation      │            Description                 │
├─────────────────────┼────────────────────────────────────────┤
│ Horizontal Flip     │ Mirror image left-right                │
│ Random Rotation     │ Rotate slightly (-15° to +15°)         │
│ Color Jitter        │ Adjust brightness, contrast, saturation│
│ Gaussian Blur       │ Slightly blur image                    │
│ JPEG Compression    │ Simulate real-world compression        │
│ Random Grayscale    │ 5% chance - color robustness           │
│ Random Erasing      │ Random occlusion patches               │
└─────────────────────┴────────────────────────────────────────┘

Important: Augmentation is ONLY applied to training data.
Validation and test data only get resize + normalize.
```

---

# CHAPTER 11: TRAINING - WHAT WE DID

> This chapter covers model 1, EfficientNet-B0. The CLIP linear probe is in Chapter 16.3 and the robust EfficientNet in Chapter 17.

## 11.1 Training Strategy (Two-Phase Transfer Learning)

We used a two-phase training approach with EfficientNet-B0:

```
┌─────────────────────────────────────────────────────────────┐
│  PHASE 1: Feature Extraction (Epochs 1-3)                   │
│                                                             │
│  - EfficientNet-B0 backbone: FROZEN                         │
│  - Only classifier head trains                              │
│  - Learning rate: 1e-3 (higher, safe with frozen backbone)  │
│  - Purpose: Teach classifier to use pretrained features     │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  PHASE 2: Fine-tuning (Epochs 4-10)                         │
│                                                             │
│  - ALL layers: UNFROZEN                                     │
│  - Entire network trains end-to-end                         │
│  - Learning rate: 1e-4 (lower, protect pretrained weights)  │
│  - Purpose: Adapt backbone features for deepfake detection  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 11.2 Hyperparameters Used

```
┌──────────────────────────┬─────────────────────────────────┐
│      Parameter           │           Value                 │
├──────────────────────────┼─────────────────────────────────┤
│ Model                    │ EfficientNet-B0 (pretrained)    │
│ Input size               │ 224 × 224 × 3                   │
│ Batch size               │ 32                              │
│ Total epochs             │ 10                              │
│ Freeze epochs (Phase 1)  │ 3                               │
│ Phase 1 learning rate    │ 1e-3                            │
│ Phase 2 learning rate    │ 1e-4                            │
│ Optimizer                │ Adam                            │
│ Weight decay             │ 1e-4                            │
│ LR scheduler             │ CosineAnnealingLR               │
│ Loss function            │ CrossEntropyLoss (label_smooth=0.1) │
│ Early stopping patience  │ 5 epochs                        │
│ Gradient clipping        │ max_norm = 1.0                  │
│ Dropout (classifier)     │ 0.3                             │
│ Device                   │ NVIDIA GPU (CUDA); Apple MPS/CPU fallback │
└──────────────────────────┴─────────────────────────────────┘
```

## 11.3 Training Results

### Training History (Final Epochs - Fine-tuning Phase)

```
Epoch  │ Train Acc │ Val Loss │ Val Acc
───────┼───────────┼──────────┼────────
  9    │  99.46%   │  0.200   │ 99.90%
 10    │  99.55%   │  0.200   │ 99.94%
```

### Key Observations

```
1. Training accuracy: ~99.5% (model learned training data very well)
2. Validation accuracy: 99.94% (best epoch is 10; training took 65.3 minutes on a GTX 1660 SUPER)
3. Validation is above training accuracy because training images are augmented
   (cropped, rotated, partly erased), so training is the harder task
4. Val loss still decreasing slightly at epoch 10, so no early stop
5. Model saved checkpoints every 2 epochs for safety
(The earlier MacBook (Apple MPS) run reached best val 97.99% at epoch 8;
 see reports/RESULTS.md section 6 for the comparison.)
```

### Saved Checkpoints

```
saved_models/
├── efficientnet_best.pth      ← Best validation accuracy
├── efficientnet_epoch_2.pth   ← End of Phase 1
├── efficientnet_epoch_4.pth   ← Phase 2, epoch 4
├── efficientnet_epoch_6.pth   ← Phase 2, epoch 6
├── efficientnet_epoch_8.pth   ← Phase 2, epoch 8
└── efficientnet_epoch_10.pth  ← Final epoch
```

## 11.4 Training Techniques Applied

### Label Smoothing (0.1)
```
Instead of hard targets [0, 1], use soft targets [0.05, 0.95]
- Prevents overconfidence
- Better generalization
- Reduces overfitting
```

### Gradient Clipping (max_norm=1.0)
```
Clips gradient magnitude to prevent:
- Exploding gradients
- Unstable training
- Loss spikes
```

### Cosine Annealing LR
```
Learning rate follows cosine curve:
- Starts high → gradually decreases → near zero at end
- Better than fixed LR
- Helps escape local minima early
- Fine-grained convergence at the end
```

### Data Augmentation (Training Only)
```
Applied during training to prevent overfitting:
├── Random horizontal flip (50%)
├── Random rotation (±15°)
├── Color jitter (brightness, contrast, saturation, hue)
├── RandomResizedCrop(224, scale 0.85-1.0)
├── Random grayscale (5%)
├── Random erasing (10%)
└── ImageNet normalization
```

## 11.5 Learning Curves

Training produced learning curve plots saved at:
```
experiments/efficientnet/
├── training_curves.png           ← Loss & accuracy curves
├── learning_curves_simple.png    ← Simplified view
└── learning_curves_complete.png  ← Detailed view
```

```
Expected curve behavior:

Loss:                          Accuracy:
│\                             │         ___________
│ \  train                     │        /
│  \_____                      │       / train
│        \___                  │      /
│   val    \___                │     / val
│              \___            │    /
│                              │   /
└────────────────── epoch      └────────────────── epoch
```

---

# CHAPTER 12: EVALUATION RESULTS

> This chapter covers model 1 on the clean test set. All three models side by side: Chapter 21.2. Damaged images: Chapter 17.

## 12.1 Test Set Performance

After training, we evaluated on the held-out test set (20,000 images):

```
┌─────────────────────────────────────────────────────────┐
│           EFFICIENTNET-B0 TEST RESULTS                   │
├─────────────────┬───────────────────────────────────────┤
│     Metric      │              Value                    │
├─────────────────┼───────────────────────────────────────┤
│  Accuracy       │  99.935%                              │
│  Precision      │  99.97%  (fake = positive class)     │
│  Recall         │  99.90%                               │
│  F1-Score       │  99.93%                               │
│  ROC-AUC        │  0.999999                             │
└─────────────────┴───────────────────────────────────────┘
```

## 12.2 Analysis of Results

### What These Numbers Mean

```
Accuracy = 99.935%
├── Out of 20,000 test images, 19,987 were classified correctly
└── Only 13 mistakes total

Precision = 99.97%
├── When model says "FAKE", it's correct 99.97% of the time
├── Only 3 real faces wrongly flagged as fake
└── Real images almost never flagged as fake

Recall = 99.90%
├── Model catches 99.90% of all fakes
├── Only 10 of 10,000 fakes slip through
└── Almost no fake images missed!

F1-Score = 99.93%
├── Harmonic mean of precision and recall
├── Excellent balance
└── Strong overall performance

ROC-AUC = 0.999999
├── Near-perfect ranking ability
├── Model clearly separates real from fake
└── Threshold-independent excellence
```

### Confusion Matrix Interpretation

```
                    PREDICTED
                 Fake    |    Real
              ┌─────────┬──────────┐
       Fake   │  9,990  │    10    │  (missed only 10 fakes)
ACTUAL        ├─────────┼──────────┤
       Real   │     3   │  9,997   │  (3 real wrongly called fake)
              └─────────┴──────────┘

Key insight:
├── Very high recall (catches almost all fakes)
├── Very high precision (few false accusations)
└── Trade-off: slightly more missed fakes (10) than false alarms (3)
```

### Why High Recall Matters for Deepfakes

```
In deepfake detection, RECALL is critical:
├── Missing a fake (FN) is worse than false alarm (FP)
├── A fake that slips through can cause harm
├── A false alarm just means manual review

Our model: 99.90% recall = catches almost everything!
```

## 12.3 Generated Reports

```
reports/
├── figures/
│   ├── efficientnet_confusion_matrix.png  ← Visual confusion matrix
│   └── efficientnet_roc_curve.png         ← ROC curve plot
└── metrics/
    └── efficientnet_metrics.json          ← Raw metric values
```

---

# CHAPTER 13: EXPLAINABILITY - GRAD-CAM

## 13.1 What is Grad-CAM?

```
Grad-CAM = Gradient-weighted Class Activation Mapping

Purpose: Show WHERE in the image the model is looking
to make its prediction.

Input: Image + Model prediction
Output: Heatmap overlaid on image

┌──────────┐    ┌──────────┐    ┌──────────┐
│ Original │    │ Heatmap  │    │ Overlay  │
│  Image   │    │  (hot =  │    │ (shows   │
│          │    │  model   │    │  where   │
│          │    │  focuses)│    │  model   │
│          │    │          │    │  looks)  │
└──────────┘    └──────────┘    └──────────┘
```

## 13.2 How Grad-CAM Works

```
Step-by-step process:

1. Forward pass:
   - Feed image through EfficientNet-B0
   - Get prediction (e.g., "FAKE" with 91% confidence)
   - Save activations from last conv layer

2. Backward pass:
   - Compute gradients of predicted class w.r.t. last conv layer
   - These gradients tell us which features matter most

3. Weight computation:
   - Global average pool the gradients
   - Get importance weight for each feature map channel

4. Weighted combination:
   - Multiply each feature map by its importance weight
   - Sum all weighted feature maps
   - Apply ReLU (only keep positive contributions)

5. Visualization:
   - Upsample heatmap to image size (224×224)
   - Apply colormap (blue=low, red=high)
   - Overlay on original image
```

## 13.3 Our Implementation

```
Target layer: EfficientNet-B0 → features[-1]
(Last MBConv block - contains highest-level features)

Usage:
python src/gradcam.py --image path/to/face.jpg --model efficientnet

Output: Side-by-side visualization showing:
├── Original image
├── Grad-CAM heatmap (jet colormap)
└── Overlay (60% image + 40% heatmap)
```

Grad-CAM works for both EfficientNet models (`--model efficientnet_robust` for the robust one). It does not work for the CLIP probe: Grad-CAM needs a convolutional feature map (a grid of channels), and a Vision Transformer has 50 tokens instead. A ViT needs a different method, such as attention rollout, which maps how much the class token attends to each patch.

## 13.4 What Grad-CAM Reveals for Deepfakes

```
For FAKE images, model typically focuses on:
├── Face boundaries (blending artifacts)
├── Eye regions (unnatural reflections)
├── Nose/mouth area (generation artifacts)
├── Skin texture (too smooth or inconsistent)
└── Hair boundaries (common artifact location)

For REAL images, model typically shows:
├── More diffuse attention
├── Natural face regions
├── Less concentrated hotspots
└── Overall balanced attention

Why this matters:
├── Proves model learned meaningful features (not shortcuts)
├── Builds trust in predictions
├── Helps understand model limitations
└── Required for academic/professional presentations
```

---

# CHAPTER 14: WEB APPLICATION (STREAMLIT)

## 14.1 What We Built

The app (`app/streamlit_app.py`) is the live demo. It loads every trained model it finds in `saved_models/` and shows their answers side by side.

| Tab | What you do | What you see |
|---|---|---|
| Detect | Pick one of 8 test faces (4 real, 4 fake) or upload your own photo | Each model's fake probability and verdict, plus Grad-CAM heatmaps for the two EfficientNet models |
| Robustness lab | Pick a damage (JPEG, blur, noise, downscale) and a level | The damaged image next to the original, and how each model's answer changes |
| Compare models | Nothing; it is a read-only page | The 16-row comparison (quality, cost, serving) and the result figures |
| How it works | Nothing; it is a read-only page | The pipeline, the three models and the limits, in plain words |

The levels in the Robustness lab are the same ones the full robustness test used on 20,000 images (Chapter 17), so the demo and the report agree.

## 14.2 How a Prediction Is Made

```mermaid
flowchart LR
    A[Photo] --> B{Crop to the face?}
    B -- yes --> C[YuNet finds the face<br/>square crop, Chapter 19]
    B -- no --> D[Whole photo]
    C --> E[Resize to 256 px<br/>like the dataset]
    D --> E
    E --> F[Resize to 224 px<br/>ImageNet normalisation]
    F --> G[Each model]
    G --> H[Softmax: fake probability]
    H --> I[Verdict: FAKE if ≥ 0.5]
```

## 14.3 Running the App

```bash
.venv\Scripts\streamlit run app/streamlit_app.py
```

It opens at http://localhost:8501. The file `.streamlit/config.toml` keeps the app on this computer only (`server.address = "localhost"`), turns off Streamlit's usage statistics and sets the colours.

## 14.4 Design Choices

| Choice | Why |
|---|---|
| Models load once and stay in memory (`st.cache_resource`) | Switching images is instant; loading CLIP takes seconds |
| Only models whose weights exist are shown | The app still runs if a `.pth` file is missing |
| Grad-CAM hooks are removed after each heatmap | Each heatmap adds hooks to the model; without removal they pile up and slow every later prediction |
| The comparison tab reads the same JSON files as the report and slides (`src/comparison.py`) | One source of truth: no number can differ between app, notebook and slides |
| Tested with Streamlit's AppTest (`tests/test_app.py`) | The test runs the app headless and checks the title and that every available model gets its verdict bars |

---

# CHAPTER 15: VISION TRANSFORMERS AND CLIP

## 15.1 Why a Second Model

EfficientNet is a CNN pre-trained on ImageNet labels. To know whether our result depends on that choice, we compare it with a model that differs in every important way.

| | EfficientNet-B0 | CLIP ViT-B/32 |
|---|---|---|
| Network family | CNN: small filters slide over the image | Transformer: the image is cut into patches that all look at each other |
| Pre-trained on | ImageNet: 1.28 million photos, 1,000 class labels | 400 million image–caption pairs from the internet |
| What pre-training taught it | Which of 1,000 objects is in a photo | Which caption belongs to which photo |
| How we adapted it | Trained every weight (full fine-tuning) | Trained one small final layer (linear probe) |
| Weights | 4.66 million, all trained | 87.85 million, 1,026 trained |

What it means: if both did well, the task would be easy for any modern model. They do not do equally well, and the gap tells us what kind of knowledge detection needs (Section 16.8).

## 15.2 How a Vision Transformer Reads an Image

ViT-B/32 means "Vision Transformer, Base size, 32-pixel patches".

```mermaid
flowchart LR
    I[224×224 image] --> P[49 patches<br/>32×32 px each]
    P --> E[Patch embedding<br/>3,072 → 768 numbers]
    E --> T[+ class token<br/>+ position embedding<br/>50 tokens × 768]
    T --> L[12 transformer layers<br/>self-attention + MLP]
    L --> C[Class token output]
    C --> J[Projection 768 → 512]
    J --> F[Image embedding<br/>512 numbers]
```

Step by step:

1. **Patches.** The 224×224 image is cut into a 7×7 grid: 49 patches of 32×32 pixels.
2. **Patch embedding.** Each patch is 32 × 32 × 3 = 3,072 numbers. One learned matrix turns it into 768 numbers, a "token". In code this is a convolution with a 32×32 kernel and stride 32 (2,359,296 weights).
3. **Class token.** One extra learned token is put in front: 50 tokens in total. It holds no pixels; its job is to collect a summary of the whole image.
4. **Position embedding.** A learned vector is added to each token, so the model knows where each patch came from. A transformer has no built-in sense of order; without this, a shuffled image would look the same.
5. **12 transformer layers.** Each layer does self-attention (every token looks at every other token) and then a small MLP on each token (768 → 3,072 → 768).
6. **Output.** The class token's final 768 numbers are projected to 512. That is the image embedding.

### Self-attention in plain words

For each token the layer makes three vectors:

| Vector | Plain meaning |
|---|---|
| Query (Q) | "What am I looking for?" |
| Key (K) | "What do I contain?" |
| Value (V) | "What do I pass on if someone attends to me?" |

How much token A attends to token B is the dot product of A's query with B's key. The scores are scaled, turned into weights with softmax, and A's output is the weighted sum of all values:

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d) · V        d = 64 (768 split over 12 heads)
```

"12 heads" means this is done 12 times in parallel with different Q, K, V matrices, so each head can look for a different relationship (for example, one head links the two eyes, another links skin patches).

### CNN versus ViT

| | CNN (EfficientNet) | ViT (CLIP) |
|---|---|---|
| What one unit sees at first | A small neighbourhood (3×3 or 5×5 pixels) | The whole image, from layer 1 |
| Built-in assumptions | Nearby pixels belong together; a pattern means the same anywhere | Almost none; it learns them from data |
| Data it needs to pre-train well | Moderate (ImageNet is enough) | A lot (CLIP used 400 million pairs) |
| Cost grows with | Image area | Number of tokens squared (only 50 here) |

### QuickGELU

The MLP inside each layer uses an activation function. OpenAI trained CLIP with QuickGELU, `x · sigmoid(1.702 · x)`, a fast approximation of GELU. The open_clip library's plain `ViT-B-32` setting uses exact GELU; loading OpenAI's weights into it gives slightly wrong features. We load `ViT-B-32-quickgelu` (`src/models/clip_probe.py`) so the weights run with the activation they were trained with.

## 15.3 How CLIP Was Pre-trained: Contrastive Learning

CLIP stands for Contrastive Language–Image Pre-training (Radford et al., 2021). It has two encoders that output vectors of the same size (512 for ViT-B/32):

- an image encoder (the ViT above)
- a text encoder (a transformer that reads captions)

Training on one batch of N image–caption pairs:

1. Encode the N images and the N captions. Scale every vector to length 1.
2. Compute all N × N cosine similarities (image i with caption j).
3. The N correct pairs sit on the diagonal. The loss pushes each diagonal similarity up and every other one down.
4. Before softmax, similarities are divided by a learned temperature τ that controls how sharp the choice is.

| | caption 1 | caption 2 | caption 3 |
|---|---|---|---|
| image 1 | **high** | low | low |
| image 2 | low | **high** | low |
| image 3 | low | low | **high** |

```
S[i, j] = cos(image_i, caption_j) / τ
Loss    = ½ · ( CrossEntropy(rows of S, diagonal) + CrossEntropy(columns of S, diagonal) )
```

The row term asks "which caption is this image's?"; the column term asks "which image is this caption's?". OpenAI used 400 million pairs and batches of 32,768, so each image competed against 32,767 wrong captions per step.

What it means: CLIP's image embedding describes what a human would write about the image: objects, scene, style, sometimes "a drawing" versus "a photo". Nothing in this objective rewards noticing invisible pixel-level traces, which matters for us (Section 16.8).

## 15.4 CLIP's Own Normalisation

Every pre-trained model expects pixels normalised the way it was trained.

| | Mean (R, G, B) | Std (R, G, B) |
|---|---|---|
| ImageNet (EfficientNet) | 0.485, 0.456, 0.406 | 0.229, 0.224, 0.225 |
| OpenAI CLIP | 0.481, 0.458, 0.408 | 0.269, 0.261, 0.276 |

Our data loader normalises with ImageNet values for every model. Inside the CLIP model, `imagenet_to_clip_normalization` undoes the ImageNet step and applies CLIP's. So one data pipeline serves all three models. This matters because a frozen model cannot adapt to inputs that are shifted or scaled wrongly.

---

# CHAPTER 16: WAYS TO ADAPT A PRE-TRAINED MODEL (CLIP TRAINING TYPES)

Chapter 5 described two options: freeze the backbone, or fine-tune it. In practice there is a ladder of options, from "train nothing" to "train everything". Each step up trains more weights, needs more data and compute, and can fit the task more closely, but risks losing the general knowledge from pre-training.

```mermaid
flowchart TB
    Z["Zero-shot<br/>train nothing"] --> K["k-NN probe<br/>train nothing, store examples"]
    K --> LP["Linear probe<br/>train one layer — our CLIP"]
    LP --> PE["Parameter-efficient fine-tuning<br/>LoRA, adapters, prompts"]
    PE --> PF["Partial fine-tuning<br/>last few blocks"]
    PF --> FF["Full fine-tuning<br/>every weight — our EfficientNets"]
    FF --> S["Training from scratch<br/>no pre-training"]
```

## 16.1 Zero-shot Classification

**How it works.** Write one sentence per class, for example "a photo of a real human face" and "an AI-generated image of a human face". Encode both with CLIP's text encoder. For a test image, compute its cosine similarity to each sentence; the closest sentence wins. Multiplying the similarities by 100 and applying softmax gives probabilities.

**Trains:** nothing. **Needs:** no labelled images at all.

**Prompt engineering.** Results change with the wording. The CLIP paper averaged the text embeddings of many templates ("a photo of a {}", "a blurry photo of a {}", ...), called prompt ensembling.

**For our task:** weak in principle. Internet captions rarely say whether a face is generated, and the cues we need are pixel-level, not about content. We did not run it; it would be a cheap extension (it needs CLIP's text encoder, which our model does not keep).

## 16.2 k-Nearest-Neighbour (k-NN) Probe

**How it works.** Encode every training image once and store the embeddings with their labels. For a new image, find the k most similar stored embeddings and take a majority vote.

**Trains:** nothing. **Needs:** labelled images, and memory for all embeddings (100,000 × 512 numbers ≈ 205 MB in 32-bit floats).

Ojha et al. (2023) tested both nearest-neighbour and linear probing on CLIP features for fake detection. We use the linear probe: one small layer and the same prediction time whatever the training set size.

## 16.3 Linear Probe (What We Did for CLIP)

**How it works.** Freeze the whole encoder. Put one linear layer (512 → 2) on the image embedding. Train only that layer. Code: `src/models/clip_probe.py` and `src/train_clip.py`.

```mermaid
flowchart LR
    A[Image] --> B["CLIP ViT-B/32<br/>frozen, 87,849,216 weights"]
    B --> C["512 features<br/>scaled to length 1"]
    C --> D["Linear layer 512 → 2<br/>1,026 trained weights"]
    D --> E[fake / real]
```

| Setting | Our value | Why |
|---|---|---|
| Encoder | ViT-B/32, OpenAI weights, frozen | The point is to test the pre-trained features as they are |
| Features | 512 per image, scaled to length 1 | CLIP compares embeddings by direction, not length |
| Trained weights | 1,026 (512 × 2 + 2 biases) | |
| Feature extraction | Once: 7.1 min for 120,000 images (train + validation) | A frozen encoder gives the same features every time, so we compute them once and keep them on the GPU |
| Augmentation | None | A random crop changes the features, so the encoder would have to run again every epoch (7 min × 300 epochs) |
| Optimiser | Adam, learning rate 1e-2, cosine decay over 300 epochs, batch 1,024 | Length-1 features need large weights; a high starting rate gets there fast. A first try with 30 epochs at 1e-3 had not converged |
| Loss | Cross-entropy, no label smoothing | |
| Best epoch | 150 of 300 (validation 94.69%) | The checkpoint keeps the best validation epoch |
| Total time | 7.5 min | The 300 epochs on cached features take under half a minute |
| Test accuracy | 94.575% (1,085 mistakes in 20,000) | |

**Why "linear" matters.** A linear layer can only draw a flat boundary (a hyperplane) through the 512-number space. So the probe measures how well real and fake are already separated in CLIP's space ("linearly separable"). 94.6% means most faces are; the remaining 5% cannot be split by any flat cut there.

**Same as logistic regression.** A linear layer with softmax and cross-entropy is exactly multinomial logistic regression. The CLIP paper itself used scikit-learn's logistic regression for its linear-probe results; we use PyTorch so the probe saves and loads like our other models.

## 16.4 Parameter-Efficient Fine-Tuning (PEFT)

The middle ground: keep the original weights frozen, but add a small number of new trainable weights inside the network, so the features themselves can change a little.

| Method | What is added | Trainable weights (ViT-B/32 example) |
|---|---|---|
| LoRA (Hu et al., 2022) | For chosen weight matrices W, a low-rank update: W + B·A | Rank 8 on the query and value matrices of all 12 layers: 24 × 2 × 768 × 8 = 294,912 (0.3% of 87.8 M) |
| Adapters (Houlsby et al., 2019; CLIP-Adapter, Gao et al., 2021) | Small bottleneck MLPs after layers or on top of the features | Usually 1–5% of the model |
| Visual prompt tuning (VPT, Jia et al., 2022) | A few learned extra tokens next to the 50 image tokens | 10 tokens × 768 = 7,680 per layer where added |
| Prompt learning (CoOp, Zhou et al., 2022) | Learned word vectors replace the hand-written words of a zero-shot prompt | 16 tokens × 512 = 8,192 |

**LoRA in plain words.** The change a task needs in a big matrix can often be approximated by multiplying two thin matrices: A (8 × 768) and B (768 × 8). Training only the thin ones saves memory. B starts at zero, so training begins from exactly the pre-trained model. After training, B·A can be added into W, so serving costs nothing extra.

**What it costs.** Memory drops (no gradients or optimiser state for the frozen weights). Compute per step stays close to full fine-tuning, because the gradient still has to flow back through the whole network to reach the small added weights.

## 16.5 Partial and Full Fine-Tuning

**Partial fine-tuning:** unfreeze only the last few blocks and the head. The early blocks, which detect generic edges and textures, stay frozen.

**Full fine-tuning:** train every weight with a small learning rate. This is what we did for both EfficientNets.

**Full fine-tuning of CLIP on our GPU (rough estimate, not run):**

| Item | Estimate | How |
|---|---|---|
| Memory | About 1.4 GB plus activations; fits in 6 GB at batch 32 | Weights 351 MB + gradients 351 MB + Adam's two running averages 703 MB |
| Time | About 3 hours for 10 epochs (EfficientNet: 65 min) | A training step costs about 3 forward passes; 322 images/s forward means about 100 images/s training, so about 17 min per 100,000 images |

**The risk: feature distortion.** Kumar et al. (2022) showed that fine-tuning with a new, random head can damage the pre-trained features. The first large, noisy gradients from the random head flow back into the encoder before the head has learned anything. The model then does worse on data unlike its training set. Their fix is **LP-FT**: first linear-probe (train the head only), then fine-tune everything.

**Our EfficientNet schedule is LP-FT.** Phase 1 trains only the new head for 3 epochs at 1e-3 while the backbone is frozen, which is a probe (with a 2-layer head instead of 1); phase 2 trains every weight at 1e-4. So our two models are the two halves of the same recipe: CLIP stops after the probe, EfficientNet continues.

**WiSE-FT (Wortsman et al., 2022)** is another fix: average the weights of the zero-shot model and the fine-tuned model, to keep some of the first's robustness and some of the second's accuracy.

## 16.6 Training From Scratch

Random weights, no pre-training. With 100,000 images a model would likely learn this dataset's shortcuts and little else, and training would take far longer. Not used.

## 16.7 Side by Side

| Type | Weights trained | Labelled data | Compute | Can it learn new low-level cues? | In our project |
|---|---|---|---|---|---|
| Zero-shot | 0 | None | Encode only | No | Not run |
| k-NN probe | 0 | Yes, stored | Encode + search | No | Not run |
| Linear probe | 1,026 | Yes | Encode once + seconds | No, it only reads existing features | CLIP: 94.575% |
| LoRA / adapters / prompts | Thousands to a million | Yes | Near full fine-tuning per step, less memory | Partly | Not run |
| Partial fine-tuning | Last blocks | Yes | Medium | Partly | Not run |
| Full fine-tuning (LP-FT) | 4,664,446 | Yes | 65–88 min | Yes | EfficientNet: 99.935%; robust: 99.910% |
| From scratch | All | Very many | Highest | Yes, but overfits | Not run |

## 16.8 Why We Chose the Linear Probe for CLIP

1. **It answers a clear question:** do general-purpose features, unchanged, already know real from fake? Ojha et al. (2023) found that a linear probe on frozen CLIP features generalised to new generators far better than detectors trained end to end, which mostly learned traces of the one generator they were trained on. They used the larger ViT-L/14; we test the idea with ViT-B/32, which fits our GPU and time.
2. **It is the opposite end of the ladder from EfficientNet:** 1,026 trained weights against 4.66 million. The gap between them measures what full training adds.
3. **It is cheap:** 7.5 minutes, 0.016 kWh, and the trained part is 4 KB.
4. **It is fair:** same data, same splits, same test set, same seed as the other models.

**What we learned:**

| Finding | What it means |
|---|---|
| Linear probe 94.6% against full fine-tuning 99.9% | The last 5 points need cues that CLIP's features do not lay out in a separable way. Most likely the fine pixel and frequency traces of the generator (Chapter 18): matching captions never rewarded noticing them |
| Under damage, CLIP's worst case is 70.0%, the original EfficientNet's 50.0% | CLIP likely leans more on overall content, which damage hurts less. But it still loses up to 25 points |
| The robust EfficientNet beats CLIP at every damage level (worst 94.8%) | Training the right weights on the right data beats general features here |

**Next steps with more time:** LP-FT or LoRA on CLIP, a larger CLIP (ViT-L/14, as Ojha et al.), and a test on faces from other generators (diffusion models).

---

# CHAPTER 17: ROBUST TRAINING (MODEL 3)

## 17.1 The Problem We Found

The robustness test (`src/robustness.py`) damages all 20,000 test images in a fixed way and measures accuracy again. The original EfficientNet collapsed:

| Damage | Accuracy | Fakes caught |
|---|---|---|
| None | 99.935% | 99.90% |
| Blur σ = 1 px | 55.0% | 10.1% |
| Blur σ = 1.5 or 2 px | 50.0% | 0% |
| Downscale to half size | 50.0% | 0.01% |
| JPEG quality 30 | 91.2% | |
| Noise std 0.1 | 57.25% | |

50% on a balanced test set is a coin flip. Here the model calls every blurred face **real**: it catches no fakes but raises no false alarms either. The traces it used to spot fakes are gone after blur, so every face looks real to it. A one-pixel blur is what many messaging apps and cameras do anyway.

## 17.2 The Idea: Show the Model Damaged Images in Training

If the model sometimes sees damaged faces during training, with the correct label, it has to find cues that survive the damage. This is data augmentation: each augmentation states a change that should **not** change the answer.

`RandomDegradation` (`src/degradations.py`): with probability 0.5, apply exactly one of four damages at a random strength.

| Damage | Range in training | Levels in the test |
|---|---|---|
| JPEG quality | 30–95 (whole number) | 90, 70, 50, 30 |
| Blur σ | 0.3–2.0 px | 0.5, 1, 1.5, 2 |
| Noise std (0–1 pixel scale) | 0.01–0.1 | 0.02, 0.05, 0.1 |
| Downscale factor (shrink, then enlarge back) | 0.25–0.9 | 0.75, 0.5, 0.25 |

| Decision | Why |
|---|---|
| Probability 0.5 | Half the images stay clean, so the model keeps its clean-image skill |
| One damage at a time, random strength | The model sees the whole range, not only the test levels |
| Applied to the 256 px image before crop and resize | The same point where the robustness test applies it |
| A fresh noise pattern per training image | Otherwise the model could memorise one pattern. The test uses one fixed pattern, so runs are repeatable and fair to both classes |
| Everything else unchanged | Same architecture, LP-FT schedule, epochs and seed, so the damage training is the only difference |

The settings live in one place: `DEGRADATION_AUGMENTATION` in `src/config.py`.

## 17.3 Training

| | Original | Robust |
|---|---|---|
| Epochs | 10 | 10 |
| Best validation accuracy | 99.94% (epoch 10) | 99.92% (epoch 9) |
| Training time | 65.3 min | 88.2 min |
| Energy (upper estimate) | 0.136 kWh | 0.184 kWh |

The extra time comes from JPEG encoding and blurring on the CPU, plus a slow first epoch while the hard disk was not yet cached.

**A bug found after training.** Windows data loading runs 4 worker processes, each with its own copy of the transform. The first version kept a private random generator inside `RandomDegradation`; every worker got a copy in the same state, so all four drew the same damage sequence. The model saw about a quarter as many distinct damages as intended, and the noise patterns repeated. PyTorch gives each worker a different seed for Python's global `random`, so the fix is to draw from that (`src/degradations.py`, tested by `test_random_degradation_follows_each_workers_seed`). The reported robust model was trained before the fix. Lesson: random state inside a transform must come from the worker, not from the object.

**Train accuracy below validation accuracy** (98.7% against 99.9% at epoch 10) is normal here: half the training images are damaged and harder, while validation images are clean.

## 17.4 Results

**Clean test set (20,000 images):**

| | Original | Robust |
|---|---|---|
| Accuracy | 99.935% | 99.910% |
| Mistakes | 13 | 18 |
| Fakes missed | 10 | 5 |
| Real faces flagged as fake | 3 | 13 |

The cost of robustness: 5 more mistakes in 20,000 (0.025 points). The robust model catches more fakes but wrongly flags more real faces.

**Damaged test set (accuracy):**

| Damage | Original EfficientNet | Robust EfficientNet | CLIP probe |
|---|---|---|---|
| JPEG quality 90 / 70 / 50 / 30 | 99.72 / 98.66 / 97.24 / 91.17% | 99.75 / 99.52 / 99.23 / 98.41% | 84.61 / 86.45 / 81.59 / 70.03% |
| Blur σ 0.5 / 1 / 1.5 / 2 px | 99.83 / 55.03 / 50.00 / 50.00% | 99.87 / 99.65 / 99.02 / 97.68% | 93.88 / 91.55 / 86.09 / 77.11% |
| Noise std 0.02 / 0.05 / 0.1 | 96.15 / 88.47 / 57.25% | 99.41 / 98.25 / 94.84% | 82.12 / 81.65 / 76.80% |
| Downscale 0.75 / 0.5 / 0.25 | 75.34 / 50.01 / 50.00% | 99.72 / 99.37 / 96.28% | 92.05 / 89.78 / 77.57% |
| **Worst case** | **50.0%** | **94.84%** (noise 0.1) | **70.0%** (JPEG 30) |

Source: `reports/metrics/robustness.json`; figure: `reports/figures/robustness.png`.

## 17.5 What This Teaches

| Lesson | What it means |
|---|---|
| Shortcut learning | A model learns the easiest cue that works on its training data. Nothing in the original training discouraged relying on fine traces, so it did |
| Augmentation encodes invariance | Training on damaged copies with the same label tells the model "this change must not change your answer" |
| Test what users will send | Clean-test accuracy (99.9%) hid a model that fails on a one-pixel blur |
| Honest limit | The test uses the same four damage types as training (at fixed levels inside the training ranges). It shows the model handles these damages, not that it handles every unseen kind |

---

# CHAPTER 18: FREQUENCY ANALYSIS — WHY BLUR BREAKS THE ORIGINAL MODEL

## 18.1 Frequencies in an Image

Any image can be written as a sum of waves of different fineness.

| Frequency | What it is in a face photo |
|---|---|
| Low | Smooth changes: face shape, lighting, skin tone |
| High | Fast changes: skin texture, hair strands, sharp edges, sensor noise, and generator traces |

The 2D Fourier transform (computed with the FFT algorithm) measures how much of each wave an image contains.

| Damage | Effect on frequencies |
|---|---|
| Blur | Removes high frequencies (a low-pass filter) |
| Downscale | Removes high frequencies (they cannot fit in fewer pixels) |
| JPEG | Drops fine detail inside each 8×8 block |
| Noise | Adds random high-frequency energy |

## 18.2 What We Measured (`src/frequency.py`)

1. Take 2,000 real and 2,000 fake test faces (seed 42), in grayscale.
2. For each face: 2D FFT, then magnitude, then log (so tiny and huge values both show). Average per class.
3. **Radial profile:** average the spectrum over rings at the same distance from the centre. Distance from the centre is frequency; the direction is ignored. The corners are included, because fine diagonal detail lives there.
4. Split the frequency axis into 6 equal bands, coarsest first, and take the mean of (fake − real) in each band.
5. Repeat after a 1-pixel blur (σ = 1), the level where the original model fell to 55%.

## 18.3 Results

| Band (1 = coarsest, 6 = finest) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Clean: fake − real | −0.031 | −0.064 | −0.067 | −0.066 | −0.075 | −0.057 |
| Blurred: fake − real | −0.032 | −0.064 | −0.059 | −0.044 | −0.019 | −0.011 |

What it means:

- Fakes have slightly less energy than real photos at every frequency (all numbers are negative). The gap peaks in band 5, the second-finest (−0.075).
- After blur, the two finest bands lose most of their gap: band 5 from −0.075 to −0.019 (75% gone), band 6 from −0.057 to −0.011 (**81% gone**). The coarse bands barely change.
- A model that relied on the fine-band gap loses its cue, which matches the collapse to 50%.
- The robust model had to learn to also use the coarse differences, which blur leaves.

Figure: `reports/figures/frequency_spectrum.png`. Numbers: `reports/metrics/frequency.json`.

**Caveat:** this shows a difference in class averages, not proof of what the network looks at. It agrees with the robustness test and with Grad-CAM (Chapter 13): three different kinds of evidence pointing the same way.

---

# CHAPTER 19: FACE CROPPING FOR REAL-WORLD PHOTOS

## 19.1 The Problem: Domain Shift

Every image in the dataset is a 256×256 face crop, framed the same way. The real faces come from FFHQ (Flickr-Faces-HQ) and the fakes from StyleGAN; both are aligned face crops. A phone photo with a small face in one corner looks nothing like that, so a prediction on it is unreliable. "Domain shift" means the data at use time differs from the training data.

The fix: find the face and crop it so it is framed like the training images.

## 19.2 How It Works (`src/face_crop.py`)

```mermaid
flowchart LR
    A[Photo] --> B[Shrink so the longest side ≤ 1024 px<br/>for speed]
    B --> C[YuNet face detector]
    C --> D{A face with<br/>confidence ≥ 0.7?}
    D -- no --> E[Use the whole photo<br/>and tell the user]
    D -- yes --> F[Square crop:<br/>side = 1.34 × face size<br/>face centre at 55% of the height]
    F --> G[Keep the crop inside the photo]
    G --> H[Resize to 256 px]
```

| Choice | Why |
|---|---|
| YuNet (`cv2.FaceDetectorYN`, a 232 KB model file in `saved_models/`) | A small, fast CNN face detector built into OpenCV. OpenCV 5 dropped the old Haar cascade detectors, and YuNet needs no extra package |
| The most confident face | A photo can contain several faces; the app judges one |
| Crop kept inside the photo | A crop past the edge would be filled with black, which the models never saw in training |

## 19.3 How the Numbers Were Chosen

They were measured, not guessed. We ran YuNet on 300 test faces and recorded how the dataset frames them:

| Measure | Median | 10th–90th percentile |
|---|---|---|
| Image side ÷ face side | 1.34 | 1.24–1.47 |
| Face centre (fraction of width, height) | 0.50, 0.55 | |

Using those values frames a cropped face the way the dataset does, so the models see faces at the scale they learned. A test (`tests/test_face_crop.py`) places a dataset face inside a larger canvas, crops it back, and checks that the crop overlaps the original framing (IoU above 0.85). Our first guess, a fixed 25% margin, failed that test at 0.74: it framed faces 12% looser than the dataset.

---

# CHAPTER 20: COST AND SERVING

## 20.1 What We Measured (`src/benchmark.py`)

All on the same machine: GTX 1660 SUPER (6 GB, 125 W power limit), Windows 11, PyTorch 2.

| | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|---|
| Trained weights | 4,664,446 | 4,664,446 | 1,026 |
| Total weights | 4,664,446 | 4,664,446 | 87,850,242 |
| Training time | 65.3 min | 88.2 min | 7.5 min |
| Training energy (upper estimate) | 0.136 kWh | 0.184 kWh | 0.016 kWh |
| Weights file | 18.8 MB | 18.8 MB | 351.4 MB (trained part: 4 KB) |
| GPU peak memory (batch 128) | 1,441 MB | 1,441 MB | 834 MB |
| GPU time per image (batch 1) | 6.7 ms | 6.6 ms | 6.8 ms |
| GPU throughput (batch 128) | 1,047 images/s | 1,048 images/s | 322 images/s |
| CPU time per image | 13.7 ms | 13.0 ms | 29.8 ms |

Numbers: `reports/metrics/benchmark.json`.

## 20.2 How to Read It

| Row | What it means |
|---|---|
| Energy | Training minutes ÷ 60 × 125 W ÷ 1000. An upper estimate: the GPU does not always draw its full limit, and the CPU and disk are not counted. 0.136 kWh is about a 1 kW kettle running for 8 minutes |
| GPU time per image (batch 1) | One image at a time, like the app. All three are about 6.7 ms, because at batch 1 the GPU mostly waits on overhead (launching many small operations), not on arithmetic |
| GPU throughput (batch 128) | Many images at once, like scanning a folder. Now the arithmetic shows: ViT-B/32 needs about 4.4 billion multiply-adds per image, EfficientNet-B0 about 0.39 billion. CLIP is 3.3× slower, not 11×, because EfficientNet's depthwise convolutions use the GPU less efficiently per multiply-add |
| GPU memory | CLIP uses **less**: per layer it holds only 50 tokens × 768 numbers per image, while EfficientNet's early layers hold large 112×112 feature maps with expanded channels |
| CPU time | On a CPU the operation count matters directly: CLIP is about 2× slower |
| Weights file | CLIP's file holds the whole frozen encoder (351 MB). Only 4 KB is trained, so the probe alone could be shipped if the encoder is downloaded separately |

## 20.3 Which Model to Deploy

| Model | When to choose it |
|---|---|
| **Robust EfficientNet (recommended)** | Same serving cost as the original; at most 5.2 points lost under damage instead of 50; 5 more mistakes per 20,000 clean images |
| Original EfficientNet | Only if every image is guaranteed clean and uncompressed, which is rarely true |
| CLIP probe | When retraining must be very fast (7.5 min) or labelled data is scarce; lower accuracy and slower serving |

---

# CHAPTER 21: PROJECT SUMMARY

## 21.1 What We Did

```mermaid
flowchart LR
    D["Data<br/>140k faces, 100k/20k/20k split"] --> M1["EfficientNet-B0<br/>full fine-tuning"]
    D --> M2["CLIP ViT-B/32<br/>linear probe"]
    D --> M3["EfficientNet-B0 robust<br/>+ damage training"]
    M1 --> E["Same test set<br/>20,000 images"]
    M2 --> E
    M3 --> E
    E --> R["Robustness test<br/>JPEG, blur, noise, downscale"]
    R --> F["Frequency analysis<br/>why blur breaks it"]
    E --> G["Grad-CAM<br/>where it looks"]
    E --> B["Benchmark<br/>cost and serving"]
    M3 --> A["Streamlit app<br/>with face cropping"]
```

## 21.2 Key Results

| | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|---|
| Test accuracy | 99.935% | 99.910% | 94.575% |
| Mistakes in 20,000 | 13 | 18 | 1,085 |
| Fakes caught (recall) | 99.90% | 99.95% | 94.75% |
| ROC-AUC | 0.999999 | 0.9999 | 0.9878 |
| Worst case under damage | 50.0% | 94.84% | 70.0% |
| Training time | 65.3 min | 88.2 min | 7.5 min |
| GPU throughput | 1,047 images/s | 1,048 images/s | 322 images/s |

## 21.3 Project Structure

```
deepfake-detector/
├── src/
│   ├── models/
│   │   ├── efficientnet.py    ← EfficientNet-B0 + custom head
│   │   └── clip_probe.py      ← frozen CLIP + linear layer
│   ├── utils/
│   │   ├── helpers.py         ← seeds, checkpoints, early stopping
│   │   └── metrics.py         ← metrics and plots
│   ├── config.py              ← every setting, in one place
│   ├── dataset.py             ← data loading and augmentation
│   ├── degradations.py        ← JPEG, blur, noise, downscale
│   ├── train.py               ← trains both EfficientNets
│   ├── train_clip.py          ← trains the CLIP probe
│   ├── evaluate.py            ← test-set metrics and predictions
│   ├── robustness.py          ← damaged test set
│   ├── frequency.py           ← Fourier analysis
│   ├── benchmark.py           ← cost and speed
│   ├── comparison.py          ← the side-by-side table
│   ├── face_crop.py           ← YuNet face cropping
│   ├── gradcam.py             ← explainability
│   ├── predict.py             ← command-line prediction
│   └── slides.py              ← slide helpers for create_ppt.py
├── app/streamlit_app.py       ← web app
├── notebooks/deepfake_analysis.ipynb ← end-to-end walkthrough
├── tests/                     ← pytest suite
├── create_ppt.py              ← builds the slide deck
├── saved_models/              ← trained weights (.pth) and the face detector
├── experiments/               ← training logs and curves
├── reports/                   ← RESULTS.md, figures, metrics (JSON)
└── docs/                      ← this documentation
```

## 21.4 Commands

```bash
# Train
python src/train.py --model efficientnet
python src/train.py --model efficientnet_robust
python src/train_clip.py

# Test, damage test, frequency analysis, benchmark
python src/evaluate.py --model efficientnet
python src/robustness.py
python src/frequency.py
python src/benchmark.py

# Explain and predict
python src/gradcam.py --image path/to/face.jpg --model efficientnet_robust
python src/predict.py --image path/to/face.jpg --model efficientnet_robust

# Slides, app, tests
python create_ppt.py
streamlit run app/streamlit_app.py
python -m pytest -q
```

## 21.5 References

- Tan & Le (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.
- Dosovitskiy et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR.
- Radford et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML.
- Ojha, Li & Lee (2023). Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR.
- Kumar et al. (2022). Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. ICLR.
- Wortsman et al. (2022). Robust Fine-Tuning of Zero-Shot Models (WiSE-FT). CVPR.
- Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Houlsby et al. (2019). Parameter-Efficient Transfer Learning for NLP (adapters). ICML.
- Gao et al. (2021). CLIP-Adapter: Better Vision-Language Models with Feature Adapters. arXiv.
- Jia et al. (2022). Visual Prompt Tuning. ECCV.
- Zhou et al. (2022). Learning to Prompt for Vision-Language Models (CoOp). IJCV.
- Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Wu et al. (2023). YuNet: A Tiny Millisecond-level Face Detector. Machine Intelligence Research.
- Karras, Laine & Aila (2019). A Style-Based Generator Architecture for Generative Adversarial Networks (StyleGAN, FFHQ). CVPR.

---

*End of Technical Deep Dive*
