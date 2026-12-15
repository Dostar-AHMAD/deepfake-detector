# Deepfake Image Detection: Technical Deep Dive

## Document Information
- **Project**: Deepfake Image Detector (Semester Project)
- **Purpose**: Complete technical reference for understanding the entire project
- **Approach**: Zero assumed knowledge — everything explained from basics
- **Last Updated**: Session 2 - Environment Setup & Data Pipeline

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
    - Architecture
    - How It Works
    - Features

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

```
A web application that allows anyone to:
1. Upload a face image
2. Get instant real/fake prediction
3. See confidence score
4. View probability distribution

Tech stack:
├── Streamlit (Python web framework)
├── PyTorch (model inference)
├── EfficientNet-B0 (trained model)
└── Runs locally on any machine
```

## 14.2 How It Works

```
User uploads image
        ↓
┌─────────────────────────┐
│  1. Load image (PIL)    │
│  2. Resize to 224×224   │
│  3. Normalize (ImageNet)│
│  4. Convert to tensor   │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│  5. Feed to model       │
│  6. Get raw outputs     │
│  7. Apply softmax       │
│  8. Get probabilities   │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│  9. Display prediction  │
│ 10. Show confidence     │
│ 11. Show prob bar       │
└─────────────────────────┘
```

## 14.3 Running the App

```bash
streamlit run app/streamlit_app.py
```

Opens in browser at http://localhost:8501

## 14.4 Features

```
├── Image upload (JPG, PNG, WebP)
├── EfficientNet-B0 inference
├── Real/Fake prediction with confidence
├── Probability distribution display
├── Progress bar visualization
└── Clean, professional UI
```

---

# CHAPTER 15: PROJECT SUMMARY

## 15.1 What We Accomplished

```
┌─────────────────────────────────────────────────────────────┐
│                    PROJECT PIPELINE                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. DATA PREPARATION                                        │
│     ├── Downloaded 140k face images (Kaggle)                │
│     ├── Organized into train/val/test splits                │
│     ├── 100k train + 20k val + 20k test                     │
│     └── Balanced classes (50% real, 50% fake)               │
│                                                             │
│  2. MODEL ARCHITECTURE                                      │
│     ├── EfficientNet-B0 (pretrained ImageNet)               │
│     ├── Custom classifier head (1280→512→2)                 │
│     ├── 4,664,446 parameters                                │
│     └── Transfer learning approach                          │
│                                                             │
│  3. TRAINING                                                │
│     ├── Phase 1: Frozen backbone (3 epochs, LR=1e-3)        │
│     ├── Phase 2: Fine-tuning (7 epochs, LR=1e-4)           │
│     ├── Total: 10 epochs                                    │
│     ├── Adam optimizer + Cosine LR scheduler                │
│     ├── Label smoothing + Gradient clipping                 │
│     └── Data augmentation (flip, rotate, color, erase)      │
│                                                             │
│  4. EVALUATION                                              │
│     ├── Test accuracy: 99.935%                              │
│     ├── Precision (fake): 99.97%                            │
│     ├── Recall: 99.90%                                      │
│     ├── F1-Score: 99.93%                                    │
│     ├── ROC-AUC: 0.999999                                   │
│     ├── Confusion matrix generated                          │
│     └── ROC curve generated                                 │
│                                                             │
│  5. EXPLAINABILITY                                          │
│     ├── Grad-CAM implementation                             │
│     ├── Heatmap visualizations                              │
│     └── Shows model attention regions                       │
│                                                             │
│  6. DEPLOYMENT                                              │
│     ├── Streamlit web application                           │
│     ├── Upload image → Get prediction                       │
│     └── Real-time inference                                 │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

The project also has a CLIP linear probe and a robust EfficientNet variant; see `reports/RESULTS.md`.

## 15.2 Key Results Table

```
┌────────────────────┬──────────────────────────────────────┐
│      Aspect        │              Result                  │
├────────────────────┼──────────────────────────────────────┤
│ Model              │ EfficientNet-B0 (Transfer Learning)  │
│ Dataset            │ 140,000 face images                  │
│ Training Time      │ 10 epochs, 65.3 min on GTX 1660 SUPER│
│ Test Accuracy      │ 99.935%                              │
│ Test F1-Score      │ 99.93%                               │
│ Test Recall        │ 99.90%                               │
│ Explainability     │ Grad-CAM heatmaps                    │
│ Deployment         │ Streamlit web app                    │
└────────────────────┴──────────────────────────────────────┘
```

## 15.3 Project Structure (Final)

```
deepfake-detector/
├── src/
│   ├── models/
│   │   └── efficientnet.py    ← Model architecture
│   ├── utils/
│   │   ├── helpers.py         ← Seeds, checkpoints, early stopping
│   │   └── metrics.py         ← Evaluation metrics & plots
│   ├── config.py              ← All hyperparameters
│   ├── dataset.py             ← Data loading & augmentation
│   ├── train.py               ← Training script
│   ├── evaluate.py            ← Evaluation script
│   ├── predict.py             ← Inference script
│   └── gradcam.py             ← Explainability
├── app/
│   └── streamlit_app.py       ← Web application
├── data/processed/            ← Train/Val/Test images
├── saved_models/              ← Trained weights (.pth)
├── experiments/               ← Training curves & history
├── reports/                   ← Confusion matrix, ROC, metrics
├── docs/                      ← This documentation
├── requirements.txt           ← Python dependencies
└── README.md                  ← Project overview
```

## 15.4 Commands Reference

```bash
# Train the model
python src/train.py --model efficientnet --epochs 10

# Resume training
python src/train.py --model efficientnet --epochs 10 --resume

# Evaluate on test set
python src/evaluate.py --model efficientnet

# Predict single image
python src/predict.py --image path/to/face.jpg --model efficientnet

# Predict folder of images
python src/predict.py --folder path/to/images/ --model efficientnet

# Generate Grad-CAM
python src/gradcam.py --image path/to/face.jpg --model efficientnet

# Run web app
streamlit run app/streamlit_app.py
```

---

*End of Technical Deep Dive - Complete project documentation for PPT preparation*
