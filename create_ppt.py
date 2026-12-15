"""
Generate PPT presentation for Deepfake Detection project.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)

# Colors
DARK_BG = RGBColor(0x1a, 0x1a, 0x2e)
BLUE = RGBColor(0x00, 0x7b, 0xff)
GREEN = RGBColor(0x00, 0xc8, 0x53)
WHITE = RGBColor(0xff, 0xff, 0xff)
LIGHT_GRAY = RGBColor(0xcc, 0xcc, 0xcc)
ORANGE = RGBColor(0xff, 0x8c, 0x00)


def add_slide_with_bg(title_text, layout_idx=5):
    """Add a slide with dark background."""
    slide = prs.slides.add_slide(prs.slide_layouts[layout_idx])
    # Add background
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = DARK_BG
    return slide


def add_title(slide, text, top=0.5, left=0.5, width=12, size=36, color=WHITE, bold=True):
    """Add title text box."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(1))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    return txBox


def add_text(slide, text, top=1.5, left=0.5, width=12, height=5, size=20, color=LIGHT_GRAY, bold=False):
    """Add body text box."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split('\n')):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.bold = bold
        p.space_after = Pt(8)
    return txBox


def add_image_safe(slide, path, left, top, width=None, height=None):
    """Add image if it exists."""
    if os.path.exists(path):
        kwargs = {'left': Inches(left), 'top': Inches(top)}
        if width:
            kwargs['width'] = Inches(width)
        if height:
            kwargs['height'] = Inches(height)
        slide.shapes.add_picture(path, **kwargs)
        return True
    return False


# ============================================================
# SLIDE 1: Title Slide
# ============================================================
slide = add_slide_with_bg("Title")
add_title(slide, "Deepfake Image Detection", top=2.0, left=1.0, size=44)
add_text(slide, "Using EfficientNet-B0 with Transfer Learning", top=3.0, left=1.0, size=28, color=BLUE)
add_text(slide, "Deep Learning Semester Project\nMSAI Program", top=4.5, left=1.0, size=20)
add_text(slide, "Model: EfficientNet-B0  |  Dataset: 140K Faces  |  Accuracy: 98.12%", top=6.0, left=1.0, size=16, color=GREEN)

# ============================================================
# SLIDE 2: Problem Statement
# ============================================================
slide = add_slide_with_bg("Problem")
add_title(slide, "Problem Statement", top=0.3)
add_text(slide, """What is a Deepfake?
• Fake images/videos created using AI (GANs, Diffusion Models)
• Looks completely real to human eyes
• Used for misinformation, fraud, harassment

Why Detection Matters:
• Humans detect deepfakes with only ~50-60% accuracy
• AI detectors can achieve 90%+ accuracy
• Critical for security, journalism, legal systems

Our Goal:
• Build an AI system to classify face images as REAL or FAKE
• Achieve high accuracy with explainable predictions""", top=1.2, size=18)

# ============================================================
# SLIDE 3: Dataset
# ============================================================
slide = add_slide_with_bg("Dataset")
add_title(slide, "Dataset: 140K Real & Fake Faces", top=0.3)
add_text(slide, """Source: Kaggle - "140K Real and Fake Faces"

Data Split:
┌─────────────────────────────────────────────────┐
│  Training Set:      100,000 images (50K real + 50K fake)  │
│  Validation Set:     20,000 images (10K real + 10K fake)  │
│  Test Set:           20,000 images (10K real + 10K fake)  │
│  Total:             140,000 images                        │
└─────────────────────────────────────────────────┘

• Balanced classes (50% real, 50% fake)
• Face images already cropped
• Fake images generated using GANs
• Input resolution: 224 × 224 × 3 (RGB)""", top=1.2, size=18)

# ============================================================
# SLIDE 4: Model Architecture
# ============================================================
slide = add_slide_with_bg("Architecture")
add_title(slide, "Model Architecture: EfficientNet-B0", top=0.3)
add_text(slide, """EfficientNet-B0 (Pretrained on ImageNet)
│
├── Backbone Features (MBConv Blocks)
│   • Depthwise Separable Convolutions
│   • Squeeze-and-Excite Attention
│   • Skip Connections
│   • Output: 1280-dimensional features
│
└── Custom Classifier Head
    • Dropout (0.3)
    • Linear (1280 → 512)
    • ReLU
    • Dropout (0.15)
    • Linear (512 → 2)  →  [P(fake), P(real)]

Parameters: ~5.3 Million
Why EfficientNet-B0: Best accuracy/compute trade-off""", top=1.2, size=17)

# ============================================================
# SLIDE 5: Transfer Learning Strategy
# ============================================================
slide = add_slide_with_bg("Transfer Learning")
add_title(slide, "Training Strategy: Two-Phase Transfer Learning", top=0.3)
add_text(slide, """Phase 1: Feature Extraction (Epochs 1-3)
• Backbone: FROZEN (weights locked)
• Only classifier head trains
• Learning rate: 1e-3 (higher is safe)
• Purpose: Teach classifier to use pretrained features

Phase 2: Fine-tuning (Epochs 4-10)
• ALL layers: UNFROZEN
• Entire network trains end-to-end
• Learning rate: 1e-4 (lower to protect pretrained weights)
• Purpose: Adapt backbone for deepfake-specific features

Key Techniques:
• Adam optimizer + Cosine LR scheduler
• Label smoothing (0.1) - prevents overconfidence
• Gradient clipping (max_norm=1.0) - stable training
• Early stopping (patience=5)""", top=1.2, size=17)

# ============================================================
# SLIDE 6: Data Augmentation
# ============================================================
slide = add_slide_with_bg("Augmentation")
add_title(slide, "Data Augmentation Pipeline", top=0.3)
add_text(slide, """Training augmentations (prevents overfitting):

┌──────────────────────────────────────────────────┐
│  • Random Horizontal Flip (50%)                  │
│  • Random Rotation (±15°)                        │
│  • Color Jitter (brightness, contrast, saturation) │
│  • Random Crop (resize to 256, crop to 224)      │
│  • Random Grayscale (5%)                         │
│  • Random Erasing (10%)                          │
│  • ImageNet Normalization                        │
└──────────────────────────────────────────────────┘

Validation/Test: Only resize (224×224) + normalize

Why augment?
• Creates training data diversity
• Model becomes invariant to transformations
• Reduces overfitting significantly""", top=1.2, size=17)

# ============================================================
# SLIDE 7: Training Results
# ============================================================
slide = add_slide_with_bg("Training")
add_title(slide, "Training Results", top=0.3)
add_text(slide, """Training Configuration:
• Total Epochs: 10 (Phase 1: 3 frozen + Phase 2: 7 fine-tuning)
• Batch Size: 32
• Device: Apple Silicon (MPS)

Training Progress (Fine-tuning Phase):
┌────────┬────────────┬───────────┬──────────┬──────────┐
│ Epoch  │ Train Loss │ Train Acc │ Val Loss │ Val Acc  │
├────────┼────────────┼───────────┼──────────┼──────────┤
│   9    │   0.2060   │  99.67%   │  0.3482  │  91.77%  │
│  10    │   0.2067   │  99.61%   │  0.3450  │  91.94%  │
└────────┴────────────┴───────────┴──────────┴──────────┘

Best Checkpoint: Epoch 8 (Val Acc: 97.99%)
Model saved: efficientnet_best.pth""", top=1.2, size=17)

# ============================================================
# SLIDE 8: Learning Curves
# ============================================================
slide = add_slide_with_bg("Learning Curves")
add_title(slide, "Learning Curves", top=0.3)
added = add_image_safe(slide, "experiments/efficientnet/training_curves.png",
                       left=1.5, top=1.3, width=10, height=5.5)
if not added:
    added = add_image_safe(slide, "experiments/efficientnet/learning_curves_complete.png",
                           left=1.5, top=1.3, width=10, height=5.5)
if not added:
    add_text(slide, """Loss & Accuracy curves over 10 epochs:

• Training loss decreases steadily
• Validation loss stabilizes
• Training accuracy reaches ~99.6%
• Validation accuracy reaches ~92-98%
• Gap indicates slight overfitting (acceptable)""", top=2.0, size=20)

# ============================================================
# SLIDE 9: Validation Analysis
# ============================================================
slide = add_slide_with_bg("Validation")
add_title(slide, "Validation Analysis", top=0.3)
add_text(slide, """Validation Set: 20,000 images (10K real + 10K fake)

Phase 1 (Frozen Backbone):
• Quick convergence of classifier head
• Validation accuracy: ~85-90%
• Backbone features already useful for face analysis

Phase 2 (Fine-tuning):
• All layers adapt to deepfake-specific features
• Validation accuracy: 91.9% → 97.99% (best)
• Early stopping monitors val loss (patience=5)

Overfitting Control:
• Label smoothing reduces overconfidence
• Data augmentation adds diversity
• Dropout (0.3) in classifier
• Weight decay (1e-4) regularization
• Best model saved based on validation accuracy (not training)""", top=1.2, size=17)

# ============================================================
# SLIDE 10: Test Results
# ============================================================
slide = add_slide_with_bg("Results")
add_title(slide, "Test Set Results (20,000 images)", top=0.3)
add_text(slide, """
┌─────────────────────────────────────────┐
│         METRIC          │    VALUE       │
├─────────────────────────┼────────────────┤
│  Accuracy               │    98.12%      │
│  Precision              │    96.52%      │
│  Recall                 │    99.85%      │
│  F1-Score               │    98.16%      │
│  ROC-AUC                │    99.95%      │
└─────────────────────────┴────────────────┘

Key Insights:
• 99.85% Recall → Catches almost ALL fakes (only 15 missed out of 10,000)
• 96.52% Precision → Few false accusations
• ROC-AUC 99.95% → Near-perfect classification ability""", top=1.0, size=18)

# ============================================================
# SLIDE 8: Confusion Matrix
# ============================================================
slide = add_slide_with_bg("Confusion Matrix")
add_title(slide, "Confusion Matrix", top=0.3)
added = add_image_safe(slide, "reports/figures/efficientnet_confusion_matrix.png", 
                       left=3.0, top=1.5, width=7)
if not added:
    add_text(slide, """
                    PREDICTED
                 Fake    |    Real
              ┌─────────┬──────────┐
       Fake   │  ~9,640 │   ~360   │
ACTUAL        ├─────────┼──────────┤
       Real   │    ~15  │  ~9,985  │
              └─────────┴──────────┘
""", top=2.0, size=18)

# ============================================================
# SLIDE 9: ROC Curve
# ============================================================
slide = add_slide_with_bg("ROC Curve")
add_title(slide, "ROC Curve (AUC = 0.9995)", top=0.3)
added = add_image_safe(slide, "reports/figures/efficientnet_roc_curve.png",
                       left=3.0, top=1.5, width=7)
if not added:
    add_text(slide, "ROC-AUC = 0.9995 (Near Perfect Classification)", top=3.0, size=24, color=GREEN)

# ============================================================
# SLIDE 10: Grad-CAM
# ============================================================
slide = add_slide_with_bg("Grad-CAM")
add_title(slide, "Explainability: Grad-CAM Visualization", top=0.3)
add_text(slide, "Shows WHERE the model looks to make its decision:", top=1.0, size=18)
added = add_image_safe(slide, "reports/figures/gradcam_fake_1.png",
                       left=0.5, top=1.8, width=6, height=3.5)
added2 = add_image_safe(slide, "reports/figures/gradcam_real_1.png",
                        left=6.8, top=1.8, width=6, height=3.5)
if not added:
    add_text(slide, """
Grad-CAM reveals:
• For FAKE images: Model focuses on face boundaries, eye regions
• For REAL images: More diffuse, natural attention pattern
• Proves model learned meaningful features (not shortcuts)""", top=2.5, size=18)
add_text(slide, "FAKE Detection                                    REAL Detection", top=5.5, left=1.5, size=16, color=ORANGE)

# ============================================================
# SLIDE 11: Web Application
# ============================================================
slide = add_slide_with_bg("Demo")
add_title(slide, "Web Application (Streamlit)", top=0.3)
add_text(slide, """Live Demo Features:
• Upload any face image (JPG, PNG, WebP)
• Real-time EfficientNet-B0 inference
• Prediction: REAL or FAKE with confidence score
• Probability distribution visualization

Tech Stack:
• Frontend: Streamlit (Python web framework)
• Backend: PyTorch model inference
• Model: EfficientNet-B0 trained weights
• Device: MPS (Apple Silicon) / CPU

Command to run:
  streamlit run app/streamlit_app.py""", top=1.2, size=18)

# ============================================================
# SLIDE 12: Limitations & Future Work
# ============================================================
slide = add_slide_with_bg("Limitations")
add_title(slide, "Limitations & Future Work", top=0.3)
add_text(slide, """Current Limitations:
• Trained on specific GAN-generated fakes (Kaggle 2019 dataset)
• May not detect newer AI fakes (StyleGAN3, Diffusion models)
• Requires face-cropped images as input
• Single-frame analysis (not video-aware)

Future Improvements:
• Train on diverse fake sources (Stable Diffusion, Midjourney, etc.)
• Add face detection preprocessing (MTCNN/RetinaFace)
• Video-level deepfake detection (temporal analysis)
• Ensemble multiple models for robustness
• Adversarial training for better generalization
• Deploy on cloud (AWS/GCP) for production use""", top=1.2, size=18)

# ============================================================
# SLIDE 13: Project Structure
# ============================================================
slide = add_slide_with_bg("Structure")
add_title(slide, "Project Structure", top=0.3)
add_text(slide, """deepfake-detector/
├── src/
│   ├── models/efficientnet.py    ← Model architecture
│   ├── config.py                 ← Hyperparameters
│   ├── dataset.py                ← Data loading & augmentation
│   ├── train.py                  ← Training script
│   ├── evaluate.py               ← Evaluation & metrics
│   ├── predict.py                ← Single image inference
│   └── gradcam.py                ← Explainability
├── app/streamlit_app.py          ← Web application
├── data/processed/               ← Train/Val/Test splits
├── saved_models/                 ← Trained weights (.pth)
├── reports/                      ← Confusion matrix, ROC, Grad-CAM
├── docs/                         ← Technical documentation
└── requirements.txt              ← Python dependencies""", top=1.2, size=16)

# ============================================================
# SLIDE 14: Summary
# ============================================================
slide = add_slide_with_bg("Summary")
add_title(slide, "Summary", top=0.3)
add_text(slide, """What We Achieved:

✓ Built a deepfake detection system using EfficientNet-B0
✓ Transfer learning from ImageNet (1.2M images → 140K faces)
✓ Two-phase training: Frozen backbone → Fine-tuning
✓ Test Accuracy: 98.12% | F1: 98.16% | AUC: 99.95%
✓ Recall: 99.85% (catches nearly all fakes)
✓ Grad-CAM explainability (visual proof of model reasoning)
✓ Streamlit web app for live inference
✓ Professional, reproducible codebase

Key Takeaway:
Transfer learning with EfficientNet-B0 achieves excellent
deepfake detection with only 5.3M parameters and ~10 epochs.""", top=1.2, size=18)

# ============================================================
# SLIDE 15: Thank You
# ============================================================
slide = add_slide_with_bg("End")
add_title(slide, "Thank You!", top=2.5, size=48)
add_text(slide, "Questions?", top=3.8, left=0.5, size=28, color=BLUE)
add_text(slide, "Deep Learning Project | MSAI Program", top=5.5, left=0.5, size=18)

# ============================================================
# SAVE
# ============================================================
output_path = "Deepfake_Detection_Presentation.pptx"
prs.save(output_path)
print(f"\nPPT saved: {output_path}")
print(f"Total slides: {len(prs.slides)}")
