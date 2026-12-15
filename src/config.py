"""
Configuration file for Deepfake Image Detector

This file contains all configurable parameters for the project.
Modify these values to experiment with different settings.
"""

import os
from pathlib import Path

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

TRAIN_DIR = PROCESSED_DATA_DIR / "train"
VAL_DIR = PROCESSED_DATA_DIR / "val"
TEST_DIR = PROCESSED_DATA_DIR / "test"

# Model paths
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Reports paths
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# Image settings
IMAGE_SIZE = 224  # Input size for models (224x224)

# Class names (ImageFolder uses alphabetical order: fake=0, real=1)
CLASS_NAMES = ['fake', 'real']

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Model name -> name shown in figures, the app, the notebook and the slides
MODEL_DISPLAY_NAMES = {
    'efficientnet': 'EfficientNet-B0',
    'efficientnet_robust': 'EfficientNet-B0 (robust)',
    'clip': 'CLIP linear probe',
}
# One colour per model in every figure, slide and chart
MODEL_COLORS = {'efficientnet': '#1F77B4', 'efficientnet_robust': '#FF7F0E', 'clip': '#2CA02C'}

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

# Training hyperparameters
BATCH_SIZE = 32         # Fits a 6 GB GPU; kept from the first run for comparable results
NUM_EPOCHS = 20         # Max epochs (early stopping will cut short)
LEARNING_RATE = 1e-3    # Phase 1: Higher LR for frozen backbone
WEIGHT_DECAY = 1e-4     # L2 regularization to prevent overfitting

# Learning rate scheduler
LR_SCHEDULER = 'cosine'  # CosineAnnealingLR - best for transfer learning
LR_STEP_SIZE = 5         # For StepLR (not used with cosine)
LR_GAMMA = 0.1           # For StepLR (not used with cosine)

# Early stopping
EARLY_STOPPING_PATIENCE = 5    # Stop if no improvement for 5 epochs
EARLY_STOPPING_MIN_DELTA = 0.001  # Minimum improvement to count

# Fine-tuning settings (for transfer learning)
FREEZE_BACKBONE_EPOCHS = 3  # Phase 1: 3 epochs with frozen backbone
FINE_TUNE_LR = 1e-4         # Phase 2: Lower LR for fine-tuning full model

# =============================================================================
# DATA AUGMENTATION CONFIGURATION
# =============================================================================

# Augmentation parameters
AUGMENTATION = {
    'horizontal_flip_prob': 0.5,
    'rotation_limit': 15,
    'brightness_limit': 0.2,
    'contrast_limit': 0.2,
    'saturation_limit': 0.2,
    'hue_limit': 0.1,
}

# Robust model only: damage half the training images the way the robustness test does,
# with ranges that cover the test levels (src/degradations.py).
DEGRADATION_AUGMENTATION = {
    'probability': 0.5,
    'jpeg_quality': (30, 95),
    'blur_sigma': (0.3, 2.0),
    'noise_std': (0.01, 0.1),
    'downscale_factor': (0.25, 0.9),
}

# ImageNet normalization (for pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# =============================================================================
# HARDWARE CONFIGURATION
# =============================================================================

# Device settings
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 
                      'mps' if torch.backends.mps.is_available() else 'cpu')

# DataLoader settings
NUM_WORKERS = 4           # Parallel image loading processes
PIN_MEMORY = DEVICE.type == 'cuda'  # Faster CPU-to-GPU copies; only CUDA supports it

# =============================================================================
# INFERENCE CONFIGURATION
# =============================================================================

# Prediction threshold
PREDICTION_THRESHOLD = 0.5  # Probability threshold for "fake" classification
