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
NUM_CHANNELS = 3  # RGB images

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Class names (ImageFolder uses alphabetical order: fake=0, real=1)
CLASS_NAMES = ['fake', 'real']
NUM_CLASSES = 2

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Model name -> name shown in figures, the app, the notebook and the slides
MODEL_DISPLAY_NAMES = {
    'efficientnet': 'EfficientNet-B0',
    'efficientnet_robust': 'EfficientNet-B0 (robust)',
    'clip': 'CLIP linear probe',
}

# Available models
AVAILABLE_MODELS = ['efficientnet_b0']

# Model-specific settings
MODEL_CONFIG = {
    'efficientnet_b0': {
        'name': 'EfficientNet-B0',
        'pretrained': True,
        'num_features': 1280,  # EfficientNet-B0 output features
    },
}

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

# Training hyperparameters
BATCH_SIZE = 32         # MPS (Apple Silicon) handles 32 well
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
UNFREEZE_LAYERS = 30        # Layers to unfreeze in phase 2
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
NUM_WORKERS = 4           # Parallel data loading (4 is optimal for MacBook)
PIN_MEMORY = DEVICE.type == 'cuda'  # Faster CPU-to-GPU copies; only CUDA supports it

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

# Logging
LOG_INTERVAL = 10  # Log every N batches
SAVE_CHECKPOINT_EVERY = 1  # Save checkpoint every N epochs

# Tensorboard
USE_TENSORBOARD = True
TENSORBOARD_LOG_DIR = EXPERIMENTS_DIR / "tensorboard"

# =============================================================================
# INFERENCE CONFIGURATION
# =============================================================================

# Prediction threshold
PREDICTION_THRESHOLD = 0.5  # Probability threshold for "fake" classification

# Grad-CAM settings
GRADCAM_TARGET_LAYER = {
    'efficientnet_b0': 'features.8',  # Last MBConv block
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        RAW_DATA_DIR / "real",
        RAW_DATA_DIR / "fake",
        TRAIN_DIR / "real",
        TRAIN_DIR / "fake",
        VAL_DIR / "real",
        VAL_DIR / "fake",
        TEST_DIR / "real",
        TEST_DIR / "fake",
        SAVED_MODELS_DIR,
        EXPERIMENTS_DIR / "efficientnet_b0",
        FIGURES_DIR,
        METRICS_DIR,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        
    print(f"✓ All directories created/verified")

def print_config():
    """Print current configuration."""
    print("=" * 60)
    print("DEEPFAKE DETECTOR CONFIGURATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Data Split: {TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%}")
    print("=" * 60)

if __name__ == "__main__":
    create_directories()
    print_config()
