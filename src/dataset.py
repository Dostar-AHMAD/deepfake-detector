"""
Dataset and DataLoader for Deepfake Detection.

Handles:
- Loading images from directory structure
- Data augmentation for training
- Proper normalization for pretrained models
- Creating PyTorch DataLoaders
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
from src.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY,
    IMAGENET_MEAN, IMAGENET_STD, AUGMENTATION
)
from src.degradations import RandomDegradation


def get_train_transforms(degrade=False):
    """
    Get training data transforms with augmentation.
    
    Augmentations include:
    - Random resized crop (85-100% of the image)
    - Random horizontal flip
    - Random rotation
    - Color jitter (brightness, contrast, saturation)
    - Normalization (ImageNet stats)
    With degrade=True, half the images are first JPEG-compressed, blurred, noised or downscaled
    (applied to the full 256 px image, as in the robustness test).
    """
    return transforms.Compose(([RandomDegradation()] if degrade else []) + [
        # A full-image crop equals the validation resize, so train and test see faces at the same scale.
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0), ratio=(1.0, 1.0)),
        transforms.RandomHorizontalFlip(p=AUGMENTATION['horizontal_flip_prob']),
        transforms.RandomRotation(degrees=AUGMENTATION['rotation_limit']),
        transforms.ColorJitter(
            brightness=AUGMENTATION['brightness_limit'],
            contrast=AUGMENTATION['contrast_limit'],
            saturation=AUGMENTATION['saturation_limit'],
            hue=AUGMENTATION['hue_limit'],
        ),
        transforms.RandomGrayscale(p=0.05),  # Rare grayscale for robustness
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),  # Random occlusion
    ])


def get_val_transforms():
    """
    Get validation/test data transforms (no augmentation).
    
    Only resize and normalize.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_dataloaders(batch_size=None, num_workers=None, degrade_training=False):
    """
    Create train, validation, and test DataLoaders.
    
    Args:
        batch_size: Override default batch size
        num_workers: Override default num workers
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    bs = batch_size or BATCH_SIZE
    nw = num_workers or NUM_WORKERS
    # Windows starts each worker as a new process; keep them alive between epochs.
    keep_workers = nw > 0

    # Create datasets
    train_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=get_train_transforms(degrade=degrade_training)
    )
    
    val_dataset = datasets.ImageFolder(
        root=str(VAL_DIR),
        transform=get_val_transforms()
    )
    
    test_dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=get_val_transforms()
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        persistent_workers=keep_workers,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        persistent_workers=keep_workers,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        persistent_workers=keep_workers,
    )
    
    # Print dataset info
    print("=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)
    print(f"Training samples:   {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Test samples:       {len(test_dataset):,}")
    print(f"Classes:            {train_dataset.classes}")
    print(f"Class mapping:      {train_dataset.class_to_idx}")
    print(f"Batch size:         {bs}")
    print(f"Train batches:      {len(train_loader)}")
    print(f"Val batches:        {len(val_loader)}")
    print(f"Test batches:       {len(test_loader)}")
    print("=" * 60)
    
    return train_loader, val_loader, test_loader


def get_class_distribution(dataset):
    """Get class distribution of a dataset."""
    targets = [sample[1] for sample in dataset.samples]
    class_counts = {}
    for cls_name, cls_idx in dataset.class_to_idx.items():
        class_counts[cls_name] = targets.count(cls_idx)
    return class_counts


if __name__ == "__main__":
    # Test dataset loading
    print("Testing dataset loading...")
    train_loader, val_loader, test_loader = get_dataloaders()
    
    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Labels: {labels[:10]}")
