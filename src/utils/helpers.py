"""
Helper utilities for the Deepfake Detection project.
"""

import os
import random
import torch
import numpy as np
from pathlib import Path


def set_seed(seed=42):
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)   # Fix: add MPS seed
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to: {seed}")


def get_device_info():
    """Get and print device information."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        device_name = torch.cuda.get_device_name(0)
        memory = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"Using GPU: {device_name} ({memory:.1f} GB)")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple Silicon (MPS)")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def count_parameters(model):
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Non-trainable parameters: {total - trainable:,}")
    
    return total, trainable


def save_checkpoint(model, optimizer, epoch, val_acc, val_loss, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch number
        val_acc: Validation accuracy
        val_loss: Validation loss
        filepath: Path to save checkpoint
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'val_loss': val_loss,
    }
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath} (Epoch {epoch}, Val Acc: {val_acc:.4f})")


def load_checkpoint(model, filepath, optimizer=None, device='cpu'):
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model
        filepath: Path to checkpoint
        optimizer: Optimizer (optional)
        device: Device to load to
    
    Returns:
        Dictionary with checkpoint info
    """
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded: {filepath}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val Acc: {checkpoint.get('val_acc', 'N/A')}")
    
    return checkpoint


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Stops training when validation loss doesn't improve for `patience` epochs.
    """
    
    def __init__(self, patience=5, min_delta=0.001, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"  EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
    
    def reset(self):
        """Reset early stopping counter."""
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
