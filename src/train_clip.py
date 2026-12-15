"""
Train model 2: CLIP ViT-B/32 linear probe.

1. Run the frozen CLIP encoder once over the train and validation images.
   No augmentation: the encoder is never trained, so each image's features are fixed.
2. Train only the linear layer on those features and keep the epoch with the
   best validation accuracy.

Usage:
    python src/train_clip.py
    python src/train_clip.py --epochs 300 --lr 1e-2
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (
    DEVICE, TRAIN_DIR, VAL_DIR, NUM_WORKERS, PIN_MEMORY,
    SAVED_MODELS_DIR, EXPERIMENTS_DIR,
)
from src.dataset import get_val_transforms
from src.models import CLIPLinearProbe
from src.utils.helpers import set_seed, count_parameters, save_checkpoint
from src.utils.metrics import plot_training_history

MODEL_NAME = 'clip'
EXTRACTION_BATCH_SIZE = 128
PROBE_BATCH_SIZE = 1024


@torch.no_grad()
def extract_features(model, image_dir):
    dataset = datasets.ImageFolder(str(image_dir), transform=get_val_transforms())
    loader = DataLoader(dataset, batch_size=EXTRACTION_BATCH_SIZE,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    model.eval()
    features, labels = [], []
    for images, batch_labels in tqdm(loader, desc=f"CLIP features [{image_dir.name}]"):
        features.append(model.extract_features(images.to(DEVICE)))
        labels.append(batch_labels.to(DEVICE))
    return torch.cat(features), torch.cat(labels)


def run_epoch(classifier, features, labels, criterion, optimizer=None):
    """One pass over cached features; trains when an optimizer is given."""
    training = optimizer is not None
    classifier.train(training)
    order = torch.randperm(len(labels), device=labels.device) if training else torch.arange(len(labels), device=labels.device)
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for start in range(0, len(labels), PROBE_BATCH_SIZE):
            batch = order[start:start + PROBE_BATCH_SIZE]
            outputs = classifier(features[batch])
            loss = criterion(outputs, labels[batch])
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(batch)
            correct += (outputs.argmax(1) == labels[batch]).sum().item()
    return total_loss / len(labels), correct / len(labels)


def train_clip_probe(epochs, learning_rate):
    set_seed(42)
    model = CLIPLinearProbe().to(DEVICE)
    count_parameters(model)

    start_time = time.time()
    train_features, train_labels = extract_features(model, TRAIN_DIR)
    val_features, val_labels = extract_features(model, VAL_DIR)
    print(f"Feature extraction: {(time.time() - start_time) / 60:.1f} min "
          f"({len(train_labels):,} train, {len(val_labels):,} val images)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=learning_rate)
    # Features are L2-normalized (length 1), so the layer needs large weights: a high start LR
    # gets there in few steps, the cosine decay then settles it (30 epochs at 1e-3 had not converged).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best = {'val_acc': 0.0}

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model.classifier, train_features, train_labels, criterion, optimizer)
        val_loss, val_acc = run_epoch(model.classifier, val_features, val_labels, criterion)
        scheduler.step()
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:>2}/{epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        if val_acc > best['val_acc']:
            best = {'epoch': epoch, 'val_acc': val_acc, 'val_loss': val_loss,
                    'state': {k: v.clone() for k, v in model.classifier.state_dict().items()}}

    # Save once at the end: the checkpoint holds the full CLIP encoder (~350 MB).
    model.classifier.load_state_dict(best['state'])
    save_checkpoint(model, optimizer, best['epoch'], best['val_acc'], best['val_loss'],
                    SAVED_MODELS_DIR / f"{MODEL_NAME}_best.pth")

    experiment_dir = EXPERIMENTS_DIR / MODEL_NAME
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with open(experiment_dir / "training_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    plot_training_history(history, save_path=str(experiment_dir / "training_curves.png"))

    print(f"\nDone in {(time.time() - start_time) / 60:.1f} min | "
          f"Best Val Acc: {best['val_acc'] * 100:.2f}% (epoch {best['epoch']})")


def main():
    parser = argparse.ArgumentParser(description='Train the CLIP linear probe')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-2)
    args = parser.parse_args()

    print(f"Device : {DEVICE}")
    train_clip_probe(args.epochs, args.lr)


if __name__ == "__main__":
    main()
