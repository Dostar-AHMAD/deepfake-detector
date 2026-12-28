"""
Training script for Deepfake Detection models.
Usage:
    python src/train.py --model efficientnet --epochs 10
    python src/train.py --model efficientnet --epochs 10 --resume
"""

import argparse
import time
import json
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE, EARLY_STOPPING_MIN_DELTA,
    FREEZE_BACKBONE_EPOCHS, FINE_TUNE_LR,
    SAVED_MODELS_DIR, EXPERIMENTS_DIR,
    LR_SCHEDULER, LR_STEP_SIZE, LR_GAMMA,
    BATCH_SIZE,
)
from src.dataset import get_dataloaders
from src.models import EfficientNetB0, CLIPLinearProbe
from src.utils.helpers import set_seed, count_parameters, save_checkpoint, EarlyStopping
from src.utils.metrics import plot_training_history


def get_model(model_name, num_classes=2, pretrained=True):
    """Build a model; pretrained=False skips the weight download when a trained checkpoint is loaded next."""
    if model_name in ('efficientnet', 'efficientnet_robust'):
        return EfficientNetB0(num_classes=num_classes, pretrained=pretrained)
    if model_name == 'clip':
        return CLIPLinearProbe(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model: {model_name}. Use 'efficientnet', 'efficientnet_robust' or 'clip'.")


def get_scheduler(optimizer, scheduler_name, num_epochs):
    if scheduler_name == 'cosine':
        return CosineAnnealingLR(optimizer, T_max=max(num_epochs,1), eta_min=1e-6)
    elif scheduler_name == 'step':
        return StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)
    elif scheduler_name == 'plateau':
        return ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    return None


def find_latest_checkpoint(model_name):
    periodic = sorted(
        SAVED_MODELS_DIR.glob(f"{model_name}_epoch_*.pth"),
        key=lambda p: int(p.stem.split('_')[-1])
    )
    if periodic:
        return periodic[-1]
    best = SAVED_MODELS_DIR / f"{model_name}_best.pth"
    if best.exists():
        return best
    return None


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix({
            'loss': f'{running_loss/(batch_idx+1):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    return running_loss / len(train_loader), correct / total


def validate(model, val_loader, criterion, device, epoch):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]  ", leave=False)
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    return running_loss / len(val_loader), correct / total


def train_model(model_name, num_epochs=None, batch_size=None, resume=False):
    epochs = num_epochs or NUM_EPOCHS
    bs     = batch_size or BATCH_SIZE

    print("\n" + "="*70)
    print(f"  TRAINING: {model_name.upper()}")
    print("="*70)

    set_seed(42)

    print("\nLoading data...")
    train_loader, val_loader, _ = get_dataloaders(batch_size=bs, degrade_training=(model_name == 'efficientnet_robust'))

    print(f"\nInitializing model: {model_name}")
    model = get_model(model_name)
    model = model.to(DEVICE)
    count_parameters(model)

    criterion      = nn.CrossEntropyLoss(label_smoothing=0.1)
    is_transfer    = True  # EfficientNet uses transfer learning
    history        = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE,
                                   min_delta=EARLY_STOPPING_MIN_DELTA)
    best_val_acc = 0.0
    start_epoch  = 1

    # ── RESUME ──────────────────────────────────────────────────────────
    if resume:
        ckpt_path = find_latest_checkpoint(model_name)
        if ckpt_path:
            print(f"\n{'='*70}")
            print(f"  RESUMING FROM: {ckpt_path.name}")
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            if is_transfer:
                model.unfreeze_backbone()
            optimizer = optim.Adam(model.parameters(),
                                   lr=FINE_TUNE_LR if is_transfer else LEARNING_RATE,
                                   weight_decay=WEIGHT_DECAY)
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scheduler    = get_scheduler(optimizer, LR_SCHEDULER, epochs)
            start_epoch  = ckpt['epoch'] + 1
            best_val_acc = ckpt.get('val_acc', 0.0)
            hist_path = EXPERIMENTS_DIR / model_name / "training_history.json"
            if hist_path.exists():
                with open(hist_path) as f:
                    history = json.load(f)
            print(f"  Resumed from Epoch : {ckpt['epoch']}")
            print(f"  Best Val Acc       : {best_val_acc*100:.2f}%")
            print(f"  Continuing         : Epoch {start_epoch} -> {epochs}")
            print(f"{'='*70}\n")
        else:
            print("  No checkpoint found - starting fresh")
            resume = False

    # ── FRESH START ──────────────────────────────────────────────────────
    if not resume:
        if is_transfer:
            print("\n--- Phase 1: Backbone FROZEN ---")
            model.freeze_backbone()
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            scheduler = get_scheduler(optimizer, LR_SCHEDULER, FREEZE_BACKBONE_EPOCHS)
        else:
            optimizer = optim.Adam(model.parameters(),
                                   lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            scheduler = get_scheduler(optimizer, LR_SCHEDULER, epochs)

    start_time = time.time()

    # ── TRAINING LOOP ────────────────────────────────────────────────────
    for epoch in range(start_epoch, epochs + 1):

        # Phase 1 -> Phase 2 transition
        if not resume and is_transfer and epoch == FREEZE_BACKBONE_EPOCHS + 1:
            print("\n--- Phase 2: Backbone UNFROZEN (fine-tuning) ---")
            model.unfreeze_backbone()
            optimizer = optim.Adam(model.parameters(),
                                   lr=FINE_TUNE_LR, weight_decay=WEIGHT_DECAY)
            scheduler = get_scheduler(optimizer, LR_SCHEDULER,
                                      epochs - FREEZE_BACKBONE_EPOCHS)
            early_stopping.reset()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, epoch)

        val_loss, val_acc = validate(
            model, val_loader, criterion, DEVICE, epoch)

        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:>2}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.2e}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_acc, val_loss,
                            SAVED_MODELS_DIR / f"{model_name}_best.pth")

        if epoch % 2 == 0:
            save_checkpoint(model, optimizer, epoch, val_acc, val_loss,
                            SAVED_MODELS_DIR / f"{model_name}_epoch_{epoch}.pth")

        # Save history after every epoch
        hist_path = EXPERIMENTS_DIR / model_name / "training_history.json"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(hist_path, 'w') as f:
            json.dump(history, f, indent=2)

        early_stopping(val_loss)
        if early_stopping.should_stop:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed/60:.1f} min | Best Val Acc: {best_val_acc*100:.2f}%")

    plot_path = EXPERIMENTS_DIR / model_name / "training_curves.png"
    plot_training_history(history, save_path=str(plot_path))

    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='efficientnet',
                        choices=['efficientnet', 'efficientnet_robust'])
    parser.add_argument('--epochs',     type=int,  default=None)
    parser.add_argument('--batch_size', type=int,  default=None)
    parser.add_argument('--resume',     action='store_true')
    args = parser.parse_args()

    print(f"Device : {DEVICE}")
    print(f"Model  : {args.model}")
    print(f"Resume : {args.resume}")

    train_model(args.model, num_epochs=args.epochs,
                batch_size=args.batch_size, resume=args.resume)


if __name__ == "__main__":
    main()
