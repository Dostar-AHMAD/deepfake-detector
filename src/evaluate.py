"""
Evaluation script for Deepfake Detection models.

Evaluates trained models on the test set and generates:
- Classification metrics (accuracy, precision, recall, F1, AUC)
- Confusion matrix
- ROC curve
- Per-class analysis

Usage:
    python src/evaluate.py --model efficientnet
    python src/evaluate.py --model clip
    python src/evaluate.py --model all            # both models + comparison table
    python src/evaluate.py --model efficientnet --checkpoint saved_models/efficientnet_best.pth
"""

import argparse
import json
import time
import csv

import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import DEVICE, SAVED_MODELS_DIR, REPORTS_DIR, BATCH_SIZE, IMAGE_SIZE, CLASS_NAMES, MODEL_DISPLAY_NAMES
from src.dataset import get_dataloaders
from src.train import get_model
from src.utils.helpers import load_checkpoint, count_parameters
from src.utils.metrics import (
    compute_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_roc_curve,
)


def evaluate_model(model, test_loader, device):
    """
    Evaluate model on test set.
    
    Args:
        model: Trained PyTorch model
        test_loader: Test DataLoader
        device: Device to use
    
    Returns:
        Dictionary with predictions and metrics
    """
    model.eval()
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    print("Running evaluation on test set...")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities[:, 0].cpu().numpy())  # Prob of index 0 = "fake", the positive class
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Compute metrics
    metrics = compute_metrics(all_labels, all_predictions, all_probabilities)
    
    return {
        'labels': all_labels,
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'metrics': metrics,
    }


def write_predictions_csv(path, image_paths, labels, fake_probabilities):
    """One row per test image, in test-set order; the notebook builds its error gallery from these."""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'label', 'fake_probability'])
        for image_path, label, fake_probability in zip(image_paths, labels, fake_probabilities):
            writer.writerow([image_path, CLASS_NAMES[label], f"{fake_probability:.6f}"])


def measure_latency_ms(model, device, runs=50):
    """Average time to classify one image (batch of 1), excluding image loading."""
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(10):  # warm-up: first calls include one-time GPU setup
            model(image)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(image)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


def run_evaluation(model_name, checkpoint_path=None):
    """
    Run full evaluation pipeline.
    
    Args:
        model_name: Name of the model
        checkpoint_path: Path to model checkpoint
    """
    print("\n" + "=" * 70)
    print(f"EVALUATING: {model_name.upper()}")
    print("=" * 70)
    
    # Load data
    _, _, test_loader = get_dataloaders()
    
    # Load model
    model = get_model(model_name)
    model = model.to(DEVICE)
    
    # Load checkpoint
    if checkpoint_path is None:
        checkpoint_path = SAVED_MODELS_DIR / f"{model_name}_best.pth"
    
    if not Path(checkpoint_path).exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        print("Please train the model first: python src/train.py --model", model_name)
        return None
    
    load_checkpoint(model, checkpoint_path, device=DEVICE)
    
    # Evaluate
    results = evaluate_model(model, test_loader, DEVICE)
    
    # Print results
    print("\n" + "-" * 50)
    print("TEST SET RESULTS")
    print("-" * 50)
    for metric, value in results['metrics'].items():
        print(f"  {metric:>12}: {value:.4f}")
    
    # Classification report
    print_classification_report(results['labels'], results['predictions'], class_names=['fake', 'real'])

    # Model size and speed (trained params = weights learned for this task)
    total_params, trained_params = count_parameters(model)
    results['metrics'].update({
        'total_params': total_params,
        'trained_params': trained_params,
        'latency_ms': measure_latency_ms(model, DEVICE),
    })
    print(f"  Latency: {results['metrics']['latency_ms']:.1f} ms per image on {DEVICE}")

    # Save plots
    reports_dir = REPORTS_DIR / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Confusion matrix
    plot_confusion_matrix(
        results['labels'],
        results['predictions'],
        save_path=str(reports_dir / f"{model_name}_confusion_matrix.png"),
        title=f'{MODEL_DISPLAY_NAMES[model_name]} - Confusion Matrix'
    )
    
    # ROC curve
    plot_roc_curve(
        results['labels'],
        results['probabilities'],
        save_path=str(reports_dir / f"{model_name}_roc_curve.png"),
        title=f'{MODEL_DISPLAY_NAMES[model_name]} - ROC Curve'
    )
    
    # Save metrics to JSON
    metrics_dir = REPORTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_path = metrics_dir / f"{model_name}_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(results['metrics'], f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    predictions_path = metrics_dir / f"{model_name}_predictions.csv"
    image_paths = [Path(path).relative_to(Path(test_loader.dataset.root).parent.parent.parent).as_posix()
                   for path, _ in test_loader.dataset.samples]
    write_predictions_csv(predictions_path, image_paths, results['labels'], results['probabilities'])
    print(f"Per-image predictions saved to: {predictions_path}")
    
    return results


def compare_models():
    """Compare all trained models."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    models = list(MODEL_DISPLAY_NAMES)
    results = {}
    
    for model_name in models:
        checkpoint = SAVED_MODELS_DIR / f"{model_name}_best.pth"
        if checkpoint.exists():
            result = run_evaluation(model_name)
            if result:
                results[model_name] = result['metrics']
    
    if results:
        print("\n" + "=" * 70)
        print("COMPARISON SUMMARY")
        print("=" * 70)
        print(f"{'Model':<15} {'Accuracy':<12} {'F1-Score':<12} {'ROC-AUC':<12}")
        print("-" * 51)
        for model_name, metrics in results.items():
            print(f"{model_name:<15} "
                  f"{metrics['accuracy']:<12.4f} "
                  f"{metrics['f1_score']:<12.4f} "
                  f"{metrics.get('roc_auc', 0):<12.4f}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Deepfake Detection Models')
    parser.add_argument('--model', type=str, default='efficientnet',
                        choices=list(MODEL_DISPLAY_NAMES) + ['all'],
                        help='Model to evaluate')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')

    args = parser.parse_args()

    if args.model == 'all':
        compare_models()
    else:
        run_evaluation(args.model, args.checkpoint)


if __name__ == "__main__":
    main()
