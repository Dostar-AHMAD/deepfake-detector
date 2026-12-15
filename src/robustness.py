"""
Robustness test: how each model's accuracy holds up when test images are
degraded the way social media and messaging apps degrade them
(JPEG compression, blur, noise, downscaling).

Runs on the full test split for every degradation level.

Usage:
    python src/robustness.py                                # all three models
    python src/robustness.py --models efficientnet_robust   # one model; other models' results are kept
"""

import argparse
import json
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (DEVICE, TEST_DIR, SAVED_MODELS_DIR, FIGURES_DIR, METRICS_DIR, NUM_WORKERS, PIN_MEMORY,
                        MODEL_COLORS, MODEL_DISPLAY_NAMES)
from src.dataset import get_val_transforms
from src.degradations import DEGRADATIONS
from src.train import get_model
from src.utils.helpers import load_checkpoint
from src.utils.metrics import compute_metrics

EVAL_BATCH_SIZE = 128


@torch.no_grad()
def evaluate_on(model, degrade=None):
    steps = [transforms.Lambda(degrade)] if degrade else []
    dataset = datasets.ImageFolder(str(TEST_DIR), transform=transforms.Compose(steps + [get_val_transforms()]))
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    labels, predictions, fake_probabilities = [], [], []
    for images, batch_labels in tqdm(loader, leave=False):
        probabilities = torch.softmax(model(images.to(DEVICE)), dim=1)
        labels.append(batch_labels.numpy())
        predictions.append(probabilities.argmax(1).cpu().numpy())
        fake_probabilities.append(probabilities[:, 0].cpu().numpy())  # index 0 = fake
    return compute_metrics(np.concatenate(labels), np.concatenate(predictions), np.concatenate(fake_probabilities))


def run_robustness(model_names):
    results = {}
    for model_name in model_names:
        model = get_model(model_name).to(DEVICE)
        load_checkpoint(model, SAVED_MODELS_DIR / f"{model_name}_best.pth", device=DEVICE)
        model.eval()

        clean = evaluate_on(model)
        results[model_name] = {'clean': clean}
        print(f"\n{model_name}: clean accuracy {clean['accuracy']:.4f}")
        for name, (function, levels, _) in DEGRADATIONS.items():
            results[model_name][name] = []
            for level in levels:
                metrics = evaluate_on(model, partial(function, level))
                results[model_name][name].append({'level': level, **metrics})
                print(f"  {name:<9} {level:<5} accuracy {metrics['accuracy']:.4f} | "
                      f"fakes caught {metrics['recall']:.4f} | ROC-AUC {metrics['roc_auc']:.4f}")
        del model
        torch.cuda.empty_cache()
    return results


def plot_robustness(results, save_path):
    fig, axes = plt.subplots(1, len(DEGRADATIONS), figsize=(5 * len(DEGRADATIONS), 4.5), sharey=True)
    for axis, (name, (_, levels, x_label)) in zip(axes, DEGRADATIONS.items()):
        for model_name in [name for name in MODEL_DISPLAY_NAMES if name in results]:
            model_results = results[model_name]
            accuracies = [model_results['clean']['accuracy']] + [r['accuracy'] for r in model_results[name]]
            axis.plot(range(len(accuracies)), accuracies, marker='o', color=MODEL_COLORS[model_name],
                      label=MODEL_DISPLAY_NAMES[model_name])
        axis.set_xticks(range(len(levels) + 1), ['none'] + [str(level) for level in levels])
        axis.set_xlabel(x_label)
        axis.set_title(name.upper())
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel('Test accuracy')
    axes[0].axhline(0.5, color='gray', linestyle='--', linewidth=1, label='coin flip')
    axes[0].legend()
    plt.suptitle('Robustness to image degradation (20,000 test images)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Robustness figure saved to: {save_path}")


def update_results_file(path, new_results):
    """Merge new results into the JSON file by model name, so testing one model keeps the others."""
    merged = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    merged.update(new_results)
    Path(path).write_text(json.dumps(merged, indent=2))
    return merged


def main():
    parser = argparse.ArgumentParser(description='Robustness test on degraded test images')
    parser.add_argument('--models', nargs='+', default=list(MODEL_DISPLAY_NAMES), choices=list(MODEL_DISPLAY_NAMES))
    args = parser.parse_args()

    results = run_robustness(args.models)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    all_results = update_results_file(METRICS_DIR / "robustness.json", results)
    plot_robustness(all_results, FIGURES_DIR / "robustness.png")


if __name__ == "__main__":
    main()
