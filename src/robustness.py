"""
Robustness test: how each model's accuracy holds up when test images are
degraded the way social media and messaging apps degrade them
(JPEG compression, blur, noise, downscaling).

Runs on the full test split for every degradation level.

Usage:
    python src/robustness.py                         # both models
    python src/robustness.py --models efficientnet
"""

import argparse
import io
import json
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import DEVICE, TEST_DIR, SAVED_MODELS_DIR, FIGURES_DIR, METRICS_DIR, NUM_WORKERS, PIN_MEMORY
from src.dataset import get_val_transforms
from src.train import get_model
from src.utils.helpers import load_checkpoint
from src.utils.metrics import compute_metrics

EVAL_BATCH_SIZE = 128


# Level comes first so partial(function, level) is a one-argument transform
# that Windows data-loading worker processes can pickle.
def jpeg_compress(quality, image):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')


def gaussian_blur(sigma, image):
    return image.filter(ImageFilter.GaussianBlur(sigma))


def gaussian_noise(std, image):
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    # Fixed seed: the same noise pattern for every image keeps runs reproducible and fair to both classes.
    noisy = pixels + np.random.default_rng(0).normal(0.0, std, pixels.shape)
    return Image.fromarray((np.clip(noisy, 0.0, 1.0) * 255).astype(np.uint8))


def downscale(factor, image):
    width, height = image.size
    small = image.resize((round(width * factor), round(height * factor)), Image.BILINEAR)
    return small.resize((width, height), Image.BILINEAR)


# name -> (function, levels, x-axis label)
DEGRADATIONS = {
    'jpeg': (jpeg_compress, [90, 70, 50, 30], 'JPEG quality'),
    'blur': (gaussian_blur, [0.5, 1.0, 1.5, 2.0], 'Blur sigma (pixels)'),
    'noise': (gaussian_noise, [0.02, 0.05, 0.1], 'Noise std (0-1 scale)'),
    'downscale': (downscale, [0.75, 0.5, 0.25], 'Downscale factor'),
}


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
        for model_name, model_results in results.items():
            accuracies = [model_results['clean']['accuracy']] + [r['accuracy'] for r in model_results[name]]
            axis.plot(range(len(accuracies)), accuracies, marker='o', label=model_name)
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


def main():
    parser = argparse.ArgumentParser(description='Robustness test on degraded test images')
    parser.add_argument('--models', nargs='+', default=['efficientnet', 'clip'],
                        choices=['efficientnet', 'clip'])
    args = parser.parse_args()

    results = run_robustness(args.models)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "robustness.json", 'w') as f:
        json.dump(results, f, indent=2)
    plot_robustness(results, FIGURES_DIR / "robustness.png")


if __name__ == "__main__":
    main()
