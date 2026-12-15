"""
Frequency analysis: the average Fourier spectrum of real vs fake test faces.

Generators reproduce coarse face structure well but fine pixel-level detail
less faithfully. Comparing real and fake spectra band by band, before and after
a 1 px blur, shows where the two classes differ and how much of that difference
blur erases (blur removes high frequencies).

Usage:
    python src/frequency.py
"""

import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))

from src.config import TEST_DIR, FIGURES_DIR, METRICS_DIR
from src.degradations import gaussian_blur

IMAGES_PER_CLASS = 2000
BLUR_SIGMA = 1.0
BANDS = 6


def average_log_spectrum(images):
    """Mean log-magnitude 2D Fourier spectrum of the images in grayscale, zero frequency in the centre."""
    total, count = None, 0
    for image in images:
        pixels = np.asarray(image.convert('L'), dtype=np.float64)
        spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(pixels - pixels.mean()))))
        total = spectrum if total is None else total + spectrum
        count += 1
    return total / count


def radial_profile(spectrum):
    """Mean spectrum value at each whole-pixel distance from the centre (low to high frequency).

    Includes the corners: diagonal patterns (like a 1 px checkerboard) are the finest detail an image holds.
    """
    height, width = spectrum.shape
    rows, columns = np.indices(spectrum.shape)
    radius = np.hypot(rows - height // 2, columns - width // 2).astype(int)
    return np.bincount(radius.ravel(), spectrum.ravel()) / np.bincount(radius.ravel())


def band_differences(real_profile, fake_profile, bands=BANDS):
    """Mean of (fake - real) in equal-width frequency bands, coarsest first."""
    return [round(float(band.mean()), 4) for band in np.array_split(np.asarray(fake_profile) - real_profile, bands)]


def sample_paths(class_name, count, seed=42):
    paths = sorted((TEST_DIR / class_name).iterdir())
    return random.Random(seed).sample(paths, count)


def load_images(paths, blur_sigma=None):
    for path in paths:
        image = Image.open(path).convert('RGB')
        yield gaussian_blur(blur_sigma, image) if blur_sigma else image


def plot_spectra(spectra, save_path):
    """spectra: {condition: {'real': 2D array, 'fake': 2D array}} for 'clean' and 'blurred'."""
    figure, axes = plt.subplots(2, 4, figsize=(20, 9.5))
    differences = {condition: pair['fake'] - pair['real'] for condition, pair in spectra.items()}
    difference_limit = max(np.abs(difference).max() for difference in differences.values())
    spectrum_limits = (min(s.min() for pair in spectra.values() for s in pair.values()),
                       max(s.max() for pair in spectra.values() for s in pair.values()))
    profile_differences = [radial_profile(pair['fake']) - radial_profile(pair['real']) for pair in spectra.values()]
    profile_limits = (min(d.min() for d in profile_differences) * 1.1, max(0.0, max(d.max() for d in profile_differences)) + 0.02)
    for row, (condition, pair) in enumerate(spectra.items()):
        label = 'clean' if condition == 'clean' else f'blurred (sigma {BLUR_SIGMA:g} px)'
        for column, class_name in enumerate(['real', 'fake']):
            axes[row, column].imshow(pair[class_name], cmap='magma', vmin=spectrum_limits[0], vmax=spectrum_limits[1])
            axes[row, column].set_title(f'Average spectrum: {class_name}, {label}')
        image = axes[row, 2].imshow(differences[condition], cmap='coolwarm', vmin=-difference_limit, vmax=difference_limit)
        axes[row, 2].set_title(f'Fake minus real, {label}')
        figure.colorbar(image, ax=axes[row, 2], fraction=0.046)
        for axis in axes[row, :3]:
            axis.set_xticks([])
            axis.set_yticks([])
        for other_condition, other_pair in spectra.items():
            difference_profile = radial_profile(other_pair['fake']) - radial_profile(other_pair['real'])
            is_this_row = other_condition == condition
            axes[row, 3].plot(difference_profile, color='tab:red' if is_this_row else 'lightgray',
                              linewidth=2 if is_this_row else 1, label=other_condition)
        axes[row, 3].axhline(0, color='black', linewidth=0.8)
        axes[row, 3].set_ylim(*profile_limits)
        axes[row, 3].set_title(f'Fake minus real by frequency, {label}')
        axes[row, 3].set_xlabel('Frequency (coarse shapes → fine detail)')
        axes[row, 3].set_ylabel('Difference in mean log magnitude')
        axes[row, 3].grid(True, alpha=0.3)
        axes[row, 3].legend()
    figure.suptitle(f'Fourier spectra of {IMAGES_PER_CLASS:,} real and {IMAGES_PER_CLASS:,} fake test faces '
                    '(centre = coarse shapes, edges = fine detail)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    paths = {class_name: sample_paths(class_name, IMAGES_PER_CLASS) for class_name in ['real', 'fake']}
    spectra = {
        'clean': {name: average_log_spectrum(load_images(class_paths)) for name, class_paths in paths.items()},
        'blurred': {name: average_log_spectrum(load_images(class_paths, BLUR_SIGMA)) for name, class_paths in paths.items()},
    }
    summary = {
        'images_per_class': IMAGES_PER_CLASS,
        'blur_sigma': BLUR_SIGMA,
        'bands': BANDS,
        'fake_minus_real_by_band': {
            condition: band_differences(radial_profile(pair['real']), radial_profile(pair['fake']))
            for condition, pair in spectra.items()
        },
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / 'frequency.json').write_text(json.dumps(summary, indent=2))
    plot_spectra(spectra, FIGURES_DIR / 'frequency_spectrum.png')
    print(json.dumps(summary, indent=2))
    print(f"Figure saved to: {FIGURES_DIR / 'frequency_spectrum.png'}")


if __name__ == '__main__':
    main()
