"""
Image degradations shared by the robustness test (fixed levels) and the robust
model's training (random levels): JPEG compression, blur, noise, downscaling.
"""

import io
import random

import numpy as np
from PIL import Image, ImageFilter

from src.config import DEGRADATION_AUGMENTATION


# Level comes first so partial(function, level) is a one-argument transform
# that Windows data-loading worker processes can pickle.
def jpeg_compress(quality, image):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')


def gaussian_blur(sigma, image):
    return image.filter(ImageFilter.GaussianBlur(sigma))


def gaussian_noise(std, image, seed=0):
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    # Default seed 0: the test uses one noise pattern for every image, so runs are reproducible and fair to both classes.
    noisy = pixels + np.random.default_rng(seed).normal(0.0, std, pixels.shape)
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


class RandomDegradation:
    """Training transform: with the configured probability, apply one random degradation at a random level."""

    def __init__(self, settings=DEGRADATION_AUGMENTATION, seed=None):
        self.settings = settings
        # Unseeded, draw from the global `random`: DataLoader seeds it per worker, whereas a private
        # Random would be copied into every worker in the same state and repeat the same draws.
        self.rng = random.Random(seed) if seed is not None else None

    def __call__(self, image):
        rng = self.rng or random
        if rng.random() >= self.settings['probability']:
            return image
        kinds = [kind for kind in ('jpeg_quality', 'blur_sigma', 'noise_std', 'downscale_factor') if kind in self.settings]
        kind = rng.choice(kinds)
        low, high = self.settings[kind]
        if kind == 'jpeg_quality':
            return jpeg_compress(rng.randint(low, high), image)
        level = rng.uniform(low, high)
        if kind == 'blur_sigma':
            return gaussian_blur(level, image)
        if kind == 'noise_std':
            return gaussian_noise(level, image, seed=rng.getrandbits(32))
        return downscale(level, image)
