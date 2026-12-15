import json
import pickle
import random

import numpy as np
from PIL import Image

from src.config import DEGRADATION_AUGMENTATION
from src.dataset import get_train_transforms
from src.degradations import RandomDegradation
from src.robustness import update_results_file


def random_rgb_image(size):
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))


def test_random_degradation_always_on_changes_pixels_and_keeps_size():
    image = random_rgb_image(64)
    degraded = RandomDegradation({**DEGRADATION_AUGMENTATION, 'probability': 1.0}, seed=0)(image)
    assert degraded.size == image.size and degraded.mode == 'RGB'
    assert not np.array_equal(np.asarray(degraded), np.asarray(image))


def test_random_degradation_never_on_returns_image_unchanged():
    image = random_rgb_image(64)
    unchanged = RandomDegradation({**DEGRADATION_AUGMENTATION, 'probability': 0.0})(image)
    assert np.array_equal(np.asarray(unchanged), np.asarray(image))


def test_random_degradation_noise_differs_between_images():
    # A fixed noise pattern in training would let the model learn the pattern itself.
    degrade = RandomDegradation({'probability': 1.0, 'noise_std': (0.05, 0.1)}, seed=0)
    image = Image.new('RGB', (32, 32), (128, 128, 128))
    assert not np.array_equal(np.asarray(degrade(image)), np.asarray(degrade(image)))


def test_random_degradation_pickles_for_windows_workers():
    pickle.loads(pickle.dumps(RandomDegradation()))(random_rgb_image(64))


def test_random_degradation_follows_each_workers_seed():
    # Each DataLoader worker gets a pickled copy of the transform and its own seed for the global `random`.
    transform = RandomDegradation({'probability': 1.0, 'blur_sigma': (0.3, 2.0)})
    image = random_rgb_image(64)
    outputs = []
    for worker_seed in (1, 2):
        worker_copy = pickle.loads(pickle.dumps(transform))
        random.seed(worker_seed)
        outputs.append(np.asarray(worker_copy(image)))
    assert not np.array_equal(outputs[0], outputs[1])


def test_robust_train_transform_gives_model_sized_tensor():
    assert get_train_transforms(degrade=True)(random_rgb_image(256)).shape == (3, 224, 224)


def test_update_results_file_keeps_other_models(tmp_path):
    path = tmp_path / 'robustness.json'
    path.write_text(json.dumps({'clip': {'clean': {'accuracy': 0.9}}}))
    merged = update_results_file(path, {'efficientnet_robust': {'clean': {'accuracy': 0.99}}})
    assert set(merged) == {'clip', 'efficientnet_robust'}
    assert json.loads(path.read_text()) == merged
