import pickle
from functools import partial

import numpy as np
from PIL import Image

from src.degradations import DEGRADATIONS


def test_every_degradation_keeps_size_changes_pixels_and_pickles():
    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))

    for name, (function, levels, _) in DEGRADATIONS.items():
        degrade = pickle.loads(pickle.dumps(partial(function, levels[-1])))  # as sent to worker processes
        degraded = degrade(image)
        assert degraded.size == image.size, name
        assert degraded.mode == 'RGB', name
        assert not np.array_equal(np.asarray(degraded), np.asarray(image)), name
