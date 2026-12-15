import numpy as np

from src.utils.metrics import compute_metrics

FAKE, REAL = 0, 1


def test_metrics_treat_fake_as_positive_class():
    # 4 fakes (3 caught, 1 missed) and 2 reals (both correct)
    labels = np.array([FAKE, FAKE, FAKE, FAKE, REAL, REAL])
    predictions = np.array([FAKE, FAKE, FAKE, REAL, REAL, REAL])
    fake_probabilities = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.1])

    metrics = compute_metrics(labels, predictions, fake_probabilities)

    assert metrics['recall'] == 0.75      # 3 of 4 fakes caught
    assert metrics['precision'] == 1.0    # every "fake" call was right
    assert metrics['roc_auc'] == 1.0      # every fake scored above every real
