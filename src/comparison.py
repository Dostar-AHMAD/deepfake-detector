"""
The side-by-side model comparison, built once from the result files and shown
by the app, the notebook and the slides, so every place prints the same numbers.
"""

import csv
import json

from src.config import METRICS_DIR, MODEL_DISPLAY_NAMES, PREDICTION_THRESHOLD

DASH = '–'


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def count_mistakes(rows):
    """rows: (true label, fake probability) pairs; a mistake is a wrong side of the 0.5 threshold."""
    return sum((fake_probability >= PREDICTION_THRESHOLD) != (label == 'fake') for label, fake_probability in rows)


def worst_robustness(model_results):
    """(degradation, level, accuracy) with the lowest accuracy over every degradation level."""
    cases = [(name, entry['level'], entry['accuracy'])
             for name, entries in model_results.items() if name != 'clean' for entry in entries]
    return min(cases, key=lambda case: case[2])


def load_results(model_names=tuple(MODEL_DISPLAY_NAMES)):
    """{model: {'metrics', 'benchmark', 'mistakes', 'worst_robustness'}} for models whose test metrics exist."""
    benchmark = read_json(METRICS_DIR / 'benchmark.json') or {}
    robustness = read_json(METRICS_DIR / 'robustness.json') or {}
    results = {}
    for name in model_names:
        metrics = read_json(METRICS_DIR / f'{name}_metrics.json')
        if metrics is None:
            continue
        predictions_path = METRICS_DIR / f'{name}_predictions.csv'
        mistakes = None
        if predictions_path.exists():
            with predictions_path.open() as f:
                mistakes = count_mistakes((row['label'], float(row['fake_probability'])) for row in csv.DictReader(f))
        results[name] = {
            'metrics': metrics,
            'benchmark': benchmark.get(name),
            'mistakes': mistakes,
            'worst_robustness': worst_robustness(robustness[name]) if name in robustness else None,
        }
    return results


def percent(value):
    return f'{value * 100:.2f}%'


def format_worst(case):
    name, level, accuracy = case
    return f'{accuracy * 100:.1f}% ({name} {level})'


# (measure, where the value is, how to show it, what it means)
ROWS = [
    ('Accuracy', ('metrics', 'accuracy'), percent, 'Share of all test images classified correctly'),
    ('Fakes caught (recall)', ('metrics', 'recall'), percent, 'Share of fake faces the model flags as fake'),
    ('Precision (fake)', ('metrics', 'precision'), percent, 'When it says "fake", how often it is right'),
    ('F1 score', ('metrics', 'f1_score'), percent, 'One number balancing precision and recall'),
    ('ROC-AUC', ('metrics', 'roc_auc'), lambda value: f'{value:.4f}', '1.0 = every fake scores above every real face'),
    ('Mistakes on the test set', ('mistakes',), lambda value: f'{value:,}', 'Wrong answers out of 20,000 test images'),
    ('Worst case under damage', ('worst_robustness',), format_worst,
     'Lowest accuracy over all JPEG, blur, noise and downscale levels'),
    ('Trained weights', ('metrics', 'trained_params'), lambda value: f'{value:,}', 'Numbers learned for this task'),
    ('Total weights', ('metrics', 'total_params'), lambda value: f'{value:,}', 'All numbers the model uses to answer'),
    ('Training time', ('benchmark', 'training_minutes'), lambda value: f'{value:.1f} min',
     'Wall-clock training time on a GTX 1660 SUPER'),
    ('Training energy', ('benchmark', 'training_energy_kwh'), lambda value: f'{value:.3f} kWh',
     'Upper bound: training time x 125 W GPU board power'),
    ('Weights file', ('benchmark', 'weights_mb'), lambda value: f'{value:.1f} MB', 'Size of all weights, 32-bit floats'),
    ('GPU memory', ('benchmark', 'gpu_peak_memory_mb'), lambda value: f'{value:,.0f} MB',
     'Peak GPU memory for a batch of 128 images'),
    ('GPU time per image', ('benchmark', 'gpu_latency_ms'), lambda value: f'{value:.1f} ms', 'One image at a time'),
    ('GPU throughput', ('benchmark', 'gpu_throughput_images_per_s'), lambda value: f'{value:,.0f} images/s',
     'Batches of 128 images'),
    ('CPU time per image', ('benchmark', 'cpu_latency_ms'), lambda value: f'{value:.0f} ms',
     'Serving without a GPU'),
]


def comparison_rows(results):
    """One dict per measure: 'Measure', one column per model display name, 'What it means'."""
    rows = []
    for measure, location, show, meaning in ROWS:
        row = {'Measure': measure}
        for name, model_results in results.items():
            value = model_results
            for key in location:
                value = value.get(key) if isinstance(value, dict) else None
            row[MODEL_DISPLAY_NAMES[name]] = DASH if value is None else show(value)
        row['What it means'] = meaning
        rows.append(row)
    return rows
