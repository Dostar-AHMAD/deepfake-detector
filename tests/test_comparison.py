from src.comparison import comparison_rows, count_mistakes, worst_robustness

RESULTS = {
    'efficientnet': {
        'metrics': {'accuracy': 0.99935, 'recall': 0.999, 'precision': 0.9997, 'f1_score': 0.99935, 'roc_auc': 0.999999,
                    'total_params': 4664446, 'trained_params': 4664446},
        'benchmark': {'training_minutes': 65.3, 'training_energy_kwh': 0.136, 'weights_mb': 18.7,
                      'gpu_peak_memory_mb': 900.0, 'gpu_latency_ms': 5.8, 'gpu_throughput_images_per_s': 1200.0,
                      'cpu_latency_ms': 30.0},
        'mistakes': 13,
        'worst_robustness': ('blur', 2.0, 0.5),
    },
}


def test_comparison_rows_format_values_for_each_model():
    rows = {row['Measure']: row for row in comparison_rows(RESULTS)}
    assert rows['Accuracy']['EfficientNet-B0'] == '99.94%'
    assert rows['Mistakes on the test set']['EfficientNet-B0'] == '13'
    assert rows['Trained weights']['EfficientNet-B0'] == '4,664,446'
    assert rows['Training time']['EfficientNet-B0'] == '65.3 min'
    assert rows['Worst case under damage']['EfficientNet-B0'] == '50.0% (blur 2.0)'
    assert all(row['What it means'] for row in rows.values())


def test_missing_benchmark_shows_dash():
    results = {'efficientnet': {**RESULTS['efficientnet'], 'benchmark': None}}
    rows = {row['Measure']: row for row in comparison_rows(results)}
    assert rows['Training time']['EfficientNet-B0'] == '–'


def test_count_mistakes_compares_label_with_half_threshold():
    rows = [('fake', 0.9), ('fake', 0.4), ('real', 0.6), ('real', 0.1)]
    assert count_mistakes(rows) == 2


def test_worst_robustness_finds_lowest_accuracy():
    model_results = {'clean': {'accuracy': 0.99},
                     'jpeg': [{'level': 90, 'accuracy': 0.98}],
                     'blur': [{'level': 1.0, 'accuracy': 0.55}, {'level': 2.0, 'accuracy': 0.5}]}
    assert worst_robustness(model_results) == ('blur', 2.0, 0.5)
