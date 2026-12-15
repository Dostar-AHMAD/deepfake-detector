"""
Utility functions for Deepfake Detection project.

Includes:
- Metrics computation
- Visualization helpers
- Model utilities
- Logging helpers
"""

from .helpers import (
    set_seed,
    get_device_info,
    count_parameters,
    save_checkpoint,
    load_checkpoint,
    EarlyStopping,
)
from .metrics import (
    compute_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_history,
)

__all__ = [
    # helpers
    'set_seed',
    'get_device_info',
    'count_parameters',
    'save_checkpoint',
    'load_checkpoint',
    'EarlyStopping',
    # metrics
    'compute_metrics',
    'print_classification_report',
    'plot_confusion_matrix',
    'plot_roc_curve',
    'plot_training_history',
]
