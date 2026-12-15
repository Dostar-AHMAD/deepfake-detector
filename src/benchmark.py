"""
Serving and training cost of each model: size, GPU memory, speed on GPU and
CPU, training time and an upper bound on training energy.

Inputs are random tensors, so image loading and resizing are excluded (as in
the latency reported by evaluate.py). Run it with the GPU otherwise idle.

Usage:
    python src/benchmark.py
"""

import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.config import EXPERIMENTS_DIR, IMAGE_SIZE, METRICS_DIR, MODEL_DISPLAY_NAMES, SAVED_MODELS_DIR
from src.train import get_model
from src.utils.helpers import count_parameters, load_checkpoint

GPU_BOARD_POWER_WATTS = 125  # GTX 1660 SUPER power limit (nvidia-smi); real draw is lower, so energy is an upper bound
THROUGHPUT_BATCH_SIZE = 128


def parse_training_minutes(log_path):
    """Minutes from the last 'Done in X min' line the training scripts print, or None."""
    if not Path(log_path).exists():
        return None
    matches = re.findall(r'Done in ([\d.]+) min', Path(log_path).read_text(encoding='utf-8', errors='ignore'))
    return float(matches[-1]) if matches else None


def training_energy_kwh(minutes, watts=GPU_BOARD_POWER_WATTS):
    return minutes / 60 * watts / 1000


@torch.no_grad()
def seconds_per_call(model, inputs, runs, warmup):
    for _ in range(warmup):
        model(inputs)
    if inputs.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(inputs)
    if inputs.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs


def benchmark_model(model_name):
    model = get_model(model_name)
    load_checkpoint(model, SAVED_MODELS_DIR / f'{model_name}_best.pth', device='cpu')
    model.eval()
    total_params, trained_params = count_parameters(model)
    weight_bytes = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))

    cpu_latency = seconds_per_call(model, torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE), runs=20, warmup=3)

    gpu = torch.device('cuda')
    model.to(gpu)
    gpu_latency = seconds_per_call(model, torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=gpu), runs=100, warmup=20)
    torch.cuda.reset_peak_memory_stats()
    batch = torch.randn(THROUGHPUT_BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE, device=gpu)
    batch_seconds = seconds_per_call(model, batch, runs=10, warmup=3)
    peak_memory = torch.cuda.max_memory_allocated()
    del model, batch
    torch.cuda.empty_cache()

    minutes = parse_training_minutes(EXPERIMENTS_DIR / model_name / 'train_log.txt')
    return {
        'total_params': total_params,
        'trained_params': trained_params,
        'checkpoint_mb': (SAVED_MODELS_DIR / f'{model_name}_best.pth').stat().st_size / 1e6,
        'weights_mb': weight_bytes / 1e6,
        'trained_weights_mb': trained_params * 4 / 1e6,
        'gpu_peak_memory_mb': peak_memory / 1e6,
        'gpu_latency_ms': gpu_latency * 1000,
        'gpu_throughput_images_per_s': THROUGHPUT_BATCH_SIZE / batch_seconds,
        'cpu_latency_ms': cpu_latency * 1000,
        'training_minutes': minutes,
        'training_energy_kwh': training_energy_kwh(minutes) if minutes is not None else None,
    }


def main():
    if not torch.cuda.is_available():
        sys.exit('A CUDA GPU is needed for the GPU measurements.')
    results = {name: benchmark_model(name) for name in MODEL_DISPLAY_NAMES
               if (SAVED_MODELS_DIR / f'{name}_best.pth').exists()}
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / 'benchmark.json').write_text(json.dumps(results, indent=2))
    for name, values in results.items():
        print(f'\n{MODEL_DISPLAY_NAMES[name]}')
        for key, value in values.items():
            print(f'  {key:<28} {value if value is None or isinstance(value, int) else round(value, 3)}')
    print(f"\nSaved to: {METRICS_DIR / 'benchmark.json'}")


if __name__ == '__main__':
    main()
