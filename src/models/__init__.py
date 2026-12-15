"""
Model architectures for Deepfake Detection.

Available models:
- EfficientNetB0: Transfer learning with EfficientNet-B0 (fully fine-tuned)
- CLIPLinearProbe: Frozen CLIP ViT-B/32 + trainable linear layer
"""

from .efficientnet import EfficientNetB0
from .clip_probe import CLIPLinearProbe

__all__ = ['EfficientNetB0', 'CLIPLinearProbe']
