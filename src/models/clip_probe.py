"""
CLIP ViT-B/32 linear probe for Deepfake Detection.

The CLIP image encoder (OpenAI weights) stays frozen; only one linear layer on
its image features is trained. Approach from Ojha et al., "Towards Universal
Fake Image Detectors that Generalize Across Generative Models" (CVPR 2023).

Input: ImageNet-normalized RGB images of size 224x224 (same pipeline as EfficientNet)
Output: 2 class logits (fake, real)
"""

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

from src.config import IMAGENET_MEAN, IMAGENET_STD


def as_channel_tensor(values, like):
    return torch.tensor(values, dtype=like.dtype, device=like.device).view(1, 3, 1, 1)


def imagenet_to_clip_normalization(images):
    """Switch ImageNet-normalized images to CLIP's normalization, so both models share one data pipeline."""
    pixels = images * as_channel_tensor(IMAGENET_STD, images) + as_channel_tensor(IMAGENET_MEAN, images)
    return (pixels - as_channel_tensor(OPENAI_DATASET_MEAN, images)) / as_channel_tensor(OPENAI_DATASET_STD, images)


class CLIPLinearProbe(nn.Module):
    """Frozen CLIP ViT-B/32 image encoder + trainable linear classifier."""

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        # OpenAI's weights were trained with QuickGELU; the plain 'ViT-B-32' config would use standard GELU.
        clip_model = open_clip.create_model('ViT-B-32-quickgelu', pretrained='openai' if pretrained else None)
        self.encoder = clip_model.visual
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.classifier = nn.Linear(self.encoder.output_dim, num_classes)

    def extract_features(self, images):
        """L2-normalized CLIP image features (512 values per image)."""
        features = self.encoder(imagenet_to_clip_normalization(images))
        return F.normalize(features, dim=-1)

    def forward(self, images):
        return self.classifier(self.extract_features(images))
