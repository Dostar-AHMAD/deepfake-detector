import torch
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.models.clip_probe import imagenet_to_clip_normalization


def test_imagenet_input_becomes_clip_normalized():
    pixels = torch.rand(2, 3, 8, 8)
    imagenet_input = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(pixels)
    expected = transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)(pixels)

    assert torch.allclose(imagenet_to_clip_normalization(imagenet_input), expected, atol=1e-5)
