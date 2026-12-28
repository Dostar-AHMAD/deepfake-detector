import open_clip
import pytest
import torch
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from torchvision import models, transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.models.clip_probe import imagenet_to_clip_normalization
from src.train import get_model


def test_imagenet_input_becomes_clip_normalized():
    pixels = torch.rand(2, 3, 8, 8)
    imagenet_input = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(pixels)
    expected = transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)(pixels)

    assert torch.allclose(imagenet_to_clip_normalization(imagenet_input), expected, atol=1e-5)


@pytest.mark.parametrize('model_name', ['efficientnet', 'clip'])
def test_model_without_pretrained_weights_requests_no_download(model_name, monkeypatch):
    requested = []
    builders = [(models, 'efficientnet_b0', 'weights'), (open_clip, 'create_model', 'pretrained')]
    for module, builder_name, argument in builders:
        builder = getattr(module, builder_name)

        def record(*args, builder=builder, argument=argument, **kwargs):
            requested.append(kwargs[argument])
            return builder(*args, **kwargs)
        monkeypatch.setattr(module, builder_name, record)
    get_model(model_name, pretrained=False)
    assert requested == [None]
