from pathlib import Path

import pytest
from PIL import Image

from src.config import TEST_DIR
from src.face_crop import detect_and_crop_face


def test_blank_image_has_no_face():
    image = Image.new('RGB', (300, 300), (128, 128, 128))
    cropped, found = detect_and_crop_face(image)
    assert found is False
    assert cropped.size == image.size


@pytest.mark.parametrize('mode', ['RGBA', 'L', 'CMYK'])
def test_uploads_in_other_colour_modes_come_back_rgb(mode):
    cropped, _ = detect_and_crop_face(Image.new(mode, (120, 90)))
    assert cropped.mode == 'RGB'


@pytest.mark.skipif(not (TEST_DIR / 'real').exists(), reason='test images not on this machine')
def test_real_test_face_is_found():
    first_real = sorted(Path(TEST_DIR / 'real').iterdir())[0]
    cropped, found = detect_and_crop_face(Image.open(first_real))
    assert found is True
    assert min(cropped.size) >= 100
    assert cropped.size[0] == cropped.size[1]
