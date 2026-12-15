from pathlib import Path

import cv2
import numpy as np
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


@pytest.mark.skipif(not (TEST_DIR / 'real').exists(), reason='test images not on this machine')
def test_face_in_a_larger_photo_is_cropped_to_the_dataset_framing():
    face = Image.open(sorted(Path(TEST_DIR / 'fake').iterdir())[5]).convert('RGB')
    photo = Image.new('RGB', (900, 700), (90, 90, 90))
    left, top = 400, 150
    photo.paste(face, (left, top))

    cropped, found = detect_and_crop_face(photo)

    crop_box = locate(photo, cropped)
    original_box = (left, top, left + face.width, top + face.height)
    assert found and overlap(crop_box, original_box) > 0.85


def locate(photo, cropped):
    # The crop is a sub-image of the photo; find it by exact template matching.
    result = cv2.matchTemplate(np.asarray(photo), np.asarray(cropped), cv2.TM_SQDIFF)
    x, y = cv2.minMaxLoc(result)[2]
    return x, y, x + cropped.width, y + cropped.height


def overlap(box_a, box_b):
    width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return width * height / (area(box_a) + area(box_b) - width * height)
