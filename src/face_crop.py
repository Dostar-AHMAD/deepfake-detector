"""
Face detection and cropping for uploaded photos.

The models were trained on aligned, tightly cropped faces, so a normal photo
must be cropped to the face first. Uses OpenCV's YuNet detector (model file in
saved_models/, from github.com/opencv/opencv_zoo).
"""

import cv2
import numpy as np
from PIL import Image

from src.config import SAVED_MODELS_DIR

DETECTOR_PATH = SAVED_MODELS_DIR / 'face_detection_yunet_2023mar.onnx'
MAX_DETECTION_SIDE = 1024
MIN_CONFIDENCE = 0.7


def detect_and_crop_face(image, margin=0.25):
    """Square crop around the most confident face, with a margin; (rgb_image, False) when no face is found."""
    image = image.convert('RGB')
    scale = min(1.0, MAX_DETECTION_SIDE / max(image.size))
    small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    detector = cv2.FaceDetectorYN.create(str(DETECTOR_PATH), '', small.size, MIN_CONFIDENCE)
    _, faces = detector.detect(cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) == 0:
        return image, False

    x, y, width, height = faces[faces[:, -1].argmax(), :4] / scale
    side = max(width, height) * (1 + 2 * margin)
    centre_x, centre_y = x + width / 2, y + height / 2
    # A crop box past the photo's edge is filled with black by PIL; keep it inside where the photo allows.
    side = int(min(side, image.width, image.height))
    left = int(min(max(centre_x - side / 2, 0), image.width - side))
    top = int(min(max(centre_y - side / 2, 0), image.height - side))
    return image.crop((left, top, left + side, top + side)), True
