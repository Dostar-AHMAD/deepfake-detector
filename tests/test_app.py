import importlib.util
from pathlib import Path

import torch.nn as nn
from streamlit.testing.v1 import AppTest

from src.config import SAVED_MODELS_DIR
from src.gradcam import GradCAM

APP_PATH = Path(__file__).parent.parent / 'app' / 'streamlit_app.py'


def load_app_module():
    spec = importlib.util.spec_from_file_location('streamlit_app', APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gradcam_remove_hooks_leaves_layer_clean():
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU())
    layer = model[0]
    GradCAM(model, layer).remove_hooks()
    assert not layer._forward_hooks
    assert not layer._backward_hooks


def test_available_models_skips_missing_checkpoints(tmp_path):
    (tmp_path / 'clip_best.pth').touch()
    assert load_app_module().available_models(tmp_path) == ['clip']


def test_app_starts_without_errors():
    app = AppTest.from_file(str(APP_PATH), default_timeout=300).run()
    assert not app.exception
    assert app.title[0].value == 'Deepfake face detector'
    available = load_app_module().available_models(SAVED_MODELS_DIR)
    # One fake-probability bar per available model in the Detect tab and again in the Robustness lab.
    assert len(app.get('progress')) == 2 * len(available)
