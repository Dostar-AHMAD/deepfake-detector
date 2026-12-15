"""
Deepfake face detector: live demo of the three models side by side.

Tabs: Detect (upload or pick a test face), Robustness lab (damage the image and
watch the answers change), Compare models (results from reports/), How it works.

Usage (from the project root, so .streamlit/config.toml is picked up):
    streamlit run app/streamlit_app.py
"""

import random
import sys
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

sys.path.append(str(Path(__file__).parent.parent))

from src.comparison import comparison_rows, load_results
from src.config import (DEVICE, FIGURES_DIR, IMAGE_SIZE, MODEL_DISPLAY_NAMES, PREDICTION_THRESHOLD,
                        SAVED_MODELS_DIR, TEST_DIR)
from src.dataset import get_val_transforms
from src.degradations import DEGRADATIONS
from src.face_crop import detect_and_crop_face
from src.gradcam import GradCAM, get_target_layer
from src.train import get_model
from src.utils.helpers import load_checkpoint

GRADCAM_MODELS = ('efficientnet', 'efficientnet_robust')
DATASET_IMAGE_SIZE = 256  # the dataset's faces are 256 px; degradations are applied at this size, as in the test
SAMPLES_PER_CLASS = 4
DEGRADATION_LABELS = {'jpeg': 'JPEG compression (quality)', 'blur': 'Blur (sigma, pixels)',
                      'noise': 'Noise (std, 0-1 scale)', 'downscale': 'Downscale (factor)'}
MODEL_SUMMARIES = {
    'efficientnet': 'Specialist. An ImageNet CNN with every layer retrained on 100,000 faces.',
    'efficientnet_robust': 'Same specialist, but half its training images were compressed, blurred, '
                           'noised or downscaled, so it learns clues that survive damage.',
    'clip': 'Generalist. A frozen CLIP model (400M image-text pairs) with one small trained layer on top.',
}


def available_models(models_dir):
    """Model names, in display order, whose trained checkpoint exists."""
    return [name for name in MODEL_DISPLAY_NAMES if (Path(models_dir) / f'{name}_best.pth').exists()]


@st.cache_resource(show_spinner='Loading models...')
def load_model(model_name):
    model = get_model(model_name).to(DEVICE)
    load_checkpoint(model, SAVED_MODELS_DIR / f'{model_name}_best.pth', device=DEVICE)
    return model.eval()


@st.cache_data
def load_comparison():
    return load_results()


@st.cache_data
def sample_test_images():
    """A fixed set of test faces (label, path), so the demo works without uploads."""
    samples = []
    for label in ['real', 'fake']:
        folder = TEST_DIR / label
        if folder.exists():
            paths = sorted(folder.iterdir())
            samples += [(label, path) for path in random.Random(42).sample(paths, SAMPLES_PER_CLASS)]
    return samples


def to_tensor(image):
    return get_val_transforms()(image).unsqueeze(0).to(DEVICE)


def fake_probability(model, image):
    with torch.no_grad():
        return torch.softmax(model(to_tensor(image)), dim=1)[0, 0].item()  # index 0 = fake


def gradcam_overlay(model, model_name, image):
    gradcam = GradCAM(model, get_target_layer(model, model_name))
    try:
        heatmap = gradcam.generate(to_tensor(image))
    finally:
        gradcam.remove_hooks()
    colored = matplotlib.colormaps['jet'](heatmap)[..., :3]
    base = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    blended = (0.55 * base + 0.45 * colored).clip(0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8))


def open_image(source):
    """Open a photo upright: phones often store portrait shots sideways with an EXIF rotation tag."""
    return ImageOps.exif_transpose(Image.open(source))


def choose_image():
    """Image from the test-set samples or an upload, face-cropped and resized to the dataset's 256 px."""
    samples = sample_test_images()
    sources = (['Test-set sample'] if samples else []) + ['Upload a photo']
    source = st.segmented_control('Image source', sources, default=sources[0], key='source') or sources[0]
    true_label = None
    if source == 'Test-set sample':
        index = st.selectbox('Sample', range(len(samples)),
                             format_func=lambda i: f'{samples[i][0].title()} face #{i % SAMPLES_PER_CLASS + 1}')
        true_label, path = samples[index]
        image = open_image(path)
    else:
        upload = st.file_uploader('Face photo', type=['jpg', 'jpeg', 'png', 'webp'])
        if upload is None:
            st.info('Upload a photo with one clearly visible face.')
            return None, None
        image = open_image(upload)

    if st.toggle('Crop to the face first', value=True,
                 help='The models were trained on tightly cropped faces, like the test-set samples.'):
        image, found = detect_and_crop_face(image)
        if not found:
            st.warning('No face found: the whole image is used, so the answers may not be meaningful.')
    return image.convert('RGB').resize((DATASET_IMAGE_SIZE, DATASET_IMAGE_SIZE)), true_label


def show_verdicts(image, models, metrics_by_model):
    columns = st.columns(len(models))
    for column, name in zip(columns, models):
        probability = fake_probability(load_model(name), image)
        is_fake = probability >= PREDICTION_THRESHOLD
        with column.container(border=True):
            st.markdown(f'**{MODEL_DISPLAY_NAMES[name]}**')
            st.badge('FAKE' if is_fake else 'REAL', color='red' if is_fake else 'green')
            st.progress(probability, text=f'Fake probability: {probability * 100:.1f}%')
            if name in metrics_by_model:
                st.caption(f"Test accuracy {metrics_by_model[name]['metrics']['accuracy'] * 100:.2f}%")


def show_gradcam(image, models):
    gradcam_models = [name for name in models if name in GRADCAM_MODELS]
    if not gradcam_models:
        return
    columns = st.columns(len(gradcam_models) + 1)
    columns[0].image(image.resize((IMAGE_SIZE, IMAGE_SIZE)), caption='Model input', width='stretch')
    for column, name in zip(columns[1:], gradcam_models):
        column.image(gradcam_overlay(load_model(name), name, image),
                     caption=f'{MODEL_DISPLAY_NAMES[name]}: where it looked', width='stretch')
    st.caption('Grad-CAM: red areas pushed the model most towards its answer. '
               'CLIP is a vision transformer, so this method does not apply to it.')


def show_detect_tab(models, results):
    left, right = st.columns([1, 2], gap='large')
    with left:
        image, true_label = choose_image()
        if image is not None:
            st.image(image, caption=f'True label: {true_label}' if true_label else 'Your photo (face crop)',
                     width='stretch')
    with right:
        if image is None:
            return None
        st.subheader('What each model says')
        show_verdicts(image, models, results)
        if st.toggle('Show Grad-CAM heatmaps', value=True):
            show_gradcam(image, models)
    return image


def show_robustness_lab(image, models, results):
    if image is None:
        st.info('Choose an image in the Detect tab first.')
        return
    st.markdown('Damage the image the way messaging apps and cameras do, and watch each model\'s answer. '
                'The levels are the ones used in the full robustness test on 20,000 images.')
    controls, preview = st.columns([1, 2], gap='large')
    with controls:
        kind = st.radio('Damage', list(DEGRADATIONS), format_func=DEGRADATION_LABELS.get)
        function, levels, _ = DEGRADATIONS[kind]
        level = st.select_slider('Level', options=['none'] + levels, value=levels[1])
    damaged = image if level == 'none' else partial(function, level)(image)
    with preview:
        before, after = st.columns(2)
        before.image(image, caption='Original', width='stretch')
        after.image(damaged, caption=f'{DEGRADATION_LABELS[kind]}: {level}', width='stretch')
    show_verdicts(damaged, models, results)
    with st.expander('Grad-CAM on the damaged image'):
        show_gradcam(damaged, models)


def show_compare_tab(results):
    if not results:
        st.warning('No test results found in reports/metrics/. Run src/evaluate.py first.')
        return
    st.subheader('Side by side')
    st.dataframe(pd.DataFrame(comparison_rows(results)), hide_index=True, width='stretch')
    st.caption('All numbers are read from reports/metrics/ (20,000 test images, GTX 1660 SUPER).')
    for title, file_name, caption in [
        ('Robustness to damage', 'robustness.png',
         'Accuracy on the full test set as each kind of damage gets stronger.'),
        ('Why blur breaks the specialist', 'frequency_spectrum.png',
         'Fakes carry less fine detail than real faces; a 1 px blur removes most of that difference.'),
    ]:
        if (FIGURES_DIR / file_name).exists():
            st.subheader(title)
            st.image(str(FIGURES_DIR / file_name), caption=caption, width='stretch')


def show_about_tab():
    st.subheader('Pipeline')
    st.markdown('**Photo → face crop (YuNet) → resize to 224 × 224 → model → probability that the face is fake**  \n'
                'A face counts as fake when that probability is 50% or more.')
    st.subheader('The three models')
    for column, (name, summary) in zip(st.columns(3), MODEL_SUMMARIES.items()):
        with column.container(border=True):
            st.markdown(f'**{MODEL_DISPLAY_NAMES[name]}**')
            st.write(summary)
    st.subheader('Data')
    st.markdown('Kaggle "140k Real and Fake Faces": 70,000 real faces from FFHQ (Flickr) and 70,000 faces made by '
                'StyleGAN. Split 100,000 train / 20,000 validation / 20,000 test, half real and half fake.')
    st.subheader('Limits')
    st.markdown('- All fakes come from one generator (StyleGAN); other generators were not tested.\n'
                '- The models judge single, cropped face images, not videos or face swaps.\n'
                '- A high score on this benchmark does not mean the same score on images from the internet.')


def main():
    st.set_page_config(page_title='Deepfake Face Detector', page_icon='🔍', layout='wide')
    st.title('Deepfake face detector')
    st.caption('Real (FFHQ photos) vs fake (StyleGAN) faces · three models compared · '
               'Dostar Ahmad, MSAI_110 · extends the Deep Learning course project')

    models = available_models(SAVED_MODELS_DIR)
    if not models:
        st.error('No trained models found in saved_models/. Train them first (see README).')
        st.stop()
    missing = [MODEL_DISPLAY_NAMES[name] for name in MODEL_DISPLAY_NAMES if name not in models]
    if missing:
        st.warning(f"Not available (checkpoint missing): {', '.join(missing)}")
    results = load_comparison()

    detect_tab, lab_tab, compare_tab, about_tab = st.tabs(
        ['Detect', 'Robustness lab', 'Compare models', 'How it works'])
    with detect_tab:
        image = show_detect_tab(models, results)
    with lab_tab:
        show_robustness_lab(image, models, results)
    with compare_tab:
        show_compare_tab(results)
    with about_tab:
        show_about_tab()


if __name__ == '__main__':
    main()
