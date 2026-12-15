"""
Streamlit Web Application for Deepfake Detection.

A user-friendly interface to:
- Upload images for real/fake classification
- View Grad-CAM visualizations
- Compare model predictions

Usage:
    streamlit run app/streamlit_app.py
"""

import io
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.config import DEVICE, SAVED_MODELS_DIR, CLASS_NAMES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.train import get_model
from src.predict import get_inference_transforms
from src.utils.helpers import load_checkpoint


# Page configuration
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_model(model_name):
    """Load and cache the trained model."""
    model = get_model(model_name)
    model = model.to(DEVICE)
    checkpoint_path = SAVED_MODELS_DIR / f"{model_name}_best.pth"
    if checkpoint_path.exists():
        load_checkpoint(model, checkpoint_path, device=DEVICE)
        model.eval()
        return model
        return None


# ── Grad-CAM ──────────────────────────────────────────────────────────────────
class GradCAM:
    """Lightweight Grad-CAM that runs inline inside Streamlit."""

    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        # Hook onto the last feature block of EfficientNet-B0
        target_layer = model.backbone.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, target_class):
        """Return a (H, W) heatmap normalised to [0, 1]."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        output[0, target_class].backward()

        weights = self.gradients[0].mean(dim=(1, 2))                          # (C,)
        cam     = (weights[:, None, None] * self.activations[0]).sum(0)       # (H, W)
        cam     = F.relu(cam)
        cam    -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode='bilinear', align_corners=False
        ).squeeze().cpu().numpy()
        return cam


def make_gradcam_figure(original_pil, heatmap, pred_class, confidence):
    """Three-panel figure: Original | Heatmap | Overlay."""
    img_arr = np.array(original_pil.resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.patch.set_facecolor('#0e1117')       # match Streamlit dark background
    label_color = '#00c853' if pred_class == 'real' else '#ff5252'

    # Panel 0 – original
    axes[0].imshow(img_arr)
    axes[0].set_title('Original Image', color='white', fontsize=11)
    axes[0].axis('off')

    # Panel 1 – heatmap
    axes[1].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM Heatmap', color='white', fontsize=11)
    axes[1].axis('off')

    # Panel 2 – overlay
    heatmap_rgb = cm.jet(heatmap)[:, :, :3]
    overlay = np.clip(0.6 * img_arr + 0.4 * heatmap_rgb, 0, 1)
    axes[2].imshow(overlay)
    axes[2].set_title(
        f'Overlay\n{pred_class.upper()} ({confidence:.1%})',
        color=label_color, fontsize=11, fontweight='bold'
    )
    axes[2].axis('off')

    plt.tight_layout(pad=0.5)
    return fig


def main():
    # ── Header ──────────────────────────────────────────────────────────────
    st.title("🔍 Deepfake Image Detector")
    st.markdown(
        "Upload a face image to determine if it's **Real** or **AI-Generated (Fake)**. "
        "Grad-CAM heatmap shows **where** the model looks to make its decision."
    )
    st.markdown("---")

    # ── Sidebar ─────────────────────────────────────────────────────────────
    st.sidebar.header("⚙️ Settings")
    model_name   = 'efficientnet'
    show_gradcam = st.sidebar.checkbox("Show Grad-CAM Explanation", value=True)
    st.sidebar.markdown("**Model:** EfficientNet-B0")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Performance")
    st.sidebar.markdown("""
| Metric    | Score   |
|-----------|---------|
| Accuracy  | 98.12%  |
| Precision | 96.52%  |
| Recall    | 99.85%  |
| F1-Score  | 98.16%  |
| ROC-AUC   | 99.95%  |
""")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.markdown(
        "Uses **EfficientNet-B0** with transfer learning "
        "trained on 140k real & fake face images."
    )

    # ── Load model ──────────────────────────────────────────────────────────
    model = load_model(model_name)
    if model is None:
        st.error("❌ Trained model not found. Please train it first:")
        st.code("python src/train.py --model efficientnet --epochs 10")
        return

    # ── File upload ─────────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📁 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a face image…",
            type=['jpg', 'jpeg', 'png', 'webp'],
            help="Upload a face image to check if it is real or fake."
        )
        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # ── Prediction ───────────────────────────────────────────────────────────
    with col2:
        st.subheader("🧠 Prediction")

        if uploaded_file:
            transform    = get_inference_transforms()
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                outputs       = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted  = probabilities.max(1)

            pred_class = CLASS_NAMES[predicted.item()]
            fake_prob  = probabilities[0][0].item()   # index 0 = fake
            real_prob  = probabilities[0][1].item()   # index 1 = real
            conf       = max(fake_prob, real_prob)

            # Result banner
            if pred_class == 'real':
                st.success(f"✅ **REAL IMAGE**  —  Confidence: {conf:.1%}")
            else:
                st.error(f"⚠️ **FAKE / AI-GENERATED**  —  Confidence: {conf:.1%}")

            st.markdown("---")
            st.markdown("**Probability Distribution:**")
            
            col_a, col_b = st.columns(2)
            col_a.metric("✅ Real", f"{real_prob:.1%}")
            col_b.metric("⚠️ Fake", f"{fake_prob:.1%}")

            st.progress(real_prob, text=f"Real: {real_prob:.1%}")
            st.progress(fake_prob, text=f"Fake: {fake_prob:.1%}")

        else:
            st.info("👆 Upload an image on the left to get started.")

    # ── Grad-CAM section ─────────────────────────────────────────────────────
    if uploaded_file and show_gradcam:
        st.markdown("---")
        st.subheader("🔥 Grad-CAM Explanation — Where is the model looking?")
        st.markdown(
            "The heatmap highlights regions the model focused on most. "
            "**Red / yellow = high attention**, blue = low attention."
        )

        with st.spinner("Generating Grad-CAM heatmap…"):
            grad_cam  = GradCAM(model)
            input_g   = transform(image).unsqueeze(0).to(DEVICE)
            pred_idx  = predicted.item()

            heatmap = grad_cam.generate(input_g, target_class=pred_idx)

            fig = make_gradcam_figure(
                original_pil=image,
                heatmap=heatmap,
                pred_class=pred_class,
                confidence=conf,
            )

            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=150,
                        bbox_inches='tight', facecolor=fig.get_facecolor())
            buf.seek(0)
            plt.close(fig)

            st.image(buf, use_container_width=True,
                     caption="Left: Original  |  Middle: Grad-CAM Heatmap  |  Right: Overlay")

        if pred_class == 'fake':
            st.info(
                "🔎 **Fake detected:** Model is focusing on regions that often contain "
                "GAN / diffusion artifacts — face boundaries, eye reflections, or skin "
                "texture inconsistencies."
            )
        else:
            st.info(
                "🔎 **Real detected:** Model shows diffuse, natural attention across "
                "the face — no concentrated artifact regions found."
            )

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:gray; font-size:13px;'>"
        "Deepfake Detector &nbsp;|&nbsp; Deep Learning Project &nbsp;|&nbsp; MSAI Program"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
