"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for model explainability.

Generates heatmaps showing which regions of the image the model focuses on
when making predictions.

Usage:
    python src/gradcam.py --image path/to/image.jpg --model efficientnet
"""

import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (
    DEVICE, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    SAVED_MODELS_DIR, REPORTS_DIR, CLASS_NAMES,
)
from src.train import get_model
from src.utils.helpers import load_checkpoint


class GradCAM:
    """
    Grad-CAM implementation for CNN visualization.
    
    Generates class activation maps that highlight the important
    regions in an image for a particular class prediction.
    """
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained PyTorch model
            target_layer: The layer to compute Grad-CAM for
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.hook_handles = [
            self.target_layer.register_forward_hook(forward_hook),
            self.target_layer.register_full_backward_hook(backward_hook),
        ]

    def remove_hooks(self):
        """Detach from the layer; a cached model would otherwise collect a new pair of hooks on every call."""
        for handle in self.hook_handles:
            handle.remove()
    
    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Preprocessed input image tensor (1, C, H, W)
            target_class: Target class index. If None, uses predicted class.
        
        Returns:
            Numpy array of the heatmap (H, W) normalized to [0, 1]
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        target = output[0, target_class]
        target.backward()
        
        # Compute Grad-CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, (w, a) in enumerate(zip(weights, activations)):
            cam += w * a
        
        # ReLU (only positive contributions)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        # Resize to input image size
        cam = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        return cam


def get_target_layer(model, model_name):
    """
    Get the target layer for Grad-CAM based on model architecture.
    
    Args:
        model: The model
        model_name: Name of the model
    
    Returns:
        Target layer module
    """
    if model_name in ('efficientnet', 'efficientnet_robust'):
        # Last feature block
        return model.backbone.features[-1]
    else:
        raise ValueError(f"Unknown model: {model_name}")


def visualize_gradcam(image_path, model, model_name, device, save_path=None):
    """
    Generate and visualize Grad-CAM for an image.
    
    Args:
        image_path: Path to input image
        model: Trained model
        model_name: Name of the model
        device: Device
        save_path: Path to save visualization
    """
    # Load image
    original_image = Image.open(image_path).convert('RGB')
    original_image_resized = original_image.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # Transform for model input
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    
    input_tensor = transform(original_image).unsqueeze(0).to(device)
    
    # Get prediction
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
    
    # Generate Grad-CAM
    target_layer = get_target_layer(model, model_name)
    grad_cam = GradCAM(model, target_layer)
    heatmap = grad_cam.generate(input_tensor, target_class=pred_class)
    
    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original_image_resized)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12)
    axes[1].axis('off')
    
    # Overlay
    img_array = np.array(original_image_resized) / 255.0
    heatmap_colored = cm.jet(heatmap)[:, :, :3]
    overlay = 0.6 * img_array + 0.4 * heatmap_colored
    overlay = np.clip(overlay, 0, 1)
    
    axes[2].imshow(overlay)
    axes[2].set_title(f'Overlay\nPred: {CLASS_NAMES[pred_class]} ({confidence:.2%})', fontsize=12)
    axes[2].axis('off')
    
    plt.suptitle(f'Grad-CAM Visualization ({model_name})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Grad-CAM visualization saved to: {save_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM Visualization')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--model', type=str, default='efficientnet',
                        choices=['efficientnet', 'efficientnet_robust'],
                        help='Model to use')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save output image')
    
    args = parser.parse_args()
    
    # Load model
    model = get_model(args.model, pretrained=False)
    model = model.to(DEVICE)
    
    checkpoint_path = args.checkpoint or SAVED_MODELS_DIR / f"{args.model}_best.pth"
    if not Path(checkpoint_path).exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return
    
    load_checkpoint(model, checkpoint_path, device=DEVICE)
    
    # Output path
    output_path = args.output or str(
        REPORTS_DIR / "figures" / f"gradcam_{args.model}_{Path(args.image).stem}.png"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Generate Grad-CAM
    visualize_gradcam(args.image, model, args.model, DEVICE, save_path=output_path)


if __name__ == "__main__":
    main()
