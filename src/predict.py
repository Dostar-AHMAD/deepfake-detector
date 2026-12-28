"""
Inference script for Deepfake Detection.

Predict whether a single image or batch of images are real or fake.

Usage:
    python src/predict.py --image path/to/image.jpg --model efficientnet
    python src/predict.py --folder path/to/images/ --model efficientnet
"""

import argparse
from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (
    DEVICE, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    SAVED_MODELS_DIR, PREDICTION_THRESHOLD, CLASS_NAMES,
)
from src.train import get_model
from src.utils.helpers import load_checkpoint


def get_inference_transforms():
    """Get transforms for inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def predict_single_image(image_path, model, device, transform=None):
    """
    Predict whether a single image is real or fake.
    
    Args:
        image_path: Path to the image
        model: Trained model
        device: Device
        transform: Image transforms
    
    Returns:
        Dictionary with prediction results
    """
    if transform is None:
        transform = get_inference_transforms()
    
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = probabilities.max(1)
    
    pred_class = CLASS_NAMES[predicted.item()]
    conf = confidence.item()
    
    return {
        'image_path': str(image_path),
        'prediction': pred_class,
        'confidence': conf,
        'probabilities': {
            'fake': probabilities[0][0].item(),  # index 0 = fake (alphabetical)
            'real': probabilities[0][1].item(),  # index 1 = real
        }
    }


def predict_folder(folder_path, model, device):
    """
    Predict on all images in a folder.
    
    Args:
        folder_path: Path to folder with images
        model: Trained model
        device: Device
    
    Returns:
        List of prediction results
    """
    folder = Path(folder_path)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    image_files = [f for f in folder.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No images found in: {folder}")
        return []
    
    print(f"Found {len(image_files)} images in {folder}")
    
    transform = get_inference_transforms()
    results = []
    
    for img_path in image_files:
        result = predict_single_image(img_path, model, device, transform)
        results.append(result)
        print(f"  {img_path.name}: {result['prediction']} "
              f"(confidence: {result['confidence']:.4f})")
    
    # Summary
    real_count = sum(1 for r in results if r['prediction'] == 'real')
    fake_count = sum(1 for r in results if r['prediction'] == 'fake')
    print(f"\nSummary: {real_count} Real, {fake_count} Fake "
          f"(out of {len(results)} images)")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Predict Real vs Fake')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image')
    parser.add_argument('--folder', type=str, default=None,
                        help='Path to folder of images')
    parser.add_argument('--model', type=str, default='efficientnet',
                        choices=['efficientnet', 'efficientnet_robust', 'clip'],
                        help='Model to use for prediction')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    if not args.image and not args.folder:
        print("ERROR: Provide either --image or --folder")
        return
    
    # Load model
    print(f"Loading model: {args.model}")
    model = get_model(args.model, pretrained=False)
    model = model.to(DEVICE)
    
    checkpoint_path = args.checkpoint or SAVED_MODELS_DIR / f"{args.model}_best.pth"
    if not Path(checkpoint_path).exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        print("Train the model first: python src/train.py --model", args.model)
        return
    
    load_checkpoint(model, checkpoint_path, device=DEVICE)
    model.eval()
    
    # Predict
    if args.image:
        result = predict_single_image(args.image, model, DEVICE)
        print(f"\nResult: {result['prediction'].upper()}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Probabilities: Real={result['probabilities']['real']:.4f}, "
              f"Fake={result['probabilities']['fake']:.4f}")
    elif args.folder:
        predict_folder(args.folder, model, DEVICE)


if __name__ == "__main__":
    main()
