"""
EfficientNet-B0 for Deepfake Detection.

Transfer learning approach using pretrained EfficientNet-B0:
- Pretrained on ImageNet (1000 classes)
- Replace classifier head for binary classification
- Support for freezing/unfreezing backbone layers
"""

import torch
import torch.nn as nn
from torchvision import models


class EfficientNetB0(nn.Module):
    """
    EfficientNet-B0 with transfer learning for deepfake detection.
    
    Architecture:
        - EfficientNet-B0 backbone (pretrained on ImageNet)
        - Custom classifier head for binary classification
        - Supports progressive unfreezing for fine-tuning
    
    Input: RGB images of size 224x224
    Output: 2 class logits (real, fake)
    """
    
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.3):
        super(EfficientNetB0, self).__init__()
        
        # Load pretrained EfficientNet-B0
        if pretrained:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = models.efficientnet_b0(weights=weights)
        else:
            self.backbone = models.efficientnet_b0(weights=None)
        
        # Get the number of features from the backbone
        num_features = self.backbone.classifier[1].in_features  # 1280
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(512, num_classes),
        )
    
    def forward(self, x):
        return self.backbone(x)
    
    def freeze_backbone(self):
        """Freeze all backbone layers (only train classifier)."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print("Backbone frozen - only classifier will be trained")
    
    def unfreeze_backbone(self, num_layers=None):
        """
        Unfreeze backbone layers for fine-tuning.
        
        Args:
            num_layers: Number of layers to unfreeze from the end.
                       If None, unfreeze all layers.
        """
        if num_layers is None:
            for param in self.backbone.features.parameters():
                param.requires_grad = True
            print("All backbone layers unfrozen")
        else:
            # Get all layers
            layers = list(self.backbone.features.children())
            # Unfreeze last num_layers
            for layer in layers[-num_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            print(f"Last {num_layers} backbone layers unfrozen")
    
    def get_trainable_params(self):
        """Get count of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self):
        """Get count of total parameters."""
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    # Test the model
    model = EfficientNetB0(num_classes=2, pretrained=True)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {model.get_total_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")
    
    # Test freezing
    model.freeze_backbone()
    print(f"After freezing - Trainable: {model.get_trainable_params():,}")
    
    model.unfreeze_backbone(num_layers=3)
    print(f"After unfreezing 3 layers - Trainable: {model.get_trainable_params():,}")
