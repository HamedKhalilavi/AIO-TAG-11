import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Any
from core.config import NUM_CLASSES, CLASS_NAMES, IDX_TO_CLASS

class GarmentConditionCNN(nn.Module):
    """
    Convolutional Neural Network for Garment Presentation Condition Inspection.
    Detects:
    1. Properly Displayed
    2. Inside Out
    3. Back Side
    4. Poorly Positioned
    """
    def __init__(self, num_classes: int = NUM_CLASSES, dropout_rate: float = 0.3):
        super(GarmentConditionCNN, self).__init__()

        # Conv Block 1: (3, 128, 128) -> (32, 64, 64)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Conv Block 2: (32, 64, 64) -> (64, 32, 32)
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Conv Block 3: (64, 32, 32) -> (128, 16, 16)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Conv Block 4: (128, 16, 16) -> (256, 8, 8)
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.8),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        return logits

    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities for a batch of tensors."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
        return probs

    def predict_single(self, tensor: torch.Tensor) -> Dict[str, Any]:
        """
        Inference helper for single image tensor (3, H, W).
        Returns predicted class, confidence, and dictionary of all category probabilities.
        """
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        probs = self.predict_probabilities(tensor)[0].cpu().numpy()
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        predicted_class = IDX_TO_CLASS[pred_idx]

        class_probabilities = {
            CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))
        }

        return {
            "predicted_condition": predicted_class,
            "confidence": confidence,
            "category_probabilities": class_probabilities
        }
