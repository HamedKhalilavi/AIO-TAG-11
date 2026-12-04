import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from core.config import NUM_CLASSES, CLASS_NAMES

LEGACY_CHANNELS = (32, 64, 128, 256)
CNN_CHANNELS = (48, 96, 192, 320)

class GarmentConditionCNN(nn.Module):
    """
    Convolutional Neural Network for Garment Presentation Condition Inspection.
    Detects:
    1. Properly Displayed
    2. Inside Out
    3. Back Side
    4. Poorly Positioned
    """
    def __init__(self, num_classes: int = NUM_CLASSES, dropout_rate: float = 0.3,
                 channels: tuple[int, int, int, int] = CNN_CHANNELS, class_names=None):
        super().__init__()
        self.channels = tuple(channels)
        self.class_names = tuple(class_names if class_names is not None else CLASS_NAMES[:num_classes])
        c1, c2, c3, c4 = self.channels

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(c4 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.8),
            nn.Linear(256, num_classes)
        )

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        classes = checkpoint.get("classes", CLASS_NAMES)
        model = cls(num_classes=len(classes), channels=checkpoint.get("channels", LEGACY_CHANNELS), class_names=classes)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device).eval()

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
        predicted_class = self.class_names[pred_idx]

        class_probabilities = {
            name: float(probs[i]) for i, name in enumerate(self.class_names)
        }

        return {
            "predicted_condition": predicted_class,
            "confidence": confidence,
            "category_probabilities": class_probabilities
        }
