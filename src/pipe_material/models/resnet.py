import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    ResNet101_Weights,
    ResNet152_Weights,
)

from .base import BaseClassifier

_RESNET_REGISTRY: dict[str, tuple] = {
    "resnet18": (models.resnet18, ResNet18_Weights.DEFAULT, 512),
    "resnet34": (models.resnet34, ResNet34_Weights.DEFAULT, 512),
    "resnet50": (models.resnet50, ResNet50_Weights.DEFAULT, 2048),
    "resnet101": (models.resnet101, ResNet101_Weights.DEFAULT, 2048),
    "resnet152": (models.resnet152, ResNet152_Weights.DEFAULT, 2048),
}


class ResNetClassifier(BaseClassifier):
    """ResNet backbone adapted for image classification.

    Loads a pretrained torchvision ResNet, removes its original FC head,
    and attaches a trainable multi-layer classification head.  The backbone
    can be fully frozen or partially fine-tuned by unfreezing the last N
    residual layers (``layer1`` … ``layer4``).

    Expected input: images pre-processed to ImageNet statistics.
        • Resize/crop to 224 × 224 (or 256 crop-to-224).
        • Normalise with mean=[0.485, 0.456, 0.406],
          std=[0.229, 0.224, 0.225].
    """

    def __init__(
        self,
        num_classes: int,
        architecture: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        unfreeze_last_n_layers: int = 0,
        hidden_dim: int = 512,
        dropout_rate: float = 0.1,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
    ):
        """Initialize ResNet classifier.

        Args:
            num_classes: Number of output classes.
            architecture: ResNet variant to use.  One of:
                ``"resnet18"``, ``"resnet34"``, ``"resnet50"`` (default),
                ``"resnet101"``, ``"resnet152"``.
            pretrained: If True, load ImageNet-pretrained weights via
                torchvision's ``DEFAULT`` weights.  If False, initialise
                the backbone randomly.
            freeze_backbone: If True, all backbone parameters are frozen
                and only the classification head is trained.
            unfreeze_last_n_layers: When *freeze_backbone* is True, unfreeze
                the last N residual stages (out of 4: layer1–layer4) so they
                are fine-tuned together with the head.  Valid range: 0–4.
                Has no effect when *freeze_backbone* is False.
            hidden_dim: Width of the hidden layer in the classification head.
            dropout_rate: Dropout rate applied inside the classification head.
            learning_rate: Learning rate for AdamW optimizer.
            weight_decay: Weight decay for regularisation.
        """
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

        if architecture not in _RESNET_REGISTRY:
            raise ValueError(
                f"Unknown architecture '{architecture}'. "
                f"Choose one of: {sorted(_RESNET_REGISTRY.keys())}"
            )

        self.architecture = architecture
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        self.unfreeze_last_n_layers = unfreeze_last_n_layers
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate

        model_fn, weights_cls, feature_dim = _RESNET_REGISTRY[architecture]

        # Load backbone (with or without pretrained weights)
        weights = weights_cls if pretrained else None
        backbone = model_fn(weights=weights)

        # Strip the original classification FC layer; keep everything up to
        # and including the global average pool.
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        self._configure_backbone_grad()

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def _configure_backbone_grad(self) -> None:
        """Freeze/unfreeze backbone parameters according to config.

        ResNet children layout (indices in ``nn.Sequential`` backbone):
            0  – Conv1
            1  – BN1
            2  – ReLU
            3  – MaxPool
            4  – layer1
            5  – layer2
            6  – layer3
            7  – layer4
            8  – AdaptiveAvgPool  (last child before the stripped FC)
        """
        if not self.freeze_backbone:
            return

        # Freeze everything first
        for param in self.backbone.parameters():
            param.requires_grad = False

        if self.unfreeze_last_n_layers > 0:
            # Residual stages sit at indices 4–7 inside our Sequential
            stage_indices = [4, 5, 6, 7]  # layer1 … layer4
            n_unfreeze = min(self.unfreeze_last_n_layers, len(stage_indices))
            stages_to_unfreeze = stage_indices[-n_unfreeze:]

            for idx in stages_to_unfreeze:
                for param in self.backbone[idx].parameters():
                    param.requires_grad = True

            # Also unfreeze the average-pool layer (index 8) so gradients
            # flow through it cleanly when fine-tuning layer4.
            for param in self.backbone[8].parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(batch_size, 3, H, W)``.
                Images should be pre-processed to ImageNet statistics
                (resize to 224, normalise with mean=[0.485, 0.456, 0.406]
                and std=[0.229, 0.224, 0.225]).

        Returns:
            Output logits of shape ``(batch_size, num_classes)``.
        """
        features = self.backbone(x)  # (B, feature_dim, 1, 1)
        features = features.flatten(1)  # (B, feature_dim)
        logits = self.classifier(features)  # (B, num_classes)
        return logits
