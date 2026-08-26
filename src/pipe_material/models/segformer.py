"""SegFormer model implementation for image classification."""

import torch
import torch.nn as nn
from transformers import AutoModel

from .base import BaseClassifier


class SegFormerClassifier(BaseClassifier):
    """SegFormer model adapted for image classification."""

    def __init__(
        self,
        num_classes: int,
        model_name: str = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024",
        pretrained: bool = True,
        dropout_rate: float = 0.1,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
    ):
        """Initialize SegFormer classifier.

        Args:
            num_classes: Number of output classes.
            model_name: Name of the pretrained SegFormer model.
            pretrained: Whether to load pretrained weights.
            dropout_rate: Dropout rate for regularization.
            learning_rate: Learning rate for the optimizer.
            weight_decay: Weight decay for regularization.
        """
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

        self.model_name = model_name
        self.pretrained = pretrained
        self.dropout_rate = dropout_rate

        # Load pretrained SegFormer encoder
        self.backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True)

        # Get the number of features from the backbone
        # SegFormer backbone outputs features, we use the last hidden state
        self.feature_dim = self.backbone.config.hidden_sizes[-1]

        # Classification head
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, height, width).

        Returns:
            Output logits of shape (batch_size, num_classes).
        """
        # Extract features from backbone
        outputs = self.backbone(x)
        feat = outputs.last_hidden_state  # (B, C, H, W)

        # Global average pooling over spatial dims
        pooled = feat.mean(dim=(2, 3))  # (B, C)

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits
