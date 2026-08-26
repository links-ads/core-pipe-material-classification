import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPVisionConfig

from .base import BaseClassifier


class CLIPViTClassifier(BaseClassifier):
    """CLIP Vision Transformer (ViT) model adapted for image classification.

    Uses the vision encoder from a pretrained CLIP model as a frozen or
    fine-tunable backbone, followed by a trainable classification head.

    Expected input: images preprocessed to the CLIP standard
    (224x224, normalised with CLIP mean/std). Use CLIPProcessor or
    torchvision transforms matching those statistics upstream.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_model_name: str = "openai/clip-vit-base-patch32",
        freeze_backbone: bool = True,
        unfreeze_last_n_layers: int = 0,
        hidden_dim: int = 512,
        dropout_rate: float = 0.1,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
    ):
        """Initialize CLIP ViT classifier.

        Args:
            num_classes: Number of output classes.
            pretrained_model_name: HuggingFace model hub identifier for the
                CLIP vision backbone (e.g. "openai/clip-vit-base-patch32" or
                "openai/clip-vit-large-patch14").
            freeze_backbone: If True, all backbone parameters are frozen and
                only the classification head is trained.
            unfreeze_last_n_layers: When freeze_backbone is True, unfreeze the
                last N transformer encoder layers so they are fine-tuned along
                with the head. Has no effect when freeze_backbone is False.
            hidden_dim: Width of the hidden layer in the classification head.
            dropout_rate: Dropout rate applied inside the classification head.
            learning_rate: Learning rate for the optimizer.
            weight_decay: Weight decay for regularisation.
        """
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

        self.pretrained_model_name = pretrained_model_name
        self.freeze_backbone = freeze_backbone
        self.unfreeze_last_n_layers = unfreeze_last_n_layers
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate

        self.backbone = CLIPVisionModel.from_pretrained(pretrained_model_name)
        backbone_hidden_size: int = self.backbone.config.hidden_size

        self._configure_backbone_grad()

        self.classifier = nn.Sequential(
            nn.Linear(backbone_hidden_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def _configure_backbone_grad(self) -> None:
        """Freeze/unfreeze backbone parameters according to config."""
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

            if self.unfreeze_last_n_layers > 0:
                # CLIP ViT exposes its transformer layers via
                # vision_model.encoder.layers
                encoder_layers = self.backbone.vision_model.encoder.layers
                n_total = len(encoder_layers)
                n_unfreeze = min(self.unfreeze_last_n_layers, n_total)
                for layer in encoder_layers[n_total - n_unfreeze :]:
                    for param in layer.parameters():
                        param.requires_grad = True

                # Always unfreeze the final layer norm as well
                for param in self.backbone.vision_model.post_layernorm.parameters():
                    param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, height, width).
                Images should be pre-processed to CLIP's expected statistics
                (resize to 224, normalise with mean=[0.48145466, 0.4578275,
                0.40821073] and std=[0.26862954, 0.26130258, 0.27577711]).

        Returns:
            Output logits of shape (batch_size, num_classes).
        """
        # pooler_output is the [CLS] token representation after the post
        # layer-norm projection — shape (batch_size, hidden_size).
        vision_outputs = self.backbone(pixel_values=x)
        pooled = vision_outputs.pooler_output  # (B, hidden_size)

        logits = self.classifier(pooled)  # (B, num_classes)
        return logits
