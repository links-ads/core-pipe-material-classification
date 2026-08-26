"""UNet model implementation for image classification."""

import torch
import torch.nn as nn

from .base import BaseClassifier


class UNetBlock(nn.Module):
    """UNet encoder/decoder block."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        """Initialize UNet block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            dropout: Dropout rate.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor.

        Returns:
            Output tensor.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if self.dropout is not None:
            x = self.dropout(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x


class UNetClassifier(BaseClassifier):
    """UNet model adapted for image classification."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        encoder_depth: int = 4,
        initial_filters: int = 64,
        dropout_rate: float = 0.1,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
    ):
        """Initialize UNet classifier.

        Args:
            num_classes: Number of output classes.
            in_channels: Number of input channels (3 for RGB).
            encoder_depth: Depth of the encoder.
            initial_filters: Number of filters in the first layer.
            dropout_rate: Dropout rate for regularization.
            learning_rate: Learning rate for the optimizer.
            weight_decay: Weight decay for regularization.
        """
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

        self.encoder_depth = encoder_depth
        self.initial_filters = initial_filters
        self.dropout_rate = dropout_rate

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_ch = in_channels
        out_ch = initial_filters
        for i in range(encoder_depth):
            self.encoders.append(UNetBlock(in_ch, out_ch, dropout_rate))
            self.pools.append(nn.MaxPool2d(2, 2))
            in_ch = out_ch
            out_ch = out_ch * 2

        # Bottleneck
        self.bottleneck = UNetBlock(in_ch, out_ch, dropout_rate)

        # Decoder
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        for i in range(encoder_depth):
            self.upsamples.append(nn.ConvTranspose2d(out_ch, out_ch // 2, 2, stride=2))
            self.decoders.append(UNetBlock(out_ch, out_ch // 2, dropout_rate))
            out_ch = out_ch // 2

        # Classification head with global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(out_ch, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, height, width).

        Returns:
            Output logits of shape (batch_size, num_classes).
        """
        # Encoder
        encoder_features = []
        for i, (encoder, pool) in enumerate(zip(self.encoders, self.pools)):
            x = encoder(x)
            encoder_features.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for i, (upsample, decoder) in enumerate(zip(self.upsamples, self.decoders)):
            x = upsample(x)
            # Skip connection
            encoder_feat = encoder_features[-(i + 1)]
            # Adjust size if needed
            if x.shape != encoder_feat.shape:
                x = torch.nn.functional.interpolate(
                    x, size=encoder_feat.shape[-2:], mode="bilinear", align_corners=True
                )
            x = torch.cat([x, encoder_feat], dim=1)
            x = decoder(x)

        # Global average pooling and classification
        x = self.global_pool(x)  # (batch_size, channels, 1, 1)
        x = x.view(x.size(0), -1)  # (batch_size, channels)
        logits = self.classifier(x)

        return logits
