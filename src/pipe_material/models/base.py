"""Base model class for image classification."""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torchmetrics import Accuracy, F1Score, ConfusionMatrix


class BaseClassifier(pl.LightningModule):
    """Base classifier module for image classification using PyTorch Lightning."""

    def __init__(
        self,
        num_classes: int,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
    ):
        """Initialize the base classifier.

        Args:
            num_classes: Number of output classes.
            learning_rate: Learning rate for the optimizer.
            weight_decay: Weight decay for regularization.
        """
        super().__init__()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        self.save_hyperparameters()

        # Metrics
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

        self.train_f1 = F1Score(task="multiclass", num_classes=num_classes)
        self.val_f1 = F1Score(task="multiclass", num_classes=num_classes)
        self.test_f1 = F1Score(task="multiclass", num_classes=num_classes)

        self.val_cm = ConfusionMatrix(task="multiclass", num_classes=num_classes)
        self.test_cm = ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Must be implemented by subclasses.

        Args:
            x: Input tensor.

        Returns:
            Output logits.
        """
        raise NotImplementedError

    def configure_optimizers(self):
        """Configure the optimizer."""
        return AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Training step.

        Args:
            batch: Batch of (images, labels).
            batch_idx: Batch index.

        Returns:
            Loss tensor.
        """
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)

        preds = torch.argmax(logits, dim=1)
        self.train_acc(preds, y)
        self.train_f1(preds, y)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_acc", self.train_acc, prog_bar=True, on_epoch=True)
        self.log("train_f1", self.train_f1, prog_bar=False, on_epoch=True)

        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Validation step.

        Args:
            batch: Batch of (images, labels).
            batch_idx: Batch index.

        Returns:
            Loss tensor.
        """
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)

        preds = torch.argmax(logits, dim=1)
        self.val_acc(preds, y)
        self.val_f1(preds, y)
        self.val_cm(preds, y)

        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_acc", self.val_acc, prog_bar=True, on_epoch=True)
        self.log("val_f1", self.val_f1, prog_bar=False, on_epoch=True)

        return loss

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Test step.

        Args:
            batch: Batch of (images, labels).
            batch_idx: Batch index.

        Returns:
            Loss tensor.
        """
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)

        preds = torch.argmax(logits, dim=1)
        self.test_acc(preds, y)
        self.test_f1(preds, y)
        self.test_cm(preds, y)

        self.log("test_loss", loss, prog_bar=True, on_epoch=True)
        self.log("test_acc", self.test_acc, prog_bar=True, on_epoch=True)
        self.log("test_f1", self.test_f1, prog_bar=False, on_epoch=True)

        return loss
