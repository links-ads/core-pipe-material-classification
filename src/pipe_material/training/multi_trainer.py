"""Training script for folder-level multi-label classification.

This trainer treats each folder as a bag of images. The model predicts a
logit vector for every image in the folder, pools those image logits into a
single folder logit vector, and optimizes a multi-label loss against the
folder's multi-hot ground-truth label vector.
"""

from __future__ import annotations

import csv
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
import wandb
from omegaconf import DictConfig
from PIL import Image
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from pipe_material.models import BaseClassifier
from pipe_material.models.clip_vit import CLIPViTClassifier
from pipe_material.models.resnet import ResNetClassifier
from pipe_material.models.segformer import SegFormerClassifier
from pipe_material.models.unet import UNetClassifier

logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "segformer": SegFormerClassifier,
    "unet": UNetClassifier,
    "clip_vit": CLIPViTClassifier,
    "resnet": ResNetClassifier,
}

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}


def load_labels_csv(csv_path: str) -> Dict[str, List[int]]:
    """Load a CSV file with columns `id,labels` into a dictionary."""
    labels_map: Dict[str, List[int]] = {}

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if reader.fieldnames is None:
            return labels_map

        fieldnames_lower = {name.lower(): name for name in reader.fieldnames}
        id_field = fieldnames_lower.get("id", reader.fieldnames[0])
        labels_field = fieldnames_lower.get("labels", reader.fieldnames[1])

        for row in reader:
            folder_id = str(row[id_field]).strip()
            raw_labels = str(row[labels_field])
            labels_map[folder_id] = [
                int(value) for value in re.findall(r"-?\d+", raw_labels)
            ]

    return labels_map


def _build_transform(image_size: int, augmentation: bool) -> transforms.Compose:
    """Build the image preprocessing pipeline."""
    if augmentation:
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.8, 1.0),
                    ratio=(0.75, 1.33),
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _identity_collate(batch: List[tuple[torch.Tensor, torch.Tensor, str]]):
    return batch


@dataclass
class FolderSample:
    """Single folder sample made of all of its images and multi-hot labels."""

    folder_id: str
    images: torch.Tensor
    target: torch.Tensor


class FolderMultiLabelDataset(Dataset):
    """Dataset that returns one folder at a time.

    Each item is a tuple of `(folder_id, images, target)` where `images` is a
    tensor of shape `(num_images_in_folder, C, H, W)` and `target` is the
    folder-level multi-hot label vector.
    """

    def __init__(
        self,
        data_dir: str,
        labels_csv: str,
        image_size: int = 224,
        augmentation: bool = False,
        num_classes: Optional[int] = None,
    ):
        self.data_dir = Path(data_dir)
        self.labels_csv = Path(labels_csv)
        self.image_size = image_size
        self.augmentation = augmentation

        self.labels_map = load_labels_csv(str(self.labels_csv))

        if num_classes is None:
            all_ids = [label for labels in self.labels_map.values() for label in labels]
            num_classes = (max(all_ids) + 1) if all_ids else 0
        self.num_classes = num_classes

        self.folder_ids = sorted(
            (
                directory.name
                for directory in self.data_dir.iterdir()
                if directory.is_dir() and directory.name in self.labels_map
            ),
            key=lambda value: int(value) if value.isdigit() else value,
        )

        self.samples: List[tuple[str, List[Path]]] = []
        for folder_id in self.folder_ids:
            folder_dir = self.data_dir / folder_id
            image_paths = sorted(
                path
                for path in folder_dir.glob("*")
                if path.suffix.lower() in IMG_EXTENSIONS
            )
            if image_paths:
                self.samples.append((folder_id, image_paths))

        self.transform = _build_transform(
            image_size=image_size, augmentation=augmentation
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        folder_id, image_paths = self.samples[idx]

        image_tensors: List[torch.Tensor] = []
        for img_path in image_paths:
            with Image.open(img_path) as image:
                image_tensors.append(self.transform(image.convert("RGB")))

        images = torch.stack(image_tensors, dim=0)

        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for label in self.labels_map[folder_id]:
            if 0 <= label < self.num_classes:
                target[label] = 1.0

        return images, target, folder_id


class FolderMultiLabelDataModule(pl.LightningDataModule):
    """Lightning data module for folder-level multi-label training."""

    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        test_dir: str,
        train_labels_csv: str,
        val_labels_csv: str,
        test_labels_csv: str,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        image_size: int = 224,
        num_classes: Optional[int] = None,
    ):
        super().__init__()
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.train_labels_csv = train_labels_csv
        self.val_labels_csv = val_labels_csv
        self.test_labels_csv = test_labels_csv
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.image_size = image_size
        self.num_classes = num_classes

        self.train_dataset: Optional[FolderMultiLabelDataset] = None
        self.val_dataset: Optional[FolderMultiLabelDataset] = None
        self.test_dataset: Optional[FolderMultiLabelDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        self.train_dataset = FolderMultiLabelDataset(
            data_dir=self.train_dir,
            labels_csv=self.train_labels_csv,
            image_size=self.image_size,
            augmentation=True,
            num_classes=self.num_classes,
        )
        self.val_dataset = FolderMultiLabelDataset(
            data_dir=self.val_dir,
            labels_csv=self.val_labels_csv,
            image_size=self.image_size,
            augmentation=False,
            num_classes=self.train_dataset.num_classes,
        )
        self.test_dataset = FolderMultiLabelDataset(
            data_dir=self.test_dir,
            labels_csv=self.test_labels_csv,
            image_size=self.image_size,
            augmentation=False,
            num_classes=self.train_dataset.num_classes,
        )

        self.num_classes = self.train_dataset.num_classes

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=_identity_collate,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=_identity_collate,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=_identity_collate,
        )


def compute_set_metrics(
    predicted: Set[int],
    ground_truth: Set[int],
) -> Tuple[float, float, float, int, int, int]:
    """Compute precision, recall, F1 and set counts for one folder."""
    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1, tp, fp, fn


class MultiLabelFolderClassifier(pl.LightningModule):
    """Wrap a per-image classifier with folder-level set pooling."""

    def __init__(self, classifier: BaseClassifier, threshold: float = 0.5):
        super().__init__()
        self.classifier = classifier
        self.threshold = threshold
        self.loss_fn = nn.BCEWithLogitsLoss()

    def configure_optimizers(self):
        return AdamW(
            self.parameters(),
            lr=self.classifier.learning_rate,
            weight_decay=self.classifier.weight_decay,
        )

    def _pool_image_logits(self, image_logits: torch.Tensor) -> torch.Tensor:
        if image_logits.ndim == 1:
            image_logits = image_logits.unsqueeze(0)
        return torch.logsumexp(image_logits, dim=0) - math.log(image_logits.shape[0])

    def _logits_to_set(self, folder_logits: torch.Tensor) -> Set[int]:
        probabilities = torch.sigmoid(folder_logits)
        return {
            index
            for index, value in enumerate(probabilities.tolist())
            if value >= self.threshold
        }

    @staticmethod
    def _target_to_set(target: torch.Tensor) -> Set[int]:
        return set(torch.nonzero(target > 0.5, as_tuple=True)[0].tolist())

    def _shared_step(
        self,
        batch: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
        stage: str,
    ) -> torch.Tensor:
        losses: List[torch.Tensor] = []
        total_tp = 0
        total_fp = 0
        total_fn = 0
        exact_matches = 0

        for images, target, _folder_id in batch:
            image_logits = self.classifier(images)
            folder_logits = self._pool_image_logits(image_logits)
            target = target.to(device=folder_logits.device, dtype=folder_logits.dtype)

            loss = self.loss_fn(folder_logits.unsqueeze(0), target.unsqueeze(0))
            losses.append(loss)

            predicted_set = self._logits_to_set(folder_logits)
            ground_truth_set = self._target_to_set(target)

            _, _, _, tp, fp, fn = compute_set_metrics(predicted_set, ground_truth_set)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            exact_matches += int(predicted_set == ground_truth_set)

        batch_loss = torch.stack(losses).mean()
        batch_size = len(batch)
        precision = (
            total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        )
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        exact_match = exact_matches / batch_size if batch_size > 0 else 0.0

        self.log(
            f"{stage}_loss",
            batch_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            f"{stage}_exact_match",
            exact_match,
            prog_bar=stage != "train",
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            f"{stage}_precision",
            precision,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            f"{stage}_recall",
            recall,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            f"{stage}_f1",
            f1,
            prog_bar=stage != "train",
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )

        return batch_loss

    def training_step(
        self,
        batch: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
        batch_idx: int,
    ) -> torch.Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(
        self,
        batch: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
        batch_idx: int,
    ) -> torch.Tensor:
        return self._shared_step(batch, stage="val")

    def test_step(
        self,
        batch: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
        batch_idx: int,
    ) -> torch.Tensor:
        return self._shared_step(batch, stage="test")


def build_classifier(cfg: DictConfig) -> BaseClassifier:
    """Instantiate the requested image classifier backbone."""
    if cfg.model.name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model type: {cfg.model.name}")

    model_cls = MODEL_CLASSES[cfg.model.name]

    if cfg.model.name == "segformer":
        return model_cls(
            num_classes=cfg.model.num_classes,
            model_name=cfg.model.model_name,
            pretrained=cfg.model.pretrained,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

    if cfg.model.name == "unet":
        return model_cls(
            num_classes=cfg.model.num_classes,
            in_channels=cfg.model.in_channels,
            encoder_depth=cfg.model.encoder_depth,
            initial_filters=cfg.model.initial_filters,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

    if cfg.model.name == "clip_vit":
        return model_cls(
            num_classes=cfg.model.num_classes,
            pretrained_model_name=cfg.model.pretrained_model_name,
            freeze_backbone=cfg.model.freeze_backbone,
            unfreeze_last_n_layers=cfg.model.unfreeze_last_n_layers,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

    if cfg.model.name == "resnet":
        return model_cls(
            num_classes=cfg.model.num_classes,
            architecture=cfg.model.architecture,
            pretrained=cfg.model.pretrained,
            freeze_backbone=cfg.model.freeze_backbone,
            unfreeze_last_n_layers=cfg.model.unfreeze_last_n_layers,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

    raise ValueError(f"Unknown model type: {cfg.model.name}")


def train(cfg: DictConfig) -> Optional[MultiLabelFolderClassifier]:
    """Train a folder-level multi-label model."""
    pl.seed_everything(cfg.training.seed)

    logger.info("Loading folder-level multi-label data")
    data_module = FolderMultiLabelDataModule(
        train_dir=cfg.data.train_dir,
        val_dir=cfg.data.val_dir,
        test_dir=cfg.data.test_dir,
        train_labels_csv=cfg.data.train_labels_csv,
        val_labels_csv=cfg.data.val_labels_csv,
        test_labels_csv=cfg.data.test_labels_csv,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_memory,
        image_size=cfg.data.image_size,
        num_classes=getattr(cfg.model, "num_classes", None),
    )

    data_module.setup()
    logger.info("Number of classes: %s", data_module.num_classes)

    cfg.model.num_classes = data_module.num_classes

    classifier = build_classifier(cfg)
    model = MultiLabelFolderClassifier(classifier=classifier)

    wandb_logger = WandbLogger(project=cfg.logger.project_name, log_model=True)
    wandb_logger.experiment.config.update(dict(cfg))

    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.checkpoint.save_dir,
        filename="best-{epoch:02d}-{val_loss:.2f}",
        monitor=cfg.checkpoint.monitor,
        mode=cfg.checkpoint.mode,
        save_top_k=3,
        save_last=True,
        verbose=True,
    )

    early_stopping = EarlyStopping(
        monitor=cfg.checkpoint.monitor,
        patience=20,
        mode=cfg.checkpoint.mode,
        verbose=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        accelerator=cfg.device.accelerator,
        devices=cfg.device.devices,
        max_epochs=cfg.training.num_epochs,
        logger=wandb_logger,
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        precision=cfg.device.precision,
        log_every_n_steps=cfg.logger.log_frequency,
        enable_progress_bar=True,
    )

    logger.info("Starting multi-label training...")
    trainer.fit(model, data_module)

    logger.info("Running test evaluation...")
    trainer.test(model, data_module)

    wandb.finish()

    return model


@hydra.main(version_base=None, config_path="../../../conf", config_name="multi_train")
def main(cfg: DictConfig) -> None:
    """Main entry point."""
    train(cfg)


if __name__ == "__main__":
    main()
