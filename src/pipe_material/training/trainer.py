"""Training script for image classification."""

import logging
from pathlib import Path
from typing import Optional

import hydra
import pytorch_lightning as pl
import torch
import wandb
from omegaconf import DictConfig
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger

from pipe_material.data import ImageClassificationDataModule
from pipe_material.models import BaseClassifier
from pipe_material.models.segformer import SegFormerClassifier
from pipe_material.models.unet import UNetClassifier
from pipe_material.models.clip_vit import CLIPViTClassifier
from pipe_material.models.resnet import ResNetClassifier

logger = logging.getLogger(__name__)


def train(cfg: DictConfig) -> Optional[BaseClassifier]:
    """Train an image classification model.

    Args:
        cfg: Hydra configuration object.

    Returns:
        Trained model or None if training fails.
    """
    # Set seed for reproducibility
    pl.seed_everything(cfg.training.seed)

    # Initialize data module
    logger.info(f"Loading data from {cfg.data.data_dir}")
    data_module = ImageClassificationDataModule(
        data_dir=cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_memory,
        train_split=cfg.data.train_split,
        val_split=cfg.data.val_split,
        test_split=cfg.data.test_split,
        image_size=cfg.data.image_size,
        augmentation=cfg.data.augmentation,
        seed=cfg.training.seed,
    )

    # Setup data module to get num_classes
    data_module.setup()
    num_classes = data_module.num_classes
    logger.info(f"Number of classes: {num_classes}")

    # Initialize model
    cfg.model.num_classes = num_classes

    logger.info(f"Initializing model: {cfg.model.name}")

    if cfg.model.name == "segformer":
        model = SegFormerClassifier(
            num_classes=cfg.model.num_classes,
            model_name=cfg.model.model_name,
            pretrained=cfg.model.pretrained,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

    elif cfg.model.name == "unet":
        model = UNetClassifier(
            num_classes=cfg.model.num_classes,
            in_channels=cfg.model.in_channels,
            encoder_depth=cfg.model.encoder_depth,
            initial_filters=cfg.model.initial_filters,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    elif cfg.model.name == "clip_vit":
        model = CLIPViTClassifier(
            num_classes=cfg.model.num_classes,
            pretrained_model_name=cfg.model.pretrained_model_name,
            freeze_backbone=cfg.model.freeze_backbone,
            unfreeze_last_n_layers=cfg.model.unfreeze_last_n_layers,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=cfg.model.dropout_rate,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    elif cfg.model.name == "resnet":
        model = ResNetClassifier(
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
    else:
        raise ValueError(f"Unknown model type: {cfg.model.name}")

    # Initialize wandb logger
    wandb_logger = WandbLogger(
        project=cfg.logger.project_name,
        log_model=True,
    )
    wandb_logger.experiment.config.update(dict(cfg))

    # Callbacks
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

    # Initialize trainer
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

    # Train
    logger.info("Starting training...")
    trainer.fit(model, data_module)

    # Test
    logger.info("Running tests...")
    trainer.test(model, data_module)

    # Close wandb
    wandb.finish()

    return model


@hydra.main(
    version_base=None,
    config_path="../../../conf",
    config_name="train",
)
def main(cfg: DictConfig) -> None:
    """Main entry point.

    Args:
        cfg: Hydra configuration object.
    """
    train(cfg)


if __name__ == "__main__":
    main()
