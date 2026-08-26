from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, random_split

from ..dataset.dataset import ImageClassificationDataset


class ImageClassificationDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for image classification."""

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        image_size: int = 224,
        augmentation: bool = True,
        seed: int = 42,
    ):
        """Initialize the data module.

        Args:
            data_dir: Path to the data directory with subdirectories for each class.
            batch_size: Batch size for training.
            num_workers: Number of workers for data loading.
            pin_memory: Whether to pin memory for faster GPU transfer.
            train_split: Fraction of data for training.
            val_split: Fraction of data for validation.
            test_split: Fraction of data for testing.
            image_size: Size to resize images to.
            augmentation: Whether to apply data augmentation.
            seed: Random seed for reproducibility.
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.image_size = image_size
        self.augmentation = augmentation
        self.seed = seed

        self.train_dataset: Optional[ImageClassificationDataset] = None
        self.val_dataset: Optional[ImageClassificationDataset] = None
        self.test_dataset: Optional[ImageClassificationDataset] = None
        self.num_classes = 0

    def setup(self, stage: Optional[str] = None) -> None:
        """Set up the datasets.

        Args:
            stage: The current stage ('fit', 'validate', 'test', or 'predict').
        """
        # Create full dataset
        full_dataset = ImageClassificationDataset(
            data_dir=str(self.data_dir),
            image_size=self.image_size,
            augmentation=self.augmentation,
        )

        self.num_classes = len(full_dataset.classes)

        # Calculate split sizes
        total_size = len(full_dataset)
        train_size = int(total_size * self.train_split)
        val_size = int(total_size * self.val_split)
        test_size = total_size - train_size - val_size

        # Split dataset
        torch.manual_seed(self.seed)
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            full_dataset, [train_size, val_size, test_size]
        )

    def train_dataloader(self) -> DataLoader:
        """Return train DataLoader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        """Return test DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
