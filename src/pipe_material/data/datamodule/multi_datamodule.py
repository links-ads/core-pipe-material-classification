from pathlib import Path
from typing import List, Optional

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from ..dataset.multi_dataset import ImageFolderMultiLabelDataset


class ImageClassificationMultiLabelDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for per-image inference with per-folder,
    multi-label ground truth.

    This DataModule only builds a `val` split: it reads the numbered
    folders inside `val_dir` and their multi-label annotations from
    `labels_csv`. There is no train/test split here since the dataset is
    meant to be used for validation only.

    Intended workflow: a model predicts a class for each image returned by
    `val_dataloader()` independently. Predictions are then grouped by
    `folder_id` (returned alongside each image) and compared as a set
    against that folder's ground truth via `get_ground_truth` /
    `get_ground_truth_multi_hot`.
    """

    def __init__(
        self,
        val_dir: str,
        labels_csv: str,
        batch_size: int = 1,
        num_workers: int = 4,
        pin_memory: bool = True,
        image_size: int = 224,
        num_classes: Optional[int] = None,
    ):
        """Initialize the data module.

        Args:
            val_dir: Path to the val directory, containing one numbered
                subdirectory per sample (e.g. `val/1`, `val/2`, ...).
            labels_csv: Path to the CSV file with `id,labels` columns.
            batch_size: Batch size for the val dataloader. Note that each
                folder can contain a different number of images, so a
                custom collate_fn is used; batches larger than 1 return a
                list of per-folder image tensors rather than a single
                stacked tensor.
            num_workers: Number of workers for data loading.
            pin_memory: Whether to pin memory for faster GPU transfer.
            image_size: Size to resize images to.
            num_classes: Total number of classes. If not provided, it is
                inferred from the CSV.
        """
        super().__init__()
        self.val_dir = Path(val_dir)
        self.labels_csv = Path(labels_csv)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.image_size = image_size
        self.num_classes = num_classes

        self.val_dataset: Optional[ImageFolderMultiLabelDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Set up the val dataset.

        Args:
            stage: The current stage ('fit', 'validate', 'test', or 'predict').
        """
        self.val_dataset = ImageFolderMultiLabelDataset(
            data_dir=str(self.val_dir),
            labels_csv=str(self.labels_csv),
            image_size=self.image_size,
            augmentation=False,
            num_classes=self.num_classes,
        )
        self.num_classes = self.val_dataset.num_classes

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader.

        Each batch yields (images, folder_ids): a tensor of shape
        (batch_size, C, H, W) and a list of the folder id each image
        belongs to, so that per-image predictions can later be grouped
        back by folder for evaluation.
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def get_ground_truth(self, folder_id: str) -> List[int]:
        """Return the raw list of ground-truth class ids for a folder."""
        return self.val_dataset.get_ground_truth(folder_id)

    def get_ground_truth_multi_hot(self, folder_id: str) -> torch.Tensor:
        """Return the ground-truth labels for a folder as a multi-hot tensor."""
        return self.val_dataset.get_ground_truth_multi_hot(folder_id)

    def train_dataloader(self) -> None:
        """Not available: this DataModule only supports the val split."""
        raise NotImplementedError(
            "This DataModule only provides a val_dataloader; "
            "no train split is available."
        )

    def test_dataloader(self) -> None:
        """Not available: this DataModule only supports the val split."""
        raise NotImplementedError(
            "This DataModule only provides a val_dataloader; "
            "no test split is available."
        )
