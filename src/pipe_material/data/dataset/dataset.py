from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ImageClassificationDataset(Dataset):
    """Dataset for image classification with class folders."""

    def __init__(
        self,
        data_dir: str,
        image_size: int = 224,
        augmentation: bool = True,
    ):
        """Initialize the dataset.

        Args:
            data_dir: Path to the data directory with subdirectories for each class.
            image_size: Size to resize images to.
            augmentation: Whether to apply data augmentation.
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.augmentation = augmentation

        self.classes = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.images = []
        self.labels = []

        for class_name in self.classes:
            class_dir = self.data_dir / class_name
            for img_path in sorted(class_dir.glob("*")):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".bmp"}:
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])

        # Define transforms
        if self.augmentation:
            self.transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(20),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2
                    ),
                    transforms.RandomResizedCrop(
                        image_size, scale=(0.8, 1.0), ratio=(0.75, 1.33)
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )

    def __len__(self) -> int:
        """Return the total number of images."""
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get an image and its label.

        Args:
            idx: Index of the image.

        Returns:
            Tuple of (image_tensor, label).
        """
        img_path = self.images[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transforms
        image = self.transform(image)

        return image, label
