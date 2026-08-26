import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}


def _parse_label_list(raw: str) -> List[int]:
    """Extract a list of integer labels from a CSV field.

    Works regardless of the exact separator/format used, e.g.:
    "0;2;5", "0,2,5", "[0, 2, 5]" all become [0, 2, 5].
    """
    return [int(x) for x in re.findall(r"-?\d+", raw)]


def load_labels_csv(csv_path: str) -> Dict[str, List[int]]:
    """Load a CSV file with columns `id,labels` into a dict {id: [label_ids]}.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        Dict mapping folder id (as string) to list of label ids.
    """
    labels_map: Dict[str, List[int]] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if reader.fieldnames is None:
            return labels_map

        # Be tolerant to header naming/casing.
        fieldnames_lower = {name.lower(): name for name in reader.fieldnames}
        id_field = fieldnames_lower.get("id", reader.fieldnames[0])
        labels_field = fieldnames_lower.get("labels", reader.fieldnames[1])

        for row in reader:
            folder_id = str(row[id_field]).strip()
            labels_map[folder_id] = _parse_label_list(row[labels_field])

    return labels_map


class ImageFolderMultiLabelDataset(Dataset):
    """Per-image dataset with per-folder multi-label ground truth.

    The directory layout is expected to be:

        data_dir/
        ├── 1/
        │   ├── img_a.jpg
        │   └── img_b.jpg
        ├── 2/
        │   └── img_c.jpg
        └── ...

    and a CSV file with columns `id,labels` where `labels` is a list of
    class ids belonging to that folder, e.g.:

        id,labels
        1,"0;2"
        2,"1"

    Each *item* returned by this dataset is a single image (not a whole
    folder), together with the id of the folder it belongs to. This is
    meant for a workflow where a model predicts a class for each image
    independently; the predictions are later grouped by `folder_id` and
    compared as a set against the folder's ground truth labels (obtained
    via `get_ground_truth` / `get_ground_truth_multi_hot`).
    """

    def __init__(
        self,
        data_dir: str,
        labels_csv: str,
        image_size: int = 224,
        augmentation: bool = False,
        num_classes: Optional[int] = None,
    ):
        """Initialize the dataset.

        Args:
            data_dir: Path to the split directory (e.g. the `val` folder),
                containing one numbered subdirectory per sample.
            labels_csv: Path to the CSV file with `id,labels` columns.
            image_size: Size to resize images to.
            augmentation: Whether to apply data augmentation (usually False
                for a validation split).
            num_classes: Total number of classes, used to build the
                multi-hot label vector. If not provided, it is inferred as
                `max(label_id) + 1` across the whole CSV.
        """
        self.data_dir = Path(data_dir)
        self.labels_csv = Path(labels_csv)
        self.image_size = image_size
        self.augmentation = augmentation

        self.labels_map: Dict[str, List[int]] = load_labels_csv(str(self.labels_csv))

        if num_classes is None:
            all_ids = [lbl for labels in self.labels_map.values() for lbl in labels]
            num_classes = (max(all_ids) + 1) if all_ids else 0
        self.num_classes = num_classes

        # Keep only folders that exist on disk AND have an entry in the CSV.
        self.folder_ids: List[str] = sorted(
            (
                d.name
                for d in self.data_dir.iterdir()
                if d.is_dir() and d.name in self.labels_map
            ),
            key=lambda x: int(x) if x.isdigit() else x,
        )

        # Pre-index image paths per folder, and build a flat list of
        # (image_path, folder_id) samples, one per image.
        self.images_by_folder: Dict[str, List[Path]] = {}
        self.samples: List[Tuple[Path, str]] = []
        for folder_id in self.folder_ids:
            folder_dir = self.data_dir / folder_id
            image_paths = sorted(
                p for p in folder_dir.glob("*") if p.suffix.lower() in IMG_EXTENSIONS
            )
            self.images_by_folder[folder_id] = image_paths
            self.samples.extend((path, folder_id) for path in image_paths)

        # Define transforms.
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
        """Return the total number of images across all folders."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        """Get a single image and the id of the folder it belongs to.

        Args:
            idx: Index of the image.

        Returns:
            Tuple of (image_tensor, folder_id). There is no per-image
            label: ground truth only exists at the folder level and should
            be retrieved afterwards, once predictions for all images of a
            folder have been collected, via `get_ground_truth` or
            `get_ground_truth_multi_hot`.
        """
        img_path, folder_id = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image, folder_id

    def get_ground_truth(self, folder_id: str) -> List[int]:
        """Return the raw list of ground-truth class ids for a folder.

        Args:
            folder_id: Id of the folder (as used in the CSV / directory name).

        Returns:
            List of ground-truth class ids for that folder.
        """
        return self.labels_map[folder_id]

    def get_ground_truth_multi_hot(self, folder_id: str) -> torch.Tensor:
        """Return the ground-truth labels for a folder as a multi-hot tensor.

        Args:
            folder_id: Id of the folder (as used in the CSV / directory name).

        Returns:
            Multi-hot tensor of shape (num_classes,).
        """
        vec = torch.zeros(self.num_classes, dtype=torch.float32)
        for lbl in self.labels_map[folder_id]:
            if 0 <= lbl < self.num_classes:
                vec[lbl] = 1.0
        return vec
