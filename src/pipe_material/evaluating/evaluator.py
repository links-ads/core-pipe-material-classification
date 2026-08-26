"""Evaluation script for image classification.

Runs a trained model on each image of the val split independently, groups
the predicted classes by folder, and compares the resulting set of
predicted classes against the folder's ground-truth multi-label set
(loaded from a CSV with `id,labels` columns).
"""

import csv
import logging
from pytorch_lightning.loggers import WandbLogger
from pathlib import Path
from typing import Dict, List, Set, Tuple

import hydra
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from pipe_material.data import ImageClassificationMultiLabelDataModule
from pipe_material.models import BaseClassifier
from pipe_material.models.segformer import SegFormerClassifier
from pipe_material.models.unet import UNetClassifier
from pipe_material.models.clip_vit import CLIPViTClassifier
from pipe_material.models.resnet import ResNetClassifier

logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "segformer": SegFormerClassifier,
    "unet": UNetClassifier,
    "clip-vit": CLIPViTClassifier,
    "resnet": ResNetClassifier,
}


def load_model(cfg: DictConfig) -> BaseClassifier:
    """Load a trained model from a checkpoint.

    Args:
        cfg: Hydra configuration object. Expects `cfg.model.name` and
            `cfg.checkpoint.path`.

    Returns:
        The loaded model, in eval mode.
    """
    if cfg.model.name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model type: {cfg.model.name}")

    model_cls = MODEL_CLASSES[cfg.model.name]

    logger.info(f"Loading checkpoint: {cfg.checkpoint.path}")
    model = model_cls.load_from_checkpoint(cfg.checkpoint.path)
    model.eval()

    return model


@torch.no_grad()
def predict_per_folder(
    model: BaseClassifier,
    data_module: ImageClassificationMultiLabelDataModule,
    device: torch.device,
) -> Dict[str, Set[int]]:
    """Run inference image by image and group predicted classes by folder.

    Args:
        model: Trained classifier. Expected to return per-image class
            logits of shape (batch_size, num_classes).
        data_module: DataModule providing the val dataloader.
        device: Device to run inference on.

    Returns:
        Dict mapping folder_id -> set of predicted class ids.
    """
    model.to(device)

    predictions_by_folder: Dict[str, Set[int]] = {}

    for images, folder_ids in tqdm(data_module.val_dataloader(), desc="Predicting"):
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().tolist()

        for pred, folder_id in zip(preds, folder_ids):
            predictions_by_folder.setdefault(folder_id, set()).add(pred)

    return predictions_by_folder


def compute_set_metrics(
    predicted: Set[int], ground_truth: Set[int]
) -> Tuple[float, float, float, int, int, int]:
    """Compute precision/recall/F1 between two label sets.

    Args:
        predicted: Set of predicted class ids for a folder.
        ground_truth: Set of ground-truth class ids for a folder.

    Returns:
        Tuple of (precision, recall, f1, tp, fp, fn).
    """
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


def compute_and_save_metrics(
    predictions_by_folder: Dict[str, Set[int]],
    data_module: ImageClassificationMultiLabelDataModule,
    output_csv: str,
) -> Dict[str, float]:
    """Compare predictions against ground truth and write per-folder results.

    Args:
        predictions_by_folder: Dict mapping folder_id -> predicted class set.
        data_module: DataModule used to look up ground-truth labels.
        output_csv: Path to write the per-folder results CSV.

    Returns:
        Dict with aggregate metrics: micro/macro precision, recall, F1.
    """
    rows: List[Dict[str, str]] = []

    total_tp = total_fp = total_fn = 0
    macro_precisions: List[float] = []
    macro_recalls: List[float] = []
    macro_f1s: List[float] = []

    for folder_id, predicted in sorted(
        predictions_by_folder.items(),
        key=lambda x: int(x[0]) if x[0].isdigit() else x[0],
    ):
        ground_truth = set(data_module.get_ground_truth(folder_id))

        precision, recall, f1, tp, fp, fn = compute_set_metrics(predicted, ground_truth)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        macro_precisions.append(precision)
        macro_recalls.append(recall)
        macro_f1s.append(f1)

        rows.append(
            {
                "folder_id": folder_id,
                "predicted": ";".join(str(x) for x in sorted(predicted)),
                "ground_truth": ";".join(str(x) for x in sorted(ground_truth)),
                "precision": f"{precision:.4f}",
                "recall": f"{recall:.4f}",
                "f1": f"{f1:.4f}",
            }
        )

    # Write per-folder results.
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "folder_id",
                "predicted",
                "ground_truth",
                "precision",
                "recall",
                "f1",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    n_folders = len(rows) if rows else 1

    print(n_folders, total_tp, total_fp, total_fn)

    # evaluate accuracy as number of ok predictions (predicted == ground_truth) / total number of folders
    accuracy = (
        sum(1 for row in rows if row["predicted"] == row["ground_truth"]) / n_folders
    )

    micro_precision = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    )
    micro_recall = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    )
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )

    macro_precision = sum(macro_precisions) / n_folders
    macro_recall = sum(macro_recalls) / n_folders
    macro_f1 = sum(macro_f1s) / n_folders

    metrics = {
        "accuracy": accuracy,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    logger.info(f"Per-folder results written to: {output_csv}")
    logger.info(
        "Micro -> precision: %.4f, recall: %.4f, f1: %.4f",
        micro_precision,
        micro_recall,
        micro_f1,
    )
    logger.info(
        "Macro -> precision: %.4f, recall: %.4f, f1: %.4f",
        macro_precision,
        macro_recall,
        macro_f1,
    )

    return metrics


def evaluate(cfg: DictConfig) -> None:
    """Main entry point.

    Args:
        cfg: Hydra configuration object. Expects:
            cfg.data.val_dir: Path to the val split directory.
            cfg.data.labels_csv: Path to the ground-truth CSV (id,labels).
            cfg.data.image_size: Image size used at inference time.
            cfg.training.batch_size / num_workers / pin_memory
            cfg.model.name: One of "segformer", "unet", "clip_vit", "resnet".
            cfg.checkpoint.path: Path to the trained model checkpoint.
            cfg.evaluation.output_csv: Where to write per-folder results.
    """
    wandb_logger = WandbLogger(
        project=cfg.logger.project_name,
        log_model=True,
    )
    wandb_logger.experiment.config.update(dict(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading val data from {cfg.data.val_dir}")
    data_module = ImageClassificationMultiLabelDataModule(
        val_dir=cfg.data.val_dir,
        labels_csv=cfg.data.labels_csv,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_memory,
        image_size=cfg.data.image_size,
    )
    data_module.setup()
    logger.info(f"Number of classes: {data_module.num_classes}")

    model = load_model(cfg)

    predictions_by_folder = predict_per_folder(model, data_module, device)

    metrics = compute_and_save_metrics(
        predictions_by_folder=predictions_by_folder,
        data_module=data_module,
        output_csv=cfg.evaluation.output_csv,
    )
    wandb_logger.experiment.log(metrics)


@hydra.main(
    version_base=None,
    config_path="../../../conf",
    config_name="evaluate",
)
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
