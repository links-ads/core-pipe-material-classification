# Outputs Directory

This directory contains training outputs and results.

## Directory Structure

```
outputs/
├── checkpoints/        # Saved model checkpoints
├── logs/               # Training logs and wandb artifacts
├── predictions/        # Prediction results
└── tensorboard/        # TensorBoard logs (if enabled)
```

## Checkpoints

Model checkpoints are saved in the `checkpoints/` subdirectory during training:

```
checkpoints/
├── best-epoch00-val_loss0.25.ckpt    # Best model on validation set
├── best-epoch05-val_loss0.18.ckpt    # Alternative best checkpoints
├── last.ckpt                         # Last epoch checkpoint
└── ...
```

### Loading a Checkpoint

```python
from pipe_material.models import SegFormerClassifier

model = SegFormerClassifier.load_from_checkpoint(
    "outputs/checkpoints/best-epoch00-val_loss0.25.ckpt"
)
```

## Predictions

Prediction results are saved in the `predictions/` subdirectory:

```
predictions/
├── test_predictions.csv
├── test_predictions_detailed.json
└── confusion_matrices/
    └── test_confusion_matrix.png
```

## Logs

Training logs and wandb artifacts are stored in the `logs/` subdirectory. These can be synchronized with your Weights & Biases project.

## TensorBoard

If TensorBoard logging is enabled, visualizations are saved in `tensorboard/`:

```bash
tensorboard --logdir outputs/tensorboard
```
