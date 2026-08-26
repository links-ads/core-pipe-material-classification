# Pipe Material Classification

A comprehensive image classification project for classifying different types of pipe materials using deep learning.

## Project Structure

```
.
├── conf/                          # Hydra configuration files
│   ├── config.yaml               # Main configuration
│   └── model/                    # Model configurations
│       ├── segformer.yaml
│       └── unet.yaml
├── data/                         # Data directories
│   ├── dataset/                 # Training/validation/test datasets
│   │   ├── acciaio/
│   │   ├── acciaio_rivestito/
│   │   ├── ghisa/
│   │   ├── polietilene/
│   │   └── PVC/
│   └── modules/                 # Saved model checkpoints and modules
├── outputs/                      # Training outputs
│   ├── checkpoints/             # Model checkpoints
│   └── predictions/             # Prediction results
├── src/pipe_material/
│   ├── data/                    # Data loading modules
│   │   ├── dataset.py          # Dataset class
│   │   └── datamodule.py       # PyTorch Lightning DataModule
│   ├── models/                  # Model implementations
│   │   ├── base.py             # Base classifier class
│   │   ├── segformer.py        # SegFormer model
│   │   └── unet.py             # UNet model
│   ├── training/                # Training scripts
│   │   └── trainer.py          # Main training script
│   ├── cli.py                  # CLI interface
│   └── core.py                 # Core utilities
├── notebooks/                   # Jupyter notebooks
│   └── example.ipynb
├── tools/                       # Additional tools
└── README.md                    # This file
```

## Installation

### Using uv (recommended)

```bash
uv sync --all-groups
```

### Using pip

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Organize your data in the following structure:

```
data/dataset/
├── class_1/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
├── class_2/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
└── class_n/
    └── ...
```

Example with pipe materials:

```
data/dataset/
├── acciaio/
│   ├── pipe_001.jpg
│   ├── pipe_002.jpg
│   └── ...
├── acciaio_rivestito/
│   └── ...
├── ghisa/
│   └── ...
├── polietilene/
│   └── ...
└── PVC/
    └── ...
```

## Configuration

The project uses Hydra for configuration management. Main configuration is in `conf/config.yaml`.

### Key Configuration Parameters

```yaml
training:
  batch_size: 32 # Batch size for training
  num_epochs: 100 # Number of training epochs
  learning_rate: 0.001 # Learning rate
  num_workers: 4 # Number of data loading workers
  seed: 42 # Random seed

data:
  data_dir: ./data/dataset
  train_split: 0.8 # 80% training
  val_split: 0.1 # 10% validation
  test_split: 0.1 # 10% testing
  image_size: 224 # Input image size
  augmentation: true # Enable data augmentation

model:
  _target_: pipe_material.models.segformer.SegFormerClassifier
  num_classes: 5
  pretrained: true

device:
  accelerator: "gpu" # 'gpu' or 'cpu'
  devices: 1 # Number of GPUs
  precision: "16-mixed" # Mixed precision training
```

## Training

### Basic Training

Train with default configuration:

```bash
uv run -m pipe_material train
```

### Training with Custom Configuration

Override specific parameters:

```bash
uv run -m pipe_material train training.batch_size=64 training.learning_rate=0.0005
```

### Switch Model Architecture

Train with UNet instead of SegFormer:

```bash
uv run -m pipe_material train --config-path conf --config-name config model=unet
```

## Outputs

Training outputs are saved to `outputs/`:

```
outputs/
├── checkpoints/
│   ├── best-epoch00-val_loss0.25.ckpt
│   ├── best-epoch05-val_loss0.18.ckpt
│   ├── last.ckpt
│   └── ...
├── logs/
│   └── (wandb logs)
└── predictions/
    └── (inference results)
```

## License

MIT License - see LICENSE file for details
