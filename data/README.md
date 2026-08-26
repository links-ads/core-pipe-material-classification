# Data Structure

This directory contains the datasets and models for the pipe material classification project.

## Dataset

The `dataset/` subdirectory should contain your training data organized as follows:

```
dataset/
├── acciaio/              # Carbon steel pipe images
├── acciaio_rivestito/    # Coated steel pipe images
├── ghisa/                # Cast iron pipe images
├── polietilene/          # Polyethylene pipe images
└── PVC/                  # PVC pipe images
```

Each class directory should contain JPEG, PNG, or other image format files.

### Recommended Image Format

- **Format**: JPEG or PNG
- **Size**: 224x224 to 512x512 pixels (will be resized during training)
- **Quality**: High quality, well-lit images
- **Minimum per class**: At least 50-100 images per class

## Modules

The `modules/` subdirectory contains:

- Trained model checkpoints
- Saved modules for inference
- Pre-trained weights

## Adding New Data

1. Create a new folder with your class name in `dataset/`
2. Place all images for that class in the folder
3. Images will be automatically discovered during training
4. Update the `num_classes` in `conf/config.yaml` if adding new classes

## Data Statistics

You can analyze your dataset structure using:

```python
from pathlib import Path
from collections import Counter

data_dir = Path("dataset")
class_counts = Counter()

for class_dir in data_dir.iterdir():
    if class_dir.is_dir():
        images = list(class_dir.glob("*"))
        image_files = [f for f in images if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".bmp"}]
        class_counts[class_dir.name] = len(image_files)

print("Dataset Statistics:")
for class_name, count in sorted(class_counts.items()):
    print(f"  {class_name}: {count} images")
print(f"Total: {sum(class_counts.values())} images")
```
