---
layout: post
title: "An Industrial Visual Defect Detector"
date: 2026-12-30
categories: [Computer Vision, Deep Learning]
---

# An industrial visual defect detector

## Contents

- [Environment setup](#0-setting-up-the-environment-and-importing-the-dataset)
- [Data exploration](#1-data-exploration)
- [Dataset and preprocessing](#2-creating-a-dataset-class)
- [Scoring and anomaly heatmaps](#3-scoring-test-images-and-generating-anomaly-heatmaps)
- [Threshold calibration and evaluation](#4-calibrating-the-threshold-and-evaluating-performance)
- [Experiments](#5-experiments)
- [Testing on a new dataset](#6-testing-the-model-with-a-new-dataset)


Imagine checking thousands of bottles everyday. Almost all of them look fine, and suddenly one has a crack - then tomorrow's problem might be something nobody has seen before.

This raised a question for me: how do you train a model to find defects when you have almost no examples of them (the defects)?! I'm a second year CS with AI student learning computer vision, and this is my attempt.

MVTec provides thousands of images for several products like bottles, zippers, fabric and etc... The images they are providing are non-defect product images. Since defects are not the same everyday as this is real life manufaturings, everyday there might be a new issue. So, if that new issues' data is not trained in our model, the model might miss to predict that defected product as non-defect. To avoid this, I am training the model with these non-defect product data so that the model knows how a non-defect product looks.

**dataset source**: https://www.mvtec.com/

I have downloaded the "bottle" dataset to train the model with bottle, and we can extend the model to detect anomalies in many products.

First, we need to import the dataset and explore the dataset to get an idea of the domain that I am going to work on.

Safeer Zubair

## 0. Setting up the environment and importing the dataset.

```python
# Import the required libraries
import torch
from torch import nn

from torch.utils.data import Dataset, DataLoader

import torchvision
from torchvision import datasets, models
from torchvision.transforms import v2

from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

```

```python
# Setting up device agnostic code
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device using: {device}")

```

    Device using: cuda
    

```python
# Downloading the dataset zip from hugging face (personal) if the data already did not exist
from pathlib import Path
import zipfile
from huggingface_hub import hf_hub_download, login

login()

DATA_PATH = Path("data")

if DATA_PATH.is_dir():
    print(f"{DATA_PATH} already exists.")
else:
    print(f"{DATA_PATH} not found. Creating folder and downloading bottle.zip...")
    DATA_PATH.mkdir(parents=True, exist_ok=True)

    # Download bottle.zip into the data folder
    zip_path = hf_hub_download(
        repo_id="safeerai/bottle-data",  # <-- Replace with your repo ID
        filename="bottle.zip",
        repo_type="dataset",
        local_dir=DATA_PATH
    )

    # Extract inside data/ (creates data/bottle/train, data/bottle/test, etc.)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATA_PATH)

    # Remove the zip file after extracting
    Path(zip_path).unlink()
    print("Extraction complete!")

```

    data not found. Creating folder and downloading bottle.zip...
    

    bottle.zip: reconstructing file:   0%|          |  0.00B /  156MB            

    bottle.zip: downloading bytes:           |  0.00B            

    Extraction complete!
    

Now stepping into the most important step, getting one with the data.

## 1. Data Exploration

```python
DATA_DIR = Path("data/bottle")

for split in ["train", "test", "ground_truth"]:
  split_path = DATA_DIR / split
  print(f"\n--- {split.upper()} ---")
  for class_dir in sorted(split_path.iterdir()):
    if class_dir.is_dir():
      images = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
      print(f"{class_dir.name}: {len(images)} images")

```

    --- TRAIN ---
    good: 209 images
    
    --- TEST ---
    broken_large: 20 images
    broken_small: 22 images
    contamination: 21 images
    good: 20 images
    
    --- GROUND_TRUTH ---
    broken_large: 20 images
    broken_small: 22 images
    contamination: 21 images
    

```python
sizes = set()
modes = set()
corrupted = []

all_images = list(DATA_DIR.rglob("*.png")) + list(DATA_DIR.rglob("*.jpg"))

for img_path in all_images:
    try:
        with Image.open(img_path) as img:
            sizes.add(img.size)   # (Width, Height)
            modes.add(img.mode)
    except Exception as e:
        corrupted.append((img_path, e))

print(f"Total valid images: {len(all_images) - len(corrupted)}")
print(f"Unique (Width, Height) sizes: {sizes}")
print(f"Color modes: {modes}")
print(f"Corrupted files: {len(corrupted)}")

```

    Total valid images: 355
    Unique (Width, Height) sizes: {(900, 900)}
    Color modes: {'L', 'RGB'}
    Corrupted files: 0
    

```python
# creating a helper function to plot the images
import random

def plot_samples(split_dir: Path, samples_per_class: int = 3):
    class_dirs = [d for d in sorted(split_dir.iterdir()) if d.is_dir()]
    fig, axes = plt.subplots(len(class_dirs), samples_per_class, figsize=(10, 3 * len(class_dirs)))

    # Ensure axes is 2D even if there is only 1 class folder (like train/good)
    if len(class_dirs) == 1:
        axes = [axes]

    for row_idx, class_dir in enumerate(class_dirs):
        img_paths = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
        chosen = random.sample(img_paths, min(samples_per_class, len(img_paths)))

        for col_idx, img_path in enumerate(chosen):
            img = Image.open(img_path)
            axes[row_idx][col_idx].imshow(img)
            axes[row_idx][col_idx].set_title(f"{class_dir.name}\n{img.size}")
            axes[row_idx][col_idx].axis("off")

    plt.tight_layout()
    plt.show()

# Visualize test split (good vs defect categories)
plot_samples(DATA_DIR / "test", samples_per_class=3)

```

![png](anomaly_detection_files/anomaly_detection_7_0.png)
    

We have a color mode **"L"** which is grayscale, these files should be the mask. We need to confirm whether they are masks before moving forward.

```python
from collections import defaultdict

modes_by_folder = defaultdict(set)

for img_path in DATA_DIR.rglob("*.png"):
    # Get the top-level split folder (e.g., 'train', 'test', 'ground_truth')
    split_folder = img_path.relative_to(DATA_DIR).parts[0]
    with Image.open(img_path) as img:
        modes_by_folder[split_folder].add(img.mode)

for folder, modes in modes_by_folder.items():
    print(f"{folder}: {modes}")

```

    test: {'RGB'}
    train: {'RGB'}
    ground_truth: {'L'}
    

We have the color mode: L is only in the `ground_truth` folder. This confirms that the images are in RGB and the masks are in grayscale.

## 2. Creating a Dataset class

Before creating this Dataset class, we need to create a transform function to conver the images into the dimension that our model expects. Since, we are going to use tranfer learning approach, it must need to suit the model's expected dimensions, otherwise it may cause performance degradation.

We have two methods to do this,
1. Manual method - Here we have to create a transform function manually with the dimensions and the required normalizations.
2. Auto method - Here we will import the transsforms required by the model and then use it as a transform function.

The pretrained backbone expects **ImageNet mean and standard deviation**. I am using the second approach because, it is the preferred and the efficient. We can also manually construct the transform function with the normalizations provided in the documentation.

### 2.1 Preprocessing

Here we are,
- Converting the images into 224 × 224.
- Normlaize with the ImageNet mean and standard deviation.
- Resize, masks with nearest-neighbor interpolation.
- Skip random augmentation for now, by analyzing the performance - we can decide.

```python
# Using the auto method to get the weights
weights = models.Wide_ResNet50_2_Weights.DEFAULT
weights

```

    Wide_ResNet50_2_Weights.IMAGENET1K_V2

```python
image_transform = weights.transforms()
print(f"Auto image transform: {image_transform}")

```

    Auto image transform: ImageClassification(
        crop_size=[224]
        resize_size=[232]
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        interpolation=InterpolationMode.BILINEAR
    )
    

The above output is the transform function that we have to create by hard coding, if we are creating it manually. But, thankfully PyTorch provides the weights so that we can just import them, from those weights - we can get the transform that is requried for that particular model.

If we are using the manual method, we need to use `transforms.Compose` method from `torchvision.transforms` or `v2.Compose` from `torchvision.transforms`.

For the mask tranform, we have to use the manual method.

```python
from torchvision.transforms import v2

resize_size = image_transform.resize_size[0]  # 232
crop_size = image_transform.crop_size[0]      # 224

mask_transform = v2.Compose([
    v2.ToImage(),
    v2.Resize(
        size=resize_size,
        interpolation=v2.InterpolationMode.NEAREST,
        antialias=False
    ),
    v2.CenterCrop(size=crop_size),
    v2.ToDtype(torch.float32, scale=True),
])

```

Ok, now what is interpolation and why are we doing these two different transforms to the RGB images seperately and masks seperately?!

- Interpolation is a math method used to calculate new pixel values when resizing an image. In the auto transform this averages the surrounding pixels smoothly to create the new pixels.

- We are using two transformation techniques because, RGB photos contain continous color graidents and thet need smooth blending where as ground-truth masks contain strict class labels `0 or 1` that breaks if blended or normalized.

Let's create the `BottleDataset` class.

```python
class BottleDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        image_transform=None,
        mask_transform=None,
    ):
        """
        Args:
            root_dir: Path to 'data/bottle'
            split: 'train' or 'test'
            image_transform: Auto transform from pretrained weights
            mask_transform: Separate resize/crop transform for masks
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_transform = image_transform
        self.mask_transform = mask_transform

        self.samples = []  # Stores tuples of (img_path, mask_path_or_None, label, defect_type)
        split_dir = self.root_dir / split

        # Loop through subfolders: e.g., 'good', 'broken_large', 'broken_small', 'contamination'
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            defect_type = class_dir.name
            label = 0 if defect_type == "good" else 1

            for img_path in sorted(class_dir.glob("*.png")):
                # Find matching ground-truth mask for defective test images
                if split == "test" and label == 1:
                    # Standard MVTec naming: test/broken_large/000.png -> ground_truth/broken_large/000_mask.png
                    mask_path = (
                        self.root_dir
                        / "ground_truth"
                        / defect_type
                        / f"{img_path.stem}_mask.png"
                    )
                    if not mask_path.exists():
                        raise FileNotFoundError(f"Missing mask: {mask_path}")
                else:
                    mask_path = None

                self.samples.append((img_path, mask_path, label, defect_type))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
      img_path, mask_path, label, defect_type = self.samples[idx]

      # 1. Load RGB image (enforce 3 channels for pretrained backbone)
      image = Image.open(img_path).convert("RGB")
      if self.image_transform:
          image = self.image_transform(image)

      # 2. Load ground-truth mask (or create all-zeros mask for 'good' images)
      if mask_path is not None:
          mask = Image.open(mask_path).convert("L")
          if self.mask_transform:
              mask = self.mask_transform(mask)
      else:
          # Match transformed image height and width: [1, H, W]
          _, h, w = image.shape
          mask = torch.zeros((1, h, w), dtype=torch.float32)

      return {
          "image": image,
          "mask": mask,
          "label": torch.tensor(label, dtype=torch.long),
          "defect_type": defect_type,
          "file_path": str(img_path),
      }

```

```python
DATA_DIR = Path("data/bottle")

train_dataset = BottleDataset(
    root_dir=DATA_DIR,
    split="train",
    image_transform=image_transform,
    mask_transform=mask_transform,
)

test_dataset = BottleDataset(
    root_dir=DATA_DIR,
    split="test",
    image_transform=image_transform,
    mask_transform=mask_transform,
)

print(f"Train samples: {len(train_dataset)}")
print(f"Test samples:  {len(test_dataset)}")

# Inspect one defective test sample (index 0 is usually a defect folder like 'broken_large')
sample = test_dataset[0]
print("\n---- One defective sample ----")
print("Image shape:", sample["image"].shape, sample["image"].dtype)
print("Mask shape: ", sample["mask"].shape, sample["mask"].dtype)
print("Unique mask values:", torch.unique(sample["mask"]))  # Should be tensor([0., 1.])
print("Label & Defect:", sample["label"].item(), sample["defect_type"])

```

    Train samples: 209
    Test samples:  83
    
    ---- One defective sample ----
    Image shape: torch.Size([3, 224, 224]) torch.float32
    Mask shape:  torch.Size([1, 224, 224]) torch.float32
    Unique mask values: tensor([0., 1.])
    Label & Defect: 1 broken_large
    

### 2.2 Splitting `train_dataset` into memory bank and threshold setting

I am going to split the training dataset such that the memory bank will have 189 samples and to setup threshold 20 samples.

I am using manual seed 42, for the reproducability.

```python
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np

generator = torch.Generator().manual_seed(42)
memory_bank_dataset, threshold_dataset = random_split(
    train_dataset,
    lengths=[189, 20],
    generator=generator,
)

print(f"Memory bank: {len(memory_bank_dataset)} | Threshold: {len(threshold_dataset)} | Test: {len(test_dataset)}")

```

    Memory bank: 189 | Threshold: 20 | Test: 83
    

Checking for the masks in the dataset, to confirm that the good images have the binary `0` and defected have `1`.

```python
bad_good_masks = []
empty_defect_masks = []

for i in range(len(test_dataset)):
    sample = test_dataset[i]
    mask_sum = sample["mask"].sum().item()
    label = sample["label"].item()

    if label == 0 and mask_sum != 0:
        bad_good_masks.append((sample["file_path"], mask_sum))
    elif label == 1 and mask_sum == 0:
        empty_defect_masks.append((sample["file_path"], sample["defect_type"]))

print(f"Good images with non-zero masks: {len(bad_good_masks)}")
print(f"Defective images with empty masks after resize: {len(empty_defect_masks)}")
if empty_defect_masks:
    print("Empty defect masks:", empty_defect_masks)

```

    Good images with non-zero masks: 0
    Defective images with empty masks after resize: 0
    

### 2.3 Plotting un-normalized overlays for all three defect types

```python
def unnormalize(img_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = (img_tensor * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()

defect_types = ["broken_large", "broken_small", "contamination"]
selected_samples = {}

for i in range(len(test_dataset)):
    sample = test_dataset[i]
    dtype = sample["defect_type"]
    if dtype in defect_types and dtype not in selected_samples:
        selected_samples[dtype] = sample
    if len(selected_samples) == len(defect_types):
        break

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, dtype in zip(axes, defect_types):
    sample = selected_samples[dtype]
    img_np = unnormalize(sample["image"])
    mask_np = sample["mask"].squeeze(0).numpy()

    ax.imshow(img_np)
    masked_overlay = np.ma.masked_where(mask_np == 0, mask_np)
    ax.imshow(masked_overlay, cmap="autumn", alpha=0.55)
    ax.set_title(f"{dtype}\n{Path(sample['file_path']).name} (mask px: {int(mask_np.sum())})")
    ax.axis("off")

plt.tight_layout();

```

![png](anomaly_detection_files/anomaly_detection_24_0.png)
    

### 2.4 Creating DataLoaders

What is a DataLoader exactly?!
- To put into simple words, DataLoader acts as a bridge between our dataset and the model. DataLoader takes our data and organize it into manageable batches and delivers those batches to the model during training.

```python
import os

torch.manual_seed(42)
torch.cuda.manual_seed(42)

NUM_WORKERS = os.cpu_count()
BATCH_SIZE = 32

memory_bank_loader = DataLoader(
    dataset=memory_bank_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

threshold_loader = DataLoader(
    dataset=threshold_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

```

```python
test_batch = next(iter(test_loader))
print("Batch image shape:", test_batch["image"].shape, test_batch["image"].dtype)
print("Batch mask shape: ", test_batch["mask"].shape, test_batch["mask"].dtype)
print("Batch label shape:", test_batch["label"].shape, test_batch["label"].dtype)
print("First file path:  ", test_batch["file_path"][0])
plt.imshow(unnormalize(test_batch["image"][0]));

```

    Batch image shape: torch.Size([32, 3, 224, 224]) torch.float32
    Batch mask shape:  torch.Size([32, 1, 224, 224]) torch.float32
    Batch label shape: torch.Size([32]) torch.int64
    First file path:   data/bottle/test/broken_large/000.png
    

    
![png](anomaly_detection_files/anomaly_detection_27_1.png)
    

### 2.5 Feature extraction

```python
try:
  import torchinfo
except:
  !pip install -q torchinfo

```

```python
# Load the ResNet-50 with the weights
backbone = models.wide_resnet50_2(weights=weights).to(device)
# let's build a summary using torchinfo
from torchinfo import summary
summary(model=backbone,
        input_size=(32, 3, 224, 224), # make sure this is "input_size", not "input_shape"
        # col_names=["input_size"], # uncomment for smaller output
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"]
)

```

    Downloading: "https://download.pytorch.org/models/wide_resnet50_2-9ba9bcbe.pth" to /root/.cache/torch/hub/checkpoints/wide_resnet50_2-9ba9bcbe.pth
    

    100%|██████████| 263M/263M [00:02<00:00, 123MB/s]
    

    ========================================================================================================================
    Layer (type (var_name))                  Input Shape          Output Shape         Param #              Trainable
    ========================================================================================================================
    ResNet (ResNet)                          [32, 3, 224, 224]    [32, 1000]           --                   True
    ├─Conv2d (conv1)                         [32, 3, 224, 224]    [32, 64, 112, 112]   9,408                True
    ├─BatchNorm2d (bn1)                      [32, 64, 112, 112]   [32, 64, 112, 112]   128                  True
    ├─ReLU (relu)                            [32, 64, 112, 112]   [32, 64, 112, 112]   --                   --
    ├─MaxPool2d (maxpool)                    [32, 64, 112, 112]   [32, 64, 56, 56]     --                   --
    ├─Sequential (layer1)                    [32, 64, 56, 56]     [32, 256, 56, 56]    --                   True
    │    └─Bottleneck (0)                    [32, 64, 56, 56]     [32, 256, 56, 56]    --                   True
    │    │    └─Conv2d (conv1)               [32, 64, 56, 56]     [32, 128, 56, 56]    8,192                True
    │    │    └─BatchNorm2d (bn1)            [32, 128, 56, 56]    [32, 128, 56, 56]    256                  True
    │    │    └─ReLU (relu)                  [32, 128, 56, 56]    [32, 128, 56, 56]    --                   --
    │    │    └─Conv2d (conv2)               [32, 128, 56, 56]    [32, 128, 56, 56]    147,456              True
    │    │    └─BatchNorm2d (bn2)            [32, 128, 56, 56]    [32, 128, 56, 56]    256                  True
    │    │    └─ReLU (relu)                  [32, 128, 56, 56]    [32, 128, 56, 56]    --                   --
    │    │    └─Conv2d (conv3)               [32, 128, 56, 56]    [32, 256, 56, 56]    32,768               True
    │    │    └─BatchNorm2d (bn3)            [32, 256, 56, 56]    [32, 256, 56, 56]    512                  True
    │    │    └─Sequential (downsample)      [32, 64, 56, 56]     [32, 256, 56, 56]    16,896               True
    │    │    └─ReLU (relu)                  [32, 256, 56, 56]    [32, 256, 56, 56]    --                   --
    │    └─Bottleneck (1)                    [32, 256, 56, 56]    [32, 256, 56, 56]    --                   True
    │    │    └─Conv2d (conv1)               [32, 256, 56, 56]    [32, 128, 56, 56]    32,768               True
    │    │    └─BatchNorm2d (bn1)            [32, 128, 56, 56]    [32, 128, 56, 56]    256                  True
    │    │    └─ReLU (relu)                  [32, 128, 56, 56]    [32, 128, 56, 56]    --                   --
    │    │    └─Conv2d (conv2)               [32, 128, 56, 56]    [32, 128, 56, 56]    147,456              True
    │    │    └─BatchNorm2d (bn2)            [32, 128, 56, 56]    [32, 128, 56, 56]    256                  True
    │    │    └─ReLU (relu)                  [32, 128, 56, 56]    [32, 128, 56, 56]    --                   --
    │    │    └─Conv2d (conv3)               [32, 128, 56, 56]    [32, 256, 56, 56]    32,768               True
    │    │    └─BatchNorm2d (bn3)            [32, 256, 56, 56]    [32, 256, 56, 56]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 56, 56]    [32, 256, 56, 56]    --                   --
    │    └─Bottleneck (2)                    [32, 256, 56, 56]    [32, 256, 56, 56]    --                   True
    │    │    └─Conv2d (conv1)               [32, 256, 56, 56]    [32, 128, 56, 56]    32,768               True
    │    │    └─BatchNorm2d (bn1)            [32, 128, 56, 56]    [32, 128, 56, 56]    256                  True
    │    │    └─ReLU (relu)                  [32, 128, 56, 56]    [32, 128, 56, 56]    --                   --
    │    │    └─Conv2d (conv2)               [32, 128, 56, 56]    [32, 128, 56, 56]    147,456              True
    │    │    └─BatchNorm2d (bn2)            [32, 128, 56, 56]    [32, 128, 56, 56]    256                  True
    │    │    └─ReLU (relu)                  [32, 128, 56, 56]    [32, 128, 56, 56]    --                   --
    │    │    └─Conv2d (conv3)               [32, 128, 56, 56]    [32, 256, 56, 56]    32,768               True
    │    │    └─BatchNorm2d (bn3)            [32, 256, 56, 56]    [32, 256, 56, 56]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 56, 56]    [32, 256, 56, 56]    --                   --
    ├─Sequential (layer2)                    [32, 256, 56, 56]    [32, 512, 28, 28]    --                   True
    │    └─Bottleneck (0)                    [32, 256, 56, 56]    [32, 512, 28, 28]    --                   True
    │    │    └─Conv2d (conv1)               [32, 256, 56, 56]    [32, 256, 56, 56]    65,536               True
    │    │    └─BatchNorm2d (bn1)            [32, 256, 56, 56]    [32, 256, 56, 56]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 56, 56]    [32, 256, 56, 56]    --                   --
    │    │    └─Conv2d (conv2)               [32, 256, 56, 56]    [32, 256, 28, 28]    589,824              True
    │    │    └─BatchNorm2d (bn2)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv3)               [32, 256, 28, 28]    [32, 512, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn3)            [32, 512, 28, 28]    [32, 512, 28, 28]    1,024                True
    │    │    └─Sequential (downsample)      [32, 256, 56, 56]    [32, 512, 28, 28]    132,096              True
    │    │    └─ReLU (relu)                  [32, 512, 28, 28]    [32, 512, 28, 28]    --                   --
    │    └─Bottleneck (1)                    [32, 512, 28, 28]    [32, 512, 28, 28]    --                   True
    │    │    └─Conv2d (conv1)               [32, 512, 28, 28]    [32, 256, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn1)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv2)               [32, 256, 28, 28]    [32, 256, 28, 28]    589,824              True
    │    │    └─BatchNorm2d (bn2)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv3)               [32, 256, 28, 28]    [32, 512, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn3)            [32, 512, 28, 28]    [32, 512, 28, 28]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 28, 28]    [32, 512, 28, 28]    --                   --
    │    └─Bottleneck (2)                    [32, 512, 28, 28]    [32, 512, 28, 28]    --                   True
    │    │    └─Conv2d (conv1)               [32, 512, 28, 28]    [32, 256, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn1)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv2)               [32, 256, 28, 28]    [32, 256, 28, 28]    589,824              True
    │    │    └─BatchNorm2d (bn2)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv3)               [32, 256, 28, 28]    [32, 512, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn3)            [32, 512, 28, 28]    [32, 512, 28, 28]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 28, 28]    [32, 512, 28, 28]    --                   --
    │    └─Bottleneck (3)                    [32, 512, 28, 28]    [32, 512, 28, 28]    --                   True
    │    │    └─Conv2d (conv1)               [32, 512, 28, 28]    [32, 256, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn1)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv2)               [32, 256, 28, 28]    [32, 256, 28, 28]    589,824              True
    │    │    └─BatchNorm2d (bn2)            [32, 256, 28, 28]    [32, 256, 28, 28]    512                  True
    │    │    └─ReLU (relu)                  [32, 256, 28, 28]    [32, 256, 28, 28]    --                   --
    │    │    └─Conv2d (conv3)               [32, 256, 28, 28]    [32, 512, 28, 28]    131,072              True
    │    │    └─BatchNorm2d (bn3)            [32, 512, 28, 28]    [32, 512, 28, 28]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 28, 28]    [32, 512, 28, 28]    --                   --
    ├─Sequential (layer3)                    [32, 512, 28, 28]    [32, 1024, 14, 14]   --                   True
    │    └─Bottleneck (0)                    [32, 512, 28, 28]    [32, 1024, 14, 14]   --                   True
    │    │    └─Conv2d (conv1)               [32, 512, 28, 28]    [32, 512, 28, 28]    262,144              True
    │    │    └─BatchNorm2d (bn1)            [32, 512, 28, 28]    [32, 512, 28, 28]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 28, 28]    [32, 512, 28, 28]    --                   --
    │    │    └─Conv2d (conv2)               [32, 512, 28, 28]    [32, 512, 14, 14]    2,359,296            True
    │    │    └─BatchNorm2d (bn2)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv3)               [32, 512, 14, 14]    [32, 1024, 14, 14]   524,288              True
    │    │    └─BatchNorm2d (bn3)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─Sequential (downsample)      [32, 512, 28, 28]    [32, 1024, 14, 14]   526,336              True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    │    └─Bottleneck (1)                    [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   True
    │    │    └─Conv2d (conv1)               [32, 1024, 14, 14]   [32, 512, 14, 14]    524,288              True
    │    │    └─BatchNorm2d (bn1)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv2)               [32, 512, 14, 14]    [32, 512, 14, 14]    2,359,296            True
    │    │    └─BatchNorm2d (bn2)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv3)               [32, 512, 14, 14]    [32, 1024, 14, 14]   524,288              True
    │    │    └─BatchNorm2d (bn3)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    │    └─Bottleneck (2)                    [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   True
    │    │    └─Conv2d (conv1)               [32, 1024, 14, 14]   [32, 512, 14, 14]    524,288              True
    │    │    └─BatchNorm2d (bn1)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv2)               [32, 512, 14, 14]    [32, 512, 14, 14]    2,359,296            True
    │    │    └─BatchNorm2d (bn2)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv3)               [32, 512, 14, 14]    [32, 1024, 14, 14]   524,288              True
    │    │    └─BatchNorm2d (bn3)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    │    └─Bottleneck (3)                    [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   True
    │    │    └─Conv2d (conv1)               [32, 1024, 14, 14]   [32, 512, 14, 14]    524,288              True
    │    │    └─BatchNorm2d (bn1)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv2)               [32, 512, 14, 14]    [32, 512, 14, 14]    2,359,296            True
    │    │    └─BatchNorm2d (bn2)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv3)               [32, 512, 14, 14]    [32, 1024, 14, 14]   524,288              True
    │    │    └─BatchNorm2d (bn3)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    │    └─Bottleneck (4)                    [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   True
    │    │    └─Conv2d (conv1)               [32, 1024, 14, 14]   [32, 512, 14, 14]    524,288              True
    │    │    └─BatchNorm2d (bn1)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv2)               [32, 512, 14, 14]    [32, 512, 14, 14]    2,359,296            True
    │    │    └─BatchNorm2d (bn2)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv3)               [32, 512, 14, 14]    [32, 1024, 14, 14]   524,288              True
    │    │    └─BatchNorm2d (bn3)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    │    └─Bottleneck (5)                    [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   True
    │    │    └─Conv2d (conv1)               [32, 1024, 14, 14]   [32, 512, 14, 14]    524,288              True
    │    │    └─BatchNorm2d (bn1)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv2)               [32, 512, 14, 14]    [32, 512, 14, 14]    2,359,296            True
    │    │    └─BatchNorm2d (bn2)            [32, 512, 14, 14]    [32, 512, 14, 14]    1,024                True
    │    │    └─ReLU (relu)                  [32, 512, 14, 14]    [32, 512, 14, 14]    --                   --
    │    │    └─Conv2d (conv3)               [32, 512, 14, 14]    [32, 1024, 14, 14]   524,288              True
    │    │    └─BatchNorm2d (bn3)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    ├─Sequential (layer4)                    [32, 1024, 14, 14]   [32, 2048, 7, 7]     --                   True
    │    └─Bottleneck (0)                    [32, 1024, 14, 14]   [32, 2048, 7, 7]     --                   True
    │    │    └─Conv2d (conv1)               [32, 1024, 14, 14]   [32, 1024, 14, 14]   1,048,576            True
    │    │    └─BatchNorm2d (bn1)            [32, 1024, 14, 14]   [32, 1024, 14, 14]   2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 14, 14]   [32, 1024, 14, 14]   --                   --
    │    │    └─Conv2d (conv2)               [32, 1024, 14, 14]   [32, 1024, 7, 7]     9,437,184            True
    │    │    └─BatchNorm2d (bn2)            [32, 1024, 7, 7]     [32, 1024, 7, 7]     2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 7, 7]     [32, 1024, 7, 7]     --                   --
    │    │    └─Conv2d (conv3)               [32, 1024, 7, 7]     [32, 2048, 7, 7]     2,097,152            True
    │    │    └─BatchNorm2d (bn3)            [32, 2048, 7, 7]     [32, 2048, 7, 7]     4,096                True
    │    │    └─Sequential (downsample)      [32, 1024, 14, 14]   [32, 2048, 7, 7]     2,101,248            True
    │    │    └─ReLU (relu)                  [32, 2048, 7, 7]     [32, 2048, 7, 7]     --                   --
    │    └─Bottleneck (1)                    [32, 2048, 7, 7]     [32, 2048, 7, 7]     --                   True
    │    │    └─Conv2d (conv1)               [32, 2048, 7, 7]     [32, 1024, 7, 7]     2,097,152            True
    │    │    └─BatchNorm2d (bn1)            [32, 1024, 7, 7]     [32, 1024, 7, 7]     2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 7, 7]     [32, 1024, 7, 7]     --                   --
    │    │    └─Conv2d (conv2)               [32, 1024, 7, 7]     [32, 1024, 7, 7]     9,437,184            True
    │    │    └─BatchNorm2d (bn2)            [32, 1024, 7, 7]     [32, 1024, 7, 7]     2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 7, 7]     [32, 1024, 7, 7]     --                   --
    │    │    └─Conv2d (conv3)               [32, 1024, 7, 7]     [32, 2048, 7, 7]     2,097,152            True
    │    │    └─BatchNorm2d (bn3)            [32, 2048, 7, 7]     [32, 2048, 7, 7]     4,096                True
    │    │    └─ReLU (relu)                  [32, 2048, 7, 7]     [32, 2048, 7, 7]     --                   --
    │    └─Bottleneck (2)                    [32, 2048, 7, 7]     [32, 2048, 7, 7]     --                   True
    │    │    └─Conv2d (conv1)               [32, 2048, 7, 7]     [32, 1024, 7, 7]     2,097,152            True
    │    │    └─BatchNorm2d (bn1)            [32, 1024, 7, 7]     [32, 1024, 7, 7]     2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 7, 7]     [32, 1024, 7, 7]     --                   --
    │    │    └─Conv2d (conv2)               [32, 1024, 7, 7]     [32, 1024, 7, 7]     9,437,184            True
    │    │    └─BatchNorm2d (bn2)            [32, 1024, 7, 7]     [32, 1024, 7, 7]     2,048                True
    │    │    └─ReLU (relu)                  [32, 1024, 7, 7]     [32, 1024, 7, 7]     --                   --
    │    │    └─Conv2d (conv3)               [32, 1024, 7, 7]     [32, 2048, 7, 7]     2,097,152            True
    │    │    └─BatchNorm2d (bn3)            [32, 2048, 7, 7]     [32, 2048, 7, 7]     4,096                True
    │    │    └─ReLU (relu)                  [32, 2048, 7, 7]     [32, 2048, 7, 7]     --                   --
    ├─AdaptiveAvgPool2d (avgpool)            [32, 2048, 7, 7]     [32, 2048, 1, 1]     --                   --
    ├─Linear (fc)                            [32, 2048]           [32, 1000]           2,049,000            True
    ========================================================================================================================
    Total params: 68,883,240
    Trainable params: 68,883,240
    Non-trainable params: 0
    Total mult-adds (Units.GIGABYTES): 364.74
    ========================================================================================================================
    Input size (MB): 19.27
    Forward/backward pass size (MB): 7373.32
    Params size (MB): 275.53
    Estimated Total Size (MB): 7668.12
    ========================================================================================================================

```python
# set the model to eval mode
backbone.eval()
# freeze the base weights
for param in backbone.parameters():
  param.requires_grad = False

print(f"Loaded WideResNet-50-2 on {device} | Training mode: {backbone.training}")

```

    Loaded WideResNet-50-2 on cuda | Training mode: False
    

```python
import torch.nn.functional as F
from torchvision.models.feature_extraction import create_feature_extractor

feature_extractor = create_feature_extractor(
    backbone,
    return_nodes={
        "layer2": "layer2",
        "layer3": "layer3",
    }
).to(device)
feature_extractor.eval()

@torch.inference_mode()
def extract_patch_embeddings(images: torch.Tensor) -> torch.Tensor:
    """
    Extracts local neighborhood-aware patch embeddings from layer2 and layer3.

    Args:
        images: Batch of images [B, 3, 224, 224]
    Returns:
        patches: Flattened patch embeddings [B * 28 * 28, 1536]
    """
    images = images.to(device)

    # 2. Extract layer2 [B, 512, 28, 28] and layer3 [B, 1024, 14, 14]
    features = feature_extractor(images)
    feat_l2 = features["layer2"]
    feat_l3 = features["layer3"]

    # 3. Apply 3x3 average pooling (stride=1, padding=1) so each patch captures local context
    feat_l2 = F.avg_pool2d(feat_l2, kernel_size=3, stride=1, padding=1)
    feat_l3 = F.avg_pool2d(feat_l3, kernel_size=3, stride=1, padding=1)

    # 4. Upsample layer3 [14x14] to match layer2's spatial size [28x28]
    feat_l3_up = F.interpolate(
        feat_l3,
        size=feat_l2.shape[-2:],  # (28, 28)
        mode="bilinear",
        align_corners=False
    )

    # 5. Concatenate along channel dimension -> [B, 1536, 28, 28] (512 + 1024 = 1536)
    combined = torch.cat([feat_l2, feat_l3_up], dim=1)

    # 6. Reshape to [number_of_patches, channels] -> [B * 784, 1536]
    b, c, h, w = combined.shape
    patches = combined.permute(0, 2, 3, 1).reshape(b * h * w, c)

    return patches

```

Expected:
- input batch shape: [32, 3, 224, 224]
- output batch shape: [25088, 1536] (32 * 28 * 28)

```python
# Verifying shapes on one batch
sample_batch = next(iter(memory_bank_loader))
sample_patches = extract_patch_embeddings(sample_batch["image"])

print("Input batch shape: ", sample_batch["image"].shape)   # [32, 3, 224, 224]
print("Output patch shape:", sample_patches.shape)          # [25088, 1536]  (32 * 28 * 28 = 25088)

```

    Input batch shape:  torch.Size([32, 3, 224, 224])
    Output patch shape: torch.Size([25088, 1536])
    

Phewwww, all that, and the model haven't seen a bottle yet. Time for coffee.

In PatchCore, building the memory bank creates a reference catalog of every normal visual pattern across these 189 good bottles and greedy coreset selection compresses that catalog so inference is fast without losing rare normal details.

Why build the full memory bank?!
- Each of the 189 bottle images produces (28 * 28 = 784) local patches, total patches = 784 * 189 = 148,176.
- At test time, patchcore detects anomalies by measuring how far a test image's patches are from the closest normal patches in this bank.

Why shrink with greedy coreset selection?!
- Comparing every patch among the 148,176 reference patches is slow and most bottle patches are nearly identical duplicates. Random sampling would keep mostly common background patches and risk dropping rare normal features, causing false alarms.
- Greedy coreset selection iteratively picks whichever patch is the farthest from all already selected patches which gurantees broad coverage across both common and rare normal patterns using just 10% of the patches.

Back to coding...

### 2.6 Building memory bank, coreset shrink and saving the model

```python
from tqdm.auto import tqdm

# 1. Building the full memory bank
patch_list = []

for batch in tqdm(memory_bank_loader, desc="Extracting normal patches"):
  patches = extract_patch_embeddings(batch["image"])
  patch_list.append(patches.cpu())

memory_bank = torch.cat(patch_list, dim=0)

mem_gb = memory_bank.numel() * memory_bank.element_size() / (1024 ** 3)
print(f"Full memory bank shape: {memory_bank.shape} | Size: {mem_gb:.2f} GB")

```

    Extracting normal patches:   0%|          | 0/6 [00:00<?, ?it/s]

    Full memory bank shape: torch.Size([148176, 1536]) | Size: 0.85 GB
    

```python
# 2. Greedy coreset subsampling
@torch.inference_mode()
def greedy_coreset_selection(
    features: torch.Tensor,
    sampling_ratio: float = 0.10,
    seed: int = 42,
    use_gpu: bool = True,
) -> torch.Tensor:
  """
  Selects a maximally spread-out subset of patch embeddings (k-center greedy).
  """
  num_samples = features.shape[0]
  target_size = max(1, int(num_samples * sampling_ratio))

  compute_device = device if (use_gpu and torch.cuda.is_available()) else torch.device("cpu")
  data = features.to(compute_device)

  ## 1. Pick one random patch to start using your seeded generator
  gen = torch.Generator(device="cpu").manual_seed(seed)
  first_idx = torch.randint(0, num_samples, (1,), generator=gen).item()

  selected_indices = [first_idx]

  ## 2. Compute every patch's Euclidean distance to the first chosen patch
  # shape: [num_samples]
  min_distances = torch.cdist(data, data[first_idx : first_idx + 1]).squeeze(1)

  ## 3. Repeat until we reach target_size
  for _ in tqdm(range(1, target_size), desc=f"Greedy Coreset ({target_size} patches)"):
      # Select the patch that is farthest from everything chosen so far
      farthest_idx = torch.argmax(min_distances).item()
      selected_indices.append(farthest_idx)

      # Compute distance from all patches to this newly selected patch
      new_distances = torch.cdist(data, data[farthest_idx : farthest_idx + 1]).squeeze(1)

      # Update each patch's distance to its NEAREST chosen patch
      min_distances = torch.minimum(min_distances, new_distances)

  selected_indices = torch.tensor(selected_indices, dtype=torch.long)
  return features[selected_indices].cpu()

coreset_bank = greedy_coreset_selection(memory_bank, sampling_ratio=0.10, seed=42)

coreset_mb = coreset_bank.numel() * coreset_bank.element_size() / (1024 ** 2)
print(f"Coreset Memory Bank shape: {coreset_bank.shape} | Size: {coreset_mb:.2f} MB")

```

    Greedy Coreset (14817 patches):   0%|          | 0/14816 [00:00<?, ?it/s]

    Coreset Memory Bank shape: torch.Size([14817, 1536]) | Size: 86.82 MB
    

```python
# Saving it to the disk
SAVE_DIR = Path("artifacts")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
coreset_path = SAVE_DIR / "bottle_coreset_bank.pth"

torch.save(
    {
        "coreset_bank": coreset_bank,
        "sampling_ratio": 0.10,
        "seed": 42,
        "backbone": "wide_resnet50_2",
    },
    coreset_path,
)
print(f"Saved coreset memory bank to: {coreset_path}")

```

    Saved coreset memory bank to: artifacts/bottle_coreset_bank.pth
    

```python
checkpoint = torch.load("artifacts/bottle_coreset_bank.pth", map_location=device)
coreset_bank = checkpoint["coreset_bank"]
print("Loaded coreset shape:", coreset_bank.shape)

```

    Loaded coreset shape: torch.Size([14817, 1536])
    

## 3. Scoring test images and generating anomaly heatmaps

Now that we have the compressed memory bank of normal bottle patcehs, we are ready to actually detect the defects.

At inference time, PatchCore works on a simple geometric intution: a normal patch will sit very close to at least one patch in our memory bank, while a defective patch will sit far away from everything in the bank.

### 3.1 How a single image gets scored
1. Extract patch features.
2. Compute pairwise distances.
3. Nearest Neighbor distance per patch.
4. Image level anomaly score (taking the maximum across all the patches).

### 3.2 Turning 784 patch scores into a 224 × 224 heatmap
A flat list of 784 numbers will tell us that a bottle is broken but not where. Because those 784 patches come from 28 * 28 spatial grid, we can turn them into visual localization map in three steps:
1. Reshape 784 patch scorews back to a spatial grid of [1, 1, 28, 28].
2. Upsample the grid to [1, 1, 224, 224] using **n=bilinear interpolation** so that it matches the input dimensions.
3. Apply gaussian blur to smooth out the blocky 28 x 28 grid transitions into a clean, continuous heatmap.

Now, let's write a helper function to score and plot the heatmap...

```python
from torchvision.transforms.v2 import functional as TF

```

```python
coreset_bank = coreset_bank.to(device)
@torch.inference_mode()
def score_image(image_tensor: torch.Tensor, memory_bank: torch.Tensor):
    """
    Scores a single image tensor [3, 224, 224] against the coreset memory bank.

    Returns:
        image_score (float): Maximum patch anomaly distance.
        heatmap (np.ndarray): Smoothed 2D anomaly map of shape.
    """
    # Add batch dimension -> [1, 3, 224, 224]
    img_batch = image_tensor.unsqueeze(0).to(device)

    # 1. Extract patch features -> [784, 1536]
    patches = extract_patch_embeddings(img_batch)

    # 2. Compute distance from each patch to every vector in the memory bank -> [784, N_coreset]
    distances = torch.cdist(patches, memory_bank)

    # 3. Minimum distance for each patch -> [784]
    min_patch_scores, _ = torch.min(distances, dim=1)

    # 4. Image-level score is the maximum patch anomaly score
    image_score = torch.max(min_patch_scores).item()

    # 5. Build the 224x224 spatial heatmap
    score_map = min_patch_scores.reshape(1, 1, 28, 28)
    upsampled_map = F.interpolate(
        score_map,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    # Smooth with Gaussian blur (kernel_size=25 covers +/- 3*sigma for sigma=4.0)
    smoothed_map = TF.gaussian_blur(upsampled_map, kernel_size=[25, 25], sigma=[4.0, 4.0])
    heatmap = smoothed_map.squeeze().cpu().numpy()  # [224, 224]

    return image_score, heatmap

```

### 3.3 Sanity check

Before scoring the entire test set, let's visually inspect four examples: one good bottl  and one from each of the three defect categories.

When plotting multiple heatmaps side by side always share a global vmin and vmax color scale across all four plots.

```python
# Pick one sample from each category in test_dataset
target_categories = ["good", "broken_large", "broken_small", "contamination"]
vis_samples = {}

for i in range(len(test_dataset)):
    sample = test_dataset[i]
    cat = sample["defect_type"]
    if cat in target_categories and cat not in vis_samples:
        vis_samples[cat] = sample
    if len(vis_samples) == len(target_categories):
        break

# Score all 4 samples first so we can compute a shared (vmin, vmax) color scale
vis_results = []
for cat in target_categories:
    sample = vis_samples[cat]
    score, heatmap = score_image(sample["image"], coreset_bank)
    vis_results.append((cat, sample, score, heatmap))

global_vmin = min(r[3].min() for r in vis_results)
global_vmax = max(r[3].max() for r in vis_results)

# Plot Image | Ground-Truth Mask | Predicted Heatmap
fig, axes = plt.subplots(len(target_categories), 3, figsize=(12, 20))

for row_idx, (cat, sample, score, heatmap) in enumerate(vis_results):
    img_np = unnormalize(sample["image"])
    mask_np = sample["mask"].squeeze(0).numpy()

    # Column 1: Original Input Image
    axes[row_idx, 0].imshow(img_np)
    axes[row_idx, 0].set_title(f"Category: {cat}\nImage Score: {score:.3f}", fontweight="bold")
    axes[row_idx, 0].axis("off")

    # Column 2: Ground-Truth Defect Mask
    axes[row_idx, 1].imshow(mask_np, cmap="gray", vmin=0, vmax=1)
    axes[row_idx, 1].set_title("Ground-Truth Mask")
    axes[row_idx, 1].axis("off")

    # Column 3: Predicted Anomaly Heatmap (shared color scale!)
    im = axes[row_idx, 2].imshow(heatmap, cmap="jet", vmin=global_vmin, vmax=global_vmax)
    axes[row_idx, 2].set_title("Anomaly Heatmap")
    axes[row_idx, 2].axis("off")

# Add a single shared colorbar on the right
fig.colorbar(im, ax=axes[:, 2], fraction=0.046, pad=0.04, label="Patch Anomaly Distance")
plt.suptitle("PatchCore Qualitative Inspection (Shared Color Scale)", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

```

    /tmp/ipykernel_340/2798499790.py:48: UserWarning: This figure includes Axes that are not compatible with tight_layout, so results might be incorrect.
      plt.tight_layout()
    

    
![png](anomaly_detection_files/anomaly_detection_45_1.png)
    

The `good` bottle image shows noticeably lower score than any of others and the heatmap stays cool (dark blue) across the entire bottle.

The hotspots in the three defect rows show high scores and the defected regions are shown in the heatmap and we can see by the gorund-truth white patches as well.

### 3.4 Scoring all 83 test images

```python
from tqdm.auto import tqdm

all_image_scores = []
all_labels = []
all_heatmaps = []
all_masks = []
all_defect_types = []
all_file_paths = []

for i in tqdm(range(len(test_dataset)), desc="Scoring all test images"):
    sample = test_dataset[i]
    score, heatmap = score_image(sample["image"], coreset_bank)

    all_image_scores.append(score)
    all_labels.append(sample["label"].item())
    all_heatmaps.append(heatmap)
    all_masks.append(sample["mask"].squeeze(0).numpy())
    all_defect_types.append(sample["defect_type"])
    all_file_paths.append(sample["file_path"])

# Convert lists to clean NumPy arrays for Step 7 metrics
test_scores = np.array(all_image_scores)   # [83]
test_labels = np.array(all_labels)         # [83]
test_heatmaps = np.array(all_heatmaps)     # [83, 224, 224]
test_masks = np.array(all_masks)           # [83, 224, 224]

print(f"Scored {len(test_scores)} test images successfully.")
print(f"Mean score (Good):      {test_scores[test_labels == 0].mean():.3f}")
print(f"Mean score (Defective): {test_scores[test_labels == 1].mean():.3f}")

```

    Scoring all test images:   0%|          | 0/83 [00:00<?, ?it/s]

    Scored 83 test images successfully.
    Mean score (Good):      10.299
    Mean score (Defective): 23.935
    

## 4. Calibrating the threshold and evaluating performance

Now that we have anomaly scores and pixel-level heatmaps for all 83 test images, we need to answer two questions:

1. Where do we draw the line between a normal and a defected bottle in production?

2. How well does our model seperate defects from normal variation across both entire images and individual pixels?

### 4.1 Setting up the decision threshold

In an unsupervised industrial setting, we don't have defective images during training to tune a classifier boundary. Instead, we use the 20 good training images we held out back in step 2.

We score those 20 normal bottles using the exact same `score_image` function and take the 99th percentile of their anomaly scores.

```python
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)
from scipy import ndimage
import matplotlib.pyplot as plt

# 1. Score the 20 held-out good validation images
val_scores = []
for i in range(len(threshold_dataset)):
    sample = threshold_dataset[i]
    score, _ = score_image(sample["image"], coreset_bank)
    val_scores.append(score)

val_scores = np.array(val_scores)

# 2. Take the 99th percentile as our locked decision threshold
threshold = np.percentile(val_scores, 99)
print(f"Held-out validation scores (20 good images): min={val_scores.min():.3f}, max={val_scores.max():.3f}")
print(f"Locked 99th-percentile threshold: {threshold:.3f}")

```

    Held-out validation scores (20 good images): min=8.461, max=12.705
    Locked 99th-percentile threshold: 12.588
    

### 4.2 Measuring performance: image AUROC, pixel AUROC, and PRO

Before applying our binary threshold, we evaluate threshold-independant ranking metrics used across industrial anomaly detection benchmarks:
- Image-level AUROC
- Pixel-level AUROC
- PRO (Per Region Overlap)

```python
# 1. Image-level AUROC
image_auroc = roc_auc_score(test_labels, test_scores)

# 2. Pixel-level AUROC (flatten all 83 x 224 × 224 maps)
flat_masks = (test_masks > 0.5).astype(np.uint8).ravel()
flat_heatmaps = test_heatmaps.ravel()
pixel_auroc = roc_auc_score(flat_masks, flat_heatmaps)

# 3. PRO (Per-Region Overlap up to 30% FPR)
def compute_pro_score(masks: np.ndarray, heatmaps: np.ndarray, max_fpr: float = 0.3, num_thresholds: int = 200) -> float:
    """
    Computes normalized Area Under the Per-Region Overlap (PRO) curve up to max_fpr.
    """
    binary_masks = (masks > 0.5).astype(np.uint8)

    # Pre-label every connected defect component across all test images
    labeled_regions = []
    for idx in range(len(binary_masks)):
        labeled_map, num_features = ndimage.label(binary_masks[idx])
        for region_id in range(1, num_features + 1):
            region_mask = (labeled_map == region_id)
            labeled_regions.append((idx, region_mask, region_mask.sum()))

    # Sweep thresholds from min to max heatmap score
    min_th, max_th = heatmaps.min(), heatmaps.max()
    thresholds = np.linspace(min_th, max_th, num_thresholds)

    total_bg_pixels = (binary_masks == 0).sum()
    fprs = []
    pros = []

    for th in thresholds:
        preds = (heatmaps >= th).astype(np.uint8)

        # False Positive Rate on normal background pixels
        fp = np.logical_and(preds == 1, binary_masks == 0).sum()
        fpr = fp / total_bg_pixels

        # Average overlap across every individual defect region
        region_overlaps = []
        for img_idx, region_mask, region_area in labeled_regions:
            intersection = np.logical_and(preds[img_idx] == 1, region_mask).sum()
            region_overlaps.append(intersection / region_area)

        fprs.append(fpr)
        pros.append(np.mean(region_overlaps))

    # Sort by increasing FPR
    fprs = np.array(fprs)
    pros = np.array(pros)
    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]

    # Restrict to [0, max_fpr] and integrate using trapezoidal rule
    valid = fprs <= max_fpr
    fprs_clipped = np.append(fprs[valid], max_fpr)
    pros_clipped = np.append(pros[valid], np.interp(max_fpr, fprs, pros))

    pro_auc = np.trapezoid(pros_clipped, fprs_clipped) / max_fpr
    return float(pro_auc)

pro_score = compute_pro_score(test_masks, test_heatmaps, max_fpr=0.3)

print(f"Image-level AUROC: {image_auroc:.4f}")
print(f"Pixel-level AUROC: {pixel_auroc:.4f}")
print(f"PRO Score (0.3):   {pro_score:.4f}")

```

    Image-level AUROC: 1.0000
    Pixel-level AUROC: 0.9861
    PRO Score (0.3):   0.9382
    

### 4.3 Threshold classification report and confusion matrix

Now let's apply 99% th threshold to see how many bottles are flagged correctly in practice.

```python
# Apply our locked threshold
test_preds = (test_scores >= threshold).astype(int)

precision = precision_score(test_labels, test_preds)
recall = recall_score(test_labels, test_preds)
f1 = f1_score(test_labels, test_preds)
cm = confusion_matrix(test_labels, test_preds)

print(f"--- Results at Threshold = {threshold:.3f} ---")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)

```

    --- Results at Threshold = 12.588 ---
    Precision: 0.9844
    Recall:    1.0000
    F1 Score:  0.9921
    
    Confusion Matrix:
    [[19  1]
     [ 0 63]]
    

This shows that 82 bottles flagged correctly and only 1 bottle have been flagged falsely.

### 4.4 Visualization

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bins = np.linspace(test_scores.min(), test_scores.max(), 16)

axes[0].hist(
    test_scores[test_labels == 0],
    bins=bins,
    alpha=0.7,
    color="#2b8cbe",
    label="Good (Normal)"
)

axes[0].hist(
    test_scores[test_labels == 1],
    bins=bins,
    alpha=0.7,
    color="#e34a33",
    label="Defective (Anomaly)"
)

axes[0].axvline(
    threshold,
    color="black",
    linestyle="--",
    linewidth=2,
    label=f"99th Pct Threshold ({threshold:.2f})"
)

axes[0].set_title("Anomaly Score Distribution (Test Set)", fontweight="bold")
axes[0].set_xlabel("Image Anomaly Score (Max Patch Distance)")
axes[0].set_ylabel("Number of Images")
axes[0].legend()
axes[0].grid(alpha=0.25)

fpr, tpr, _ = roc_curve(test_labels, test_scores)

axes[1].plot(
    fpr,
    tpr,
    color="#2ca25f",
    linewidth=2.5,
    label=f"Image ROC (AUROC = {image_auroc:.4f})"
)

axes[1].plot(
    [0, 1],
    [0, 1],
    color="gray",
    linestyle=":",
    label="Random Classifier"
)

axes[1].set_title("Image-Level ROC Curve", fontweight="bold")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.show()

false_negatives = np.where((test_labels == 1) & (test_preds == 0))[0]
false_positives = np.where((test_labels == 0) & (test_preds == 1))[0]

error_indices = list(false_negatives) + list(false_positives)

if len(error_indices) == 0:
    print("Zero misclassifications at this threshold! Every good and defective bottle was classified accurately.")
else:
    print(f"Found {len(false_negatives)} missed defect(s) and {len(false_positives)} false alarm(s).")

    fig, axes = plt.subplots(
        len(error_indices),
        3,
        figsize=(12, 4 * len(error_indices))
    )

    if len(error_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    vmin, vmax = test_heatmaps.min(), test_heatmaps.max()

    for row_idx, idx in enumerate(error_indices):
        sample = test_dataset[idx]

        error_tag = "MISSED DEFECT (FN)" if test_labels[idx] == 1 else "FALSE ALARM (FP)"

        img_np = unnormalize(sample["image"])

        axes[row_idx, 0].imshow(img_np)
        axes[row_idx, 0].set_title(
            f"{error_tag}\n{sample['defect_type']} | {Path(sample['file_path']).name}\nScore: {test_scores[idx]:.3f} (Th: {threshold:.3f})",
            fontweight="bold",
            color="#b30000"
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(
            test_masks[idx],
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[row_idx, 1].set_title("Ground-Truth Mask")
        axes[row_idx, 1].axis("off")

        im = axes[row_idx, 2].imshow(
            test_heatmaps[idx],
            cmap="jet",
            vmin=vmin,
            vmax=vmax
        )
        axes[row_idx, 2].set_title("Predicted Heatmap")
        axes[row_idx, 2].axis("off")

    fig.colorbar(
        im,
        ax=axes[:, 2],
        fraction=0.046,
        pad=0.04,
        label="Patch Anomaly Distance"
    )

    plt.tight_layout()
    plt.show()

```

![png](anomaly_detection_files/anomaly_detection_55_0.png)
    

    Found 0 missed defect(s) and 1 false alarm(s).
    

    /tmp/ipykernel_340/2655640746.py:125: UserWarning: This figure includes Axes that are not compatible with tight_layout, so results might be incorrect.
      plt.tight_layout()
    

    
![png](anomaly_detection_files/anomaly_detection_55_3.png)
    

## 5. Experiments

### 5.1 Experiment 1: 1% greedy vs. 1% random

Prediction: Greedy will dominate in every metric (Image AUROC, pixel AUROC and PRO).

Now, we should build the greedy bank with 1% (1481) patches and build the random bank by picking 1481 patches randomly from the full 148,176 patches without replacement and with seed 42. Then we have to evaluate both with the 20 held out images.

```python
K = int(len(memory_bank) * 0.01)   # 1481

greedy_1_bank = coreset_bank[:K]

def random_bank(seed):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(memory_bank), generator=gen)[:K]
    return memory_bank[idx]

```

```python
# evaluation helper function
import time

def evaluate_bank(bank):
    bank = bank.to(device)

    # Threshold is recomputed for every bank
    val = [score_image(s["image"], bank)[0] for s in threshold_dataset]
    th = np.percentile(val, 99)

    score_image(test_dataset[0]["image"], bank)   # warm-up

    scores, maps, times = [], [], []
    for i in range(len(test_dataset)):
        image = test_dataset[i]["image"]           # loading isn't timed
        start = time.perf_counter()
        score, heatmap = score_image(image, bank)  # .item()/.cpu() wait for the GPU
        times.append(time.perf_counter() - start)
        scores.append(score)
        maps.append(heatmap)

    scores, maps = np.array(scores), np.stack(maps)
    preds = scores >= th

    return {
        "bank_size": len(bank),
        "image_auroc": roc_auc_score(test_labels, scores),
        "pixel_auroc": roc_auc_score((test_masks > 0.5).ravel(), maps.ravel()),
        "pro": compute_pro_score(test_masks, maps),
        "threshold": th,
        "false_pos": int((preds & (test_labels == 0)).sum()),
        "missed": int((~preds & (test_labels == 1)).sum()),
        "ms_per_image": 1000 * np.mean(times),
    }

```

Let's run the experiment now

```python
import pandas as pd

banks = {
    "greedy_10": coreset_bank,
    "greedy_1": greedy_1_bank,
    "random_1_seed42": random_bank(42),
    "random_1_seed0": random_bank(0),
    "random_1_seed7": random_bank(7),
}

results = pd.DataFrame(
    {name: evaluate_bank(bank) for name, bank in banks.items()}
).T
results.round(4)

```

| configuration     | bank_size     | image_auroc     | pixel_auroc     | pro      | threshold     | false_pos     | missed     | ms_per_image     |
| ----------------- | ------------- | --------------- | --------------- | -------- | ------------- | ------------- | ---------- | ---------------- |
| greedy_10         | 14817         | 1               | 0.9861          | 0.9382   | 12.5876       | 1             | 0          | 20.859           |
| greedy_1          | 1481          | 1               | 0.9858          | 0.9393   | 13.6282       | 0             | 0          | 15.2082          |
| random_1_seed42   | 1481          | 0.996           | 0.9858          | 0.9413   | 18.6153       | 1             | 3          | 15.3008          |
| random_1_seed0    | 1481          | 0.9976          | 0.9859          | 0.9426   | 17.0385       | 1             | 1          | 15.0666          |
| random_1_seed7    | 1481          | 1               | 0.9863          | 0.9441   | 17.3694       | 0             | 2          | 15.1712          |

As I expected, shrinking the bank 10× with greedy selection cost almost nothing. Shrinking it randomly let defective bottles slip through.

## 6. Testing the model with a new dataset

For this I am using the `screw` dataset from the same MVTec.

In this dataset, I assume that the greedy search would perform better than the other in every metric. But we might need to adjust the threshold becuase, it might be different for the screw data as bottle and screw have two completely different physical structures.

```python
def get_category(dataset_name,
                 category):
    path = DATA_PATH / category
    if not path.is_dir():
        zip_path = hf_hub_download(
            repo_id=f"safeerai/{dataset_name}", filename=f"{category}.zip",
            repo_type="dataset", local_dir=DATA_PATH)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_PATH)
        Path(zip_path).unlink()
    return path

def evaluate_on(bank, val_ds, test_ds):
    bank = bank.to(device)
    th = np.percentile([score_image(s["image"], bank)[0] for s in val_ds], 99)
    score_image(test_ds[0]["image"], bank)          # warm-up

    scores, maps, masks, labels, times = [], [], [], [], []
    for i in range(len(test_ds)):
        s = test_ds[i]
        start = time.perf_counter()
        score, heatmap = score_image(s["image"], bank)
        times.append(time.perf_counter() - start)
        scores.append(score)
        maps.append(heatmap)
        masks.append(s["mask"][0].numpy())
        labels.append(s["label"].item())

    scores, maps = np.array(scores), np.stack(maps)
    masks, labels = np.stack(masks), np.array(labels)
    preds = scores >= th

    return {
        "bank_size": len(bank),
        "image_auroc": roc_auc_score(labels, scores),
        "pixel_auroc": roc_auc_score((masks > 0.5).ravel(), maps.ravel()),
        "pro": compute_pro_score(masks, maps),
        "threshold": th,
        "false_pos": int((preds & (labels == 0)).sum()),
        "missed": int((~preds & (labels == 1)).sum()),
        "ms_per_image": 1000 * np.mean(times),
    }

```

```python
def run_category(dataset_name, category, ratio=0.01, seeds=(42, 0, 7)):
    root = get_category(dataset_name, category)
    train_ds = BottleDataset(root, "train", image_transform, mask_transform)
    test_ds = BottleDataset(root, "test", image_transform, mask_transform)

    n_val = len(train_ds) // 10
    bank_ds, val_ds = random_split(
        train_ds, [len(train_ds) - n_val, n_val],
        generator=torch.Generator().manual_seed(42))

    loader = DataLoader(bank_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS)
    full = torch.cat([extract_patch_embeddings(b["image"]).cpu()
                      for b in tqdm(loader, desc=f"{category} features")])

    greedy = greedy_coreset_selection(full, sampling_ratio=ratio, seed=42)
    torch.save(greedy, SAVE_DIR / f"{category}_greedy_bank.pth")

    banks = {"greedy": greedy}
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(full), generator=gen)[:len(greedy)]
        banks[f"random_seed{seed}"] = full[idx]

    return pd.DataFrame(
        {name: evaluate_on(b, val_ds, test_ds) for name, b in banks.items()}
    ).T

```

```python
screw_results = run_category("screw-data", "screw")
screw_results.round(4)

```

    screw.zip: reconstructing file:   0%|          |  0.00B /  196MB            

    screw.zip: downloading bytes:           |  0.00B            

    screw features:   0%|          | 0/9 [00:00<?, ?it/s]

    Greedy Coreset (2257 patches):   0%|          | 0/2256 [00:00<?, ?it/s]

  

| configuration   | bank_size     | image_auroc     | pixel_auroc     | pro      | threshold     | false_pos     | missed     | ms_per_image     |
| --------------- | ------------- | --------------- | --------------- | -------- | ------------- | ------------- | ---------- | ---------------- |
| greedy          | 2257          | 0.9578          | 0.9735          | 0.8852   | 16.193        | 0             | 82         | 13.2868          |
| random_seed42   | 2257          | 0.5675          | 0.9634          | 0.8492   | 20.1686       | 0             | 108        | 15.5658          |
| random_seed0    | 2257          | 0.5153          | 0.9652          | 0.8579   | 21.1209       | 3             | 112        | 15.7056          |
| random_seed7    | 2257          | 0.5524          | 0.9677          | 0.8644   | 20.3999       | 3             | 101        | 16.0158          |

For Greedy the AUROC is 0.958, yet 82 defective screws were missed. The model usually scores the defects higher, and our set threshold is too harsh (too high).

Random AUROC is 0.52-0.57, more like a coin flipping scenario.

Pixel AUROC is 0.96. But how?!
Becuase, most pixels are normal background, so the numbers can look great while decision fails.

Let's analayze the threshold now.

```python
root = DATA_PATH / "screw"
train_ds = BottleDataset(root, "train", image_transform, mask_transform)
test_ds = BottleDataset(root, "test", image_transform, mask_transform)

n_val = len(train_ds) // 10
_, val_ds = random_split(train_ds, [len(train_ds) - n_val, n_val],
                         generator=torch.Generator().manual_seed(42))

bank = torch.load(SAVE_DIR / "screw_greedy_bank.pth").to(device)
val = np.array([score_image(s["image"], bank)[0] for s in val_ds])
test = np.array([score_image(s["image"], bank)[0] for s in test_ds])
y = np.array([s["label"].item() for s in test_ds])
print("good:", (y == 0).sum(), "| defective:", (y == 1).sum())

bins = np.linspace(min(val.min(), test.min()), max(val.max(), test.max()), 25)
for data, name in [(val, "held-out good"), (test[y == 0], "test good"),
                   (test[y == 1], "test defective")]:
    plt.hist(data, bins=bins, alpha=0.5, label=name)
plt.axvline(np.percentile(val, 99), color="black", linestyle="--")
plt.legend()
plt.show()

```

    good: 41 | defective: 119
    

    
![png](anomaly_detection_files/anomaly_detection_67_1.png)
    

It's only one screw. Almost all the held-out screws score between 13.5 and 14.5 but there is only one held-out screw scores 17.

With only 32 images, the single screw drags the 99th percentile up to 16.19.

Let's look at that odd one out.

```python
i = val.argmax()
s = val_ds[i]
score, heatmap = score_image(s["image"], bank)

fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(unnormalize(s["image"]))
ax[1].imshow(unnormalize(s["image"]))
ax[1].imshow(heatmap, cmap="jet", alpha=0.5)
ax[0].set_title(f"{Path(s['file_path']).name} | {score:.2f}")
plt.show()

```

![png](anomaly_detection_files/anomaly_detection_69_0.png)
    

Here we go, the problem is that the model shows the dirt (or is it a damage?!) in the hotspot.

Let's do one thing, since the screw is in a light background - what if we mask out the screw and then pass it into the model. I think that's a pretty good approach, I hope now my model will perform good. Let's see...

```python
from scipy import ndimage
from skimage.filters import threshold_otsu

def foreground_mask(image_tensor):
    gray = unnormalize(image_tensor).mean(axis=2)
    dark = gray < threshold_otsu(gray)
    blobs, _ = ndimage.label(dark)
    largest = np.bincount(blobs.ravel())[1:].argmax() + 1
    fg = ndimage.binary_fill_holes(blobs == largest)
    return ndimage.binary_dilation(fg, iterations=5)   # keep a small margin

s = val_ds[val.argmax()]
plt.imshow(unnormalize(s["image"]))
plt.imshow(foreground_mask(s["image"]), alpha=0.4)
plt.show()

```

![png](anomaly_detection_files/anomaly_detection_71_0.png)
    

Now, that's a good cropping - we now let's do this for some other screws and see.

```python
def plot_random_masks(dataset, n=5):
    # Randomly select n images
    indices = np.random.choice(len(dataset), size=n, replace=False)

    # Create subplots
    fig, axes = plt.subplots(n, 2, figsize=(10, 4*n))

    for i, idx in enumerate(indices):
        sample = dataset[idx]
        image = unnormalize(sample["image"])

        # Generate foreground mask
        mask = foreground_mask(sample["image"])

        # Plot original image
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"Original Image {idx}")
        axes[i, 0].axis("off")

        # Plot masked image
        axes[i, 1].imshow(image)
        axes[i, 1].imshow(mask, alpha=0.4, cmap="jet")
        axes[i, 1].set_title(f"Foreground Mask {idx}")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()

```

```python
# Randomly select and plot 5 images
plot_random_masks(val_ds, n=5)

```

![png](anomaly_detection_files/anomaly_detection_74_0.png)
    

Yess, masking works pretty good. Now let's run and compare the results.

```python
@torch.inference_mode()
def score_masked(image_tensor, bank):
    patches = extract_patch_embeddings(image_tensor[None])
    d = torch.cdist(patches, bank).min(dim=1).values          # [784]

    fg = torch.from_numpy(foreground_mask(image_tensor)).to(device)
    patch_fg = F.max_pool2d(fg[None, None].float(), 8).flatten() > 0
    score = d[patch_fg].max().item()

    hm = F.interpolate(d.reshape(1, 1, 28, 28), size=(224, 224),
                       mode="bilinear", align_corners=False)
    hm = TF.gaussian_blur(hm, kernel_size=[25, 25], sigma=[4.0, 4.0])
    return score, (hm[0, 0] * fg).cpu().numpy()

val_m = [score_masked(s["image"], bank)[0] for s in val_ds]
th = np.percentile(val_m, 99)

out = [score_masked(s["image"], bank) for s in test_ds]
scores = np.array([o[0] for o in out])
maps = np.stack([o[1] for o in out])
masks = np.stack([s["mask"][0].numpy() for s in test_ds])
y = np.array([s["label"].item() for s in test_ds])

print("threshold:", round(th, 3))
print("image AUROC:", roc_auc_score(y, scores))
print("pixel AUROC:", roc_auc_score((masks > 0.5).ravel(), maps.ravel()))
print("PRO:", compute_pro_score(masks, maps))
print("false alarms:", ((scores >= th) & (y == 0)).sum())
print("missed:", ((scores < th) & (y == 1)).sum())

```

    threshold: 14.538
    image AUROC: 0.9655667144906743
    pixel AUROC: 0.9761924792059063
    PRO: 0.9257473246051366
    false alarms: 2
    missed: 31
    

Ignoring the background took me from 82 missed screws to 31. I made this change after seeing the test results, so treat it as a promising fix that still needs checking on fresh data.
