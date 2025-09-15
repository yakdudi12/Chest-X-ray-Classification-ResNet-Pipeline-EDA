# Chest X-ray Classification — EDA + ResNet Pipeline

Binary image classification project (**NORMAL vs PNEUMONIA**) using **PyTorch** and **ResNet (18/50)**.
Includes **EDA utilities**, robust **training pipeline**, **class imbalance handling**, **AUC-ROC** evaluation, and visualization.

> ⚠️ Medical disclaimer: This code is for research/educational purposes only and **not** for clinical use.

---

## 📂 Project Structure

```
📂 chest_xray_classification
 ├── 📄 chestXrayBinaryClassificationv1.py     # EDA + training + evaluation + test
 ├── 📄 README.md                   # This file
 └── 📂 outputs/                    # Plots
```

### Expected data layout (ImageFolder)

```
DATA_ROOT/
 ├── train/
 │    ├── NORMAL/
 │    └── PNEUMONIA/
 ├── val/
 │    ├── NORMAL/
 │    └── PNEUMONIA/
 └── test/
      ├── NORMAL/
      └── PNEUMONIA/
```

---

## 🧰 Libraries Used

```python
import os, math, warnings, sqlite3
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights
from torchvision.datasets import ImageFolder
from sklearn.metrics import confusion_matrix, f1_score, classification_report, roc_auc_score
from torch.cuda.amp import autocast, GradScaler
```

---

## ⚙️ Config (edit in the script)

```python
DATA_ROOT   = r".../chest_xray"
TRAIN_DIR   = os.path.join(DATA_ROOT, "train")
VAL_DIR     = os.path.join(DATA_ROOT, "val")
TEST_DIR    = os.path.join(DATA_ROOT, "test")
SAVE_BEST   = os.path.join(DATA_ROOT, "best_model.pt")

IMG_SIZE    = 448
BATCH       = 32
EPOCHS      = 12
LR          = 1e-3
WD          = 1e-4
NUM_WORKS   = 4
SEED        = 69
BACKBONE    = "resnet50"   # {"resnet18","resnet50"}
FREEZE      = True         # freeze backbone at start (transfer learning)
USE_SAMPLER = True         # class-imbalance sampler
```

---

## 🏋️‍♂️ How to Run

1. Create and activate a Python 3.10+ environment.
2. Install deps:

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # or cpu
   pip install numpy pandas matplotlib seaborn scikit-learn tqdm pillow
   ```
3. Put your data under `DATA_ROOT` in the **ImageFolder** layout shown above.
4. Run:

   ```bash
   python main_resnet_pipeline.py
   ```

---

## 🧪 What the Script Does

* **EDA helpers** (optional): CSV/Excel/SQL loaders and quick summaries (the pipeline itself uses ImageFolder).
* **Transforms**: resize → light augmentation → normalize (ImageNet stats).
* **Backbones**: `resnet18` or `resnet50` with ImageNet weights; replace `fc` for `num_classes=2`.
* **Training**:

  * **Transfer learning** (optionally freeze backbone at start).
  * **AMP mixed precision** (`torch.cuda.amp`) for speed and memory.
  * **Optimizer**: `AdamW`.
  * **Scheduler**: `CosineAnnealingLR`.
  * **Checkpoint**: saves best **macro-F1** on **validation**.
* **Validation/Test**:

  * Metrics: **loss**, **accuracy**, **macro-F1**, **AUC-ROC** (binary), **confusion matrix**.
  * Final **TEST** evaluation is performed with the **best checkpoint**.
* **Visualization**:

  * Training curves (loss, acc, F1).
  * Confusion matrix heatmap.
  * Single-image qualitative **prediction preview**.

---

## ⚖️ Class Imbalance Handling

The project includes **two complementary strategies**:

1. **Weighted Sampling**
   A `WeightedRandomSampler` is built **from the dataset** so that minority classes are sampled more often:

   ```python
   sampler = make_weighted_sampler_from_dataset(train_ds)  # label-frequency inverse weighting
   train_loader = DataLoader(train_ds, batch_size=BATCH, sampler=sampler, ...)
   ```

2. **(Optional) Weighted Loss**
   The default setup uses standard `CrossEntropyLoss()`. If you want to add class weights:

   ```python
   criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
   ```

   > Tip: You can compute weights from label frequencies or implement “Effective Number of Samples” if class skew is strong.

**Why this matters:** Chest X-ray datasets often have unequal counts (e.g., more PNEUMONIA than NORMAL). Weighted sampling and/or loss mitigate bias, improving **recall** on the minority class and boosting **macro-F1**.

---

## 📊 Metrics & Outputs

* **Training/Validation**: `loss`, `accuracy`, `macro-F1`
* **Validation/Test (binary)**: adds **AUC-ROC**
* **Artifacts**:

  * `best_model.pt` (best **val macro-F1**)
  * Curves: Loss/Acc/F1
  * Confusion Matrix
  * Classification Report (per class)

Example console line per epoch:

```
[7] train: loss=0.245 acc=92.10%  | val: loss=0.301 acc=90.50% f1m=0.9043 roc=0.9621
```

---

## 🔧 Reproducible Recipe (defaults in this repo)

* **Backbone**: `ResNet50` (ImageNet weights), `FREEZE=True` initially
* **Input**: `IMG_SIZE=448`, `BATCH=32`, `EPOCHS=12`
* **Optimizer**: `AdamW(lr=1e-3, weight_decay=1e-4)`
* **Scheduler**: `CosineAnnealingLR(T_max=EPOCHS)`
* **AMP**: Enabled
* **Imbalance**: `USE_SAMPLER=True` (weighted sampler from label counts)

> To switch to `ResNet18`, set `BACKBONE="resnet18"`.

---

## 🧩 Tips & Troubleshooting

* **CUDA OOM**: lower `IMG_SIZE` (e.g., `384` or `320`) or `BATCH`.
* **Slow CPU**: keep AMP on (still helps a bit) and reduce image size/epochs.
* **AUC-ROC is `None`**: happens if only one class appears in `y_true` of the current fold/batch; ensure both classes are present in validation/test.

---
## Results
![Demo](outputs/results_metrics.png)
![Demo](outputs/predictionresult.png)
![Demo](outputs/console_results.png)

---
## ✒️ References

* Dataset format inspired by: Kaggle Chest X-ray datasets (e.g., NIH/RSNA splits).
* He et al., 2016 — *Deep Residual Learning for Image Recognition* (ResNet).
* Loshchilov & Hutter — *Decoupled Weight Decay Regularization* (AdamW).

---

## 💼 Contact

**Britez Santiago** — LinkedIn(https://www.linkedin.com/in/santiago-luis-britez-101a8a217/)
