# Python export of the Colab notebook (percent format: "# %%" marks a cell). Run the .ipynb in Colab; see README.
# %% [markdown]
# # StyleVision — Model A: baselines and CNN from scratch
#
# **FET312 Derin Öğrenme · Istanbul Topkapı University · Dr. Yıldız Karadayı**
# Student A: Youmna Hawaj (22040301162) · Student B: Fatima Sams ALdien (22040301182)
#
# **Research question.** On Fashion-MNIST, does transfer learning give better classification performance than a CNN
# trained from scratch, especially when training data is limited (25 % vs 100 % of the training split)?
#
# **This notebook (Model A)** covers the shared data split, data exploration, the baselines (majority class and MLP),
# the CNN trained from random weights, learning-rate tuning, the 25 % / 100 % data-size experiment with three seeds,
# the final test evaluation and the error analysis. Model B (pretrained ResNet-18) is in `Fatima/Model_B_Final/`.
#
# **Clean version.** The experiments were already run (on CPU). This notebook **re-uses the saved results** — split
# file, model weights, training histories and test predictions — and rebuilds every table and figure from them, so it
# runs from top to bottom in a fresh Colab session in a few minutes without retraining anything.
# The full training code is kept: with `RUN_MODE = "train"` any missing run is trained again, into a separate folder,
# without touching the original files.
#
# | Part | Content |
# |---|---|
# | A01–A03 | setup, Drive paths, saved split and checks |
# | A04–A05 | data exploration, preprocessing |
# | A06–A07 | majority baseline, MLP baseline |
# | A08–A09 | CNN architecture, sanity check |
# | A10–A12 | training code, learning-rate tuning, 25 % / 100 % × 3 seeds |
# | A13–A16 | learning curves, final test, error analysis, comparison and documentation |

# %% [markdown]
# ## A01 · Environment and configuration

# %%
import os, sys

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
    os.chdir("/content")   # a valid working directory before torch / torchvision are imported
except ImportError:
    IN_COLAB = False

import datetime, hashlib, io, json, platform, random, shutil, time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from IPython.display import display

# ---------------- switches ----------------
RUN_MODE = "reuse"            # "reuse": never trains, rebuilds everything from saved files (default)
                              # "train": trains only runs whose files are missing, into Model_A_Final/retrain/
VERIFY_SAVED_MODELS = True    # re-predicts the test set with the saved weights and checks they give the saved predictions
RUN_SANITY_CHECK = True       # A09: one-batch overfitting test (no test data, nothing saved except a figure)

# ---------------- protocol (unchanged from the original experiments) ----------------
SEEDS = [42, 123, 2026]
DATA_PERCENTAGES = [25, 100]
BATCH_SIZE = 64
IMAGE_SIZE = 96
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
MAX_EPOCHS = 30
PATIENCE = 5
MLP_EPOCHS = 10
LEARNING_RATES = [0.001, 0.0001]   # CNN tuning grid
TUNING_EPOCHS = 5
NUM_CLASSES = 10
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CNN_PARAMS, MLP_PARAMS = 153962, 101770

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()
assert RUN_MODE in ("reuse", "train")


def pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


ENVIRONMENT = {
    "python": platform.python_version(), "platform": platform.platform(),
    "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "numpy": np.__version__,
    "pandas": pd.__version__, "scikit-learn": pkg_version("scikit-learn"), "matplotlib": pkg_version("matplotlib"),
    "seaborn": pkg_version("seaborn"), "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "in_colab": IN_COLAB,
    "run_mode": RUN_MODE,
}
for key, value in ENVIRONMENT.items():
    print(f"{key:13s}: {value}")
print("\nOriginal training environment (from the saved requirements): local Jupyter, CPU, 2 threads, PyTorch 2.15 (CPU build).")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_to_csv(df, path, index=False):
    atomic_write_text(path, df.to_csv(index=index))


def load_trusted(path):
    """Load one of the project's own files; weights_only=True refuses arbitrary pickled code."""
    return torch.load(path, map_location="cpu", weights_only=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# %% [markdown]
# ## A02 · Google Drive and project files
#
# The project folder is `MyDrive/Derin Öğrenme/StyleVision/` — **with a space** between *Derin* and *Öğrenme*.
# (The original notebook used `DerinÖğrenme` without the space, which caused the `FileNotFoundError`.)
# All original Model A files under `Youmna/` are only **read**. Everything this notebook writes goes to the new folder
# `Youmna/Model_A_Final/`. On a local Jupyter installation set the environment variable `STYLEVISION_DIR`.

# %%
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")   # choose the university account if asked
    PROJECT = Path("/content/drive/MyDrive/Derin Öğrenme/StyleVision")
else:
    if "STYLEVISION_DIR" not in os.environ:
        raise RuntimeError("Set STYLEVISION_DIR to the local StyleVision project folder.")
    PROJECT = Path(os.environ["STYLEVISION_DIR"]).expanduser().resolve()

A_DIR = PROJECT / "Youmna"
if not A_DIR.is_dir():
    raise FileNotFoundError(f"Model A folder missing: {A_DIR}")
DATA_ROOT = A_DIR / "01_Dataset" / "data"
SPLIT_PATH = A_DIR / "01_Dataset" / "dataset_indices.npz"
OUT = A_DIR / "Model_A_Final"
SUB = {"config": "01_Configuration", "explore": "02_Data_Exploration", "sanity": "03_Sanity_Checks",
       "tuning": "04_Hyperparameter_Tuning", "validation": "05_Validation_Results", "curves": "06_Learning_Curves",
       "eval": "07_Final_Evaluation", "errors": "08_Error_Analysis", "comparison": "09_Comparison",
       "docs": "10_Documentation"}
DIRS = {k: OUT / v for k, v in SUB.items()}
for folder in DIRS.values():
    folder.mkdir(parents=True, exist_ok=True)
RETRAIN_DIR = OUT / "retrain"          # used only when RUN_MODE == "train"

# Index all original Model A files by name (the original subfolders 01..12 and the Youmna folder itself).
SKIP = {".ipynb_checkpoints", "Model_A_Final"}
A_FILES = {}
for path in sorted(A_DIR.rglob("*")):
    if path.is_file() and not (SKIP & set(path.relative_to(A_DIR).parts)):
        A_FILES.setdefault(path.name, []).append(path)


def a_file(name, required=True):
    """Path of an original Model A file. Identical copies are accepted; different copies are an error."""
    if RUN_MODE == "train" and (RETRAIN_DIR / name).is_file():
        return RETRAIN_DIR / name
    hits = A_FILES.get(name, [])
    if not hits:
        if required:
            raise FileNotFoundError(f"{name} not found under Youmna/. Use RUN_MODE='train' to recreate it.")
        return None
    if len(hits) > 1 and len({sha256_file(p) for p in hits}) > 1:
        raise RuntimeError(f"Different copies of {name}: {[str(p.relative_to(A_DIR)) for p in hits]}")
    return hits[0]


required = ["dataset_indices.npz", "CNN_tuning_results.csv", "CNN_tuning_history.csv", "mlp_model.pth",
            "MLP_results.csv", "MLP_training_history.csv", "Model_A_all_test_results.csv"]
for seed in SEEDS:
    required.append(f"MLP_seed{seed}_predictions.csv")
    if seed != 42:
        required += [f"MLP_seed{seed}.pth", f"MLP_seed{seed}_history.csv"]
    for pct in DATA_PERCENTAGES:
        prefix = f"CNN_{pct}percent_seed{seed}"
        required += [prefix + ".pth", prefix + "_checkpoint.pth", prefix + "_history.csv", prefix + "_predictions.csv"]

manifest = []
for name in required:
    path = a_file(name, required=False)
    manifest.append({"File": name, "Found": path is not None,
                     "Location": str(path.relative_to(A_DIR)) if path else "",
                     "Bytes": path.stat().st_size if path else 0})
manifest = pd.DataFrame(manifest)
atomic_to_csv(manifest, DIRS["config"] / "model_A_file_manifest.csv")
missing = manifest.loc[~manifest["Found"], "File"].tolist()
print(f"Project: {PROJECT}\nOutput : {OUT}")
print(f"Original Model A files found: {int(manifest['Found'].sum())} / {len(manifest)}")
if missing and RUN_MODE == "reuse":
    raise FileNotFoundError(f"Missing files: {missing}. Nothing is trained in 'reuse' mode.")
if missing:
    print("Missing (will be trained in 'train' mode):", missing)

# %% [markdown]
# ## A03 · Dataset and the saved split
#
# Fashion-MNIST [Zalando Research, MIT licence] is read with torchvision (`download=False`) from `Youmna/01_Dataset/data`.
# The split was created once with stratified `train_test_split` (`random_state=42`): 90 % / 10 % of the 60,000 official
# training images for training / validation, then a stratified 25 % subset of the training part. The official
# 10,000-image test set is kept as the test set. The indices are stored in `dataset_indices.npz` and are **only read** here;
# Model B uses the same file.

# %%
with np.load(SPLIT_PATH, allow_pickle=False) as z:
    train_idx = z["train_indices"].astype(np.int64)
    val_idx = z["val_indices"].astype(np.int64)
    small_idx = z["train_25_indices"].astype(np.int64)
assert tuple(map(len, (train_idx, val_idx, small_idx))) == (54000, 6000, 13500)
assert all(len(np.unique(x)) == len(x) for x in (train_idx, val_idx, small_idx))
assert np.array_equal(np.sort(np.r_[train_idx, val_idx]), np.arange(60000))
assert np.isin(small_idx, train_idx).all()
SPLIT_SHA256 = sha256_file(SPLIT_PATH)

raw_train = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False)
raw_test = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=False)
assert len(raw_train) == 60000 and len(raw_test) == 10000 and list(raw_train.classes) == CLASS_NAMES

rows = []
for name, labels, per_class in [("train 100 %", raw_train.targets[train_idx], 5400), ("train 25 %", raw_train.targets[small_idx], 1350),
                                ("validation", raw_train.targets[val_idx], 600), ("test (official)", raw_test.targets, 1000)]:
    counts = torch.bincount(labels, minlength=NUM_CLASSES).tolist()
    assert counts == [per_class] * NUM_CLASSES
    rows.append({"Part": name, "Images": len(labels), **dict(zip(CLASS_NAMES, counts))})
split_table = pd.DataFrame(rows)
display(split_table)
atomic_to_csv(split_table, DIRS["explore"] / "split_distribution.csv")
atomic_write_text(DIRS["config"] / "split_manifest.json", json.dumps({
    "split_file": "Youmna/01_Dataset/dataset_indices.npz", "split_sha256": SPLIT_SHA256,
    "created_with": "sklearn train_test_split, stratified, random_state=42 (90/10, then 25 % of train)",
    "raw_files_sha256": {p.name: sha256_file(p) for p in sorted((DATA_ROOT / "FashionMNIST" / "raw").glob("*ubyte"))}},
    indent=2))
print("Split SHA256:", SPLIT_SHA256)

# %% [markdown]
# ## A04 · Data exploration and data quality
#
# Ten classes, perfectly balanced (6,000 training and 1,000 test images each), 28×28 grey images with pixel values 0–255.
# The checks below look for missing values and for exact duplicate images.

# %%
fig, axes = plt.subplots(2, 10, figsize=(15, 3.6))
for c in range(NUM_CLASSES):
    ids = np.where(raw_train.targets[train_idx].numpy() == c)[0][:2]
    for r in range(2):
        axes[r, c].imshow(raw_train.data[train_idx[ids[r]]].numpy(), cmap="gray")
        axes[r, c].axis("off")
    axes[0, c].set_title(CLASS_NAMES[c], fontsize=9)
plt.suptitle("Fashion-MNIST: two training images per class (28×28 grey)")
plt.tight_layout()
plt.savefig(DIRS["explore"] / "sample_images.png", dpi=150, bbox_inches="tight")
plt.show()

images = torch.cat([raw_train.data, raw_test.data]).reshape(70000, -1)
quality = {
    "images": 70000,
    "missing_values": int(torch.isnan(images.float()).sum()),
    "pixel_min": int(images.min()), "pixel_max": int(images.max()),
    "duplicates_within_train": 60000 - len(torch.unique(raw_train.data.reshape(60000, -1), dim=0)),
    "duplicates_within_test": 10000 - len(torch.unique(raw_test.data.reshape(10000, -1), dim=0)),
    "test_images_also_in_train": 0,
}
train_hashes = {hashlib.md5(x.numpy().tobytes()).hexdigest() for x in raw_train.data}
quality["test_images_also_in_train"] = sum(hashlib.md5(x.numpy().tobytes()).hexdigest() in train_hashes for x in raw_test.data)
mean_brightness = pd.Series([raw_train.data[train_idx][raw_train.targets[train_idx] == c].float().mean().item() / 255
                             for c in range(NUM_CLASSES)], index=CLASS_NAMES).round(3)
display(pd.DataFrame([quality]))
print("Mean pixel value per class (0-1):"); display(mean_brightness.to_frame("mean_pixel").T)
atomic_write_text(DIRS["explore"] / "data_quality.json", json.dumps(quality, indent=2))

# %% [markdown]
# ## A05 · Preprocessing and data loaders
#
# * **CNN (and Model B):** resize to 96×96, repeat the grey channel three times, normalise with the ImageNet mean/std
#   `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`. These constants were chosen so that Model A and the pretrained
#   Model B receive exactly the same inputs; they are fixed published values, not statistics computed on any part of our
#   data (so nothing leaks from validation or test).
# * **Augmentation, training images only:** random horizontal flip (p = 0.5) and random rotation (±10°).
# * **MLP baseline:** the original 1×28×28 image scaled to [0, 1] (`ToTensor`), no augmentation.
# * Batch size 64, training data shuffled, validation and test in fixed order.

# %%
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation(10),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

train_data = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False, transform=train_transform)
val_data = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False, transform=eval_transform)
test_data = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=False, transform=eval_transform)
mlp_train_data = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False, transform=transforms.ToTensor())
mlp_test_data = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=False, transform=transforms.ToTensor())

TRAINSETS = {25: Subset(train_data, small_idx.tolist()), 100: Subset(train_data, train_idx.tolist())}
VALSET = Subset(val_data, val_idx.tolist())
val_loader = DataLoader(VALSET, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
mlp_train_loader = DataLoader(Subset(mlp_train_data, train_idx.tolist()), batch_size=BATCH_SIZE, shuffle=True)
mlp_val_loader = DataLoader(Subset(mlp_train_data, val_idx.tolist()), batch_size=BATCH_SIZE, shuffle=False)
mlp_test_loader = DataLoader(mlp_test_data, batch_size=BATCH_SIZE, shuffle=False)

set_seed(42)
x, y = next(iter(DataLoader(TRAINSETS[25], batch_size=8, shuffle=True)))
print("CNN batch:", tuple(x.shape), "| labels:", tuple(y.shape), y.dtype)
print("Value range after normalisation:", round(x.min().item(), 3), "to", round(x.max().item(), 3))
mean_t, std_t = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
fig, axes = plt.subplots(1, 8, figsize=(14, 2.2))
for ax, img, lab in zip(axes, x, y):
    ax.imshow((img * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy())
    ax.set_title(CLASS_NAMES[int(lab)], fontsize=8)
    ax.axis("off")
fig.suptitle("Augmented 96×96 training inputs (flip + rotation)", fontsize=10)
plt.tight_layout()
plt.savefig(DIRS["explore"] / "augmented_inputs.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## A06 · Baseline 1 — majority class
#
# Always predicts the most frequent training class. The training split is perfectly balanced, so the tie is broken by
# the lowest label (class 0, *T-shirt/top*). It is deterministic, so no seeds or standard deviation apply.

# %%
majority_class = int(torch.bincount(raw_train.targets[train_idx], minlength=NUM_CLASSES).argmax())
val_true = raw_train.targets[val_idx].numpy()
test_true = raw_test.targets.numpy()


def metrics(y_true, y_pred):
    labels = list(range(NUM_CLASSES))
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Macro_Precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "Macro_Recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "Macro_F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}


majority_val = metrics(val_true, np.full_like(val_true, majority_class))
print(f"Majority class: {majority_class} ({CLASS_NAMES[majority_class]})")
print(f"Validation accuracy {majority_val['Accuracy']:.4f} | macro-F1 {majority_val['Macro_F1']:.4f}")

# %% [markdown]
# ## A07 · Baseline 2 — small MLP
#
# `Flatten(784) → Linear(784, 128) → ReLU → Linear(128, 10)`, 101,770 trainable parameters, trained on the original
# 28×28 grey images for 10 epochs with Adam (lr 0.001), seeds 42 / 123 / 2026. The saved models and histories are re-used.

# %%
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.network(x)


assert sum(p.numel() for p in MLP().parameters()) == MLP_PARAMS


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def mlp_files(seed):
    return ("mlp_model.pth" if seed == 42 else f"MLP_seed{seed}.pth",
            "MLP_training_history.csv" if seed == 42 else f"MLP_seed{seed}_history.csv")


def train_mlp(seed):
    """Original MLP training (10 epochs, Adam 0.001). Only used in RUN_MODE='train' when files are missing."""
    RETRAIN_DIR.mkdir(exist_ok=True)
    set_seed(seed)
    model = MLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    for epoch in range(MLP_EPOCHS):
        tl, ta = train_one_epoch(model, mlp_train_loader, optimizer)
        vl, va = evaluate(model, mlp_val_loader)
        history.append({"Epoch": epoch + 1, "Train_Loss": tl, "Train_Accuracy": ta, "Val_Loss": vl, "Val_Accuracy": va})
        print(f"MLP seed {seed} | epoch {epoch + 1}/{MLP_EPOCHS} | val acc {va:.4f}")
    weights, hist = mlp_files(seed)
    torch.save(model.state_dict(), RETRAIN_DIR / weights)
    atomic_to_csv(pd.DataFrame(history), RETRAIN_DIR / hist)


def read_history(path):
    """Histories were saved in two column styles; return Epoch, Train_Loss, Train_Accuracy, Val_Loss, Val_Accuracy."""
    h = pd.read_csv(path).rename(columns={"train_loss": "Train_Loss", "train_accuracy": "Train_Accuracy",
                                          "val_loss": "Val_Loss", "val_accuracy": "Val_Accuracy"})
    if "Epoch" not in h:
        h.insert(0, "Epoch", np.arange(1, len(h) + 1))
    return h


mlp_rows, MLP_HISTORIES = [], {}
for seed in SEEDS:
    weights, hist = mlp_files(seed)
    if a_file(weights, required=False) is None or a_file(hist, required=False) is None:
        if RUN_MODE != "train":
            raise FileNotFoundError(f"MLP seed {seed} files are missing")
        train_mlp(seed)
    h = read_history(a_file(hist))
    MLP_HISTORIES[seed] = h
    mlp = MLP()
    mlp.load_state_dict(load_trusted(a_file(weights)))
    val_loss, val_acc = evaluate(mlp.to(DEVICE), mlp_val_loader)       # the saved (final-epoch) model on validation
    mlp_rows.append({"Model": "MLP", "Seed": seed, "Epochs": len(h), "Validation_Accuracy": val_acc,
                     "Validation_Loss": val_loss, "History_Final_Val_Accuracy": h["Val_Accuracy"].iloc[-1]})
MLP_VAL = pd.DataFrame(mlp_rows)
display(MLP_VAL)
assert np.allclose(MLP_VAL["Validation_Accuracy"], MLP_VAL["History_Final_Val_Accuracy"], atol=2e-3), \
    "saved MLP weights do not match their saved histories"
print(f"MLP validation accuracy: {100 * MLP_VAL['Validation_Accuracy'].mean():.2f} ± "
      f"{100 * MLP_VAL['Validation_Accuracy'].std(ddof=1):.2f} % (mean ± sample SD, 3 seeds)")

# %% [markdown]
# ## A08 · Model A — CNN from scratch
#
# Two convolution blocks and a small classifier, random initial weights. Kept deliberately small (153,962 parameters):
# Fashion-MNIST images are simple, and a small model trains in reasonable time on a CPU.

# %%
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((6, 6)))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 6 * 6, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


rows, h = [], torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
model = CNN().eval()
rows.append({"Layer": "Input", "Output_Shape": "3 × 96 × 96", "Parameters": 0})
for name, layer in list(model.features.named_children()) + list(model.classifier.named_children()):
    h = layer(h)
    rows.append({"Layer": str(layer), "Output_Shape": " × ".join(map(str, h.shape[1:])), "Parameters": sum(p.numel() for p in layer.parameters())})
arch = pd.DataFrame(rows)
display(arch)
atomic_to_csv(arch, DIRS["config"] / "cnn_architecture.csv")
assert sum(p.numel() for p in model.parameters() if p.requires_grad) == CNN_PARAMS
print(f"Trainable parameters: {CNN_PARAMS:,}")

# %% [markdown]
# ## A09 · Sanity checks
#
# 1. With random weights the loss should be close to ln(10) ≈ 2.303 (uniform guess over 10 classes).
# 2. The network must be able to memorise a single batch of 32 training images (loss → 0). Dropout is switched off
#    (`model.eval()`) during this check so that only the optimisation is tested. No test data is used.

# %%
if RUN_SANITY_CHECK:
    set_seed(42)
    sanity = CNN().to(DEVICE).eval()
    xb, yb = next(iter(val_loader))
    with torch.no_grad():
        init_loss = criterion(sanity(xb.to(DEVICE)), yb.to(DEVICE)).item()
    print(f"Initial loss {init_loss:.4f} (expected ≈ {np.log(10):.4f})")
    set_seed(42)
    xb, yb = next(iter(DataLoader(TRAINSETS[100], batch_size=32, shuffle=True)))
    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
    optimizer = torch.optim.Adam(sanity.parameters(), lr=0.001)
    losses = []
    for step in range(100):
        optimizer.zero_grad()
        loss = criterion(sanity(xb), yb)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    with torch.no_grad():
        final_acc = (sanity(xb).argmax(1) == yb).float().mean().item()
    print(f"After 100 steps on one batch: loss {losses[-1]:.4f}, accuracy {final_acc:.2%}")
    assert abs(init_loss - np.log(10)) < 0.3 and losses[-1] < 0.05
    plt.figure(figsize=(5, 3))
    plt.plot(losses)
    plt.xlabel("Step"); plt.ylabel("Loss"); plt.title("Overfitting one batch (sanity check)"); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIRS["sanity"] / "CNN_sanity_check.png", dpi=150)
    plt.show()
    del sanity

# %% [markdown]
# ## A10 · Training code (used only in `RUN_MODE = "train"`)
#
# This is the training procedure that produced the saved runs: Adam with the selected learning rate, cross-entropy,
# at most 30 epochs, **early stopping with patience 5**, model selection by the **highest validation accuracy** (ties →
# lower validation loss of the same epoch), a checkpoint after every epoch so a run can be resumed.
# In "reuse" mode nothing in this cell is executed; the saved checkpoints are read instead.

# %%
def train_cnn(loader, seed, pct, lr, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = CNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    prefix = f"CNN_{pct}percent_seed{seed}"
    ckpt_path, best_path, hist_path = out_dir / f"{prefix}_checkpoint.pth", out_dir / f"{prefix}.pth", out_dir / f"{prefix}_history.csv"
    best_acc, best_loss, best_epoch, best_state, counter, start, history = -1, float("inf"), 0, None, 0, 0, []
    if ckpt_path.is_file():                                     # resume an interrupted run
        ck = load_trusted(ckpt_path)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start, best_acc, best_loss, best_epoch = ck["epoch"], ck["best_val_acc"], ck["best_val_loss"], ck["best_epoch"]
        best_state, counter, history = ck["best_state"], ck["counter"], ck["history"]
    for epoch in range(start, MAX_EPOCHS):
        if counter >= PATIENCE:
            break
        set_seed(seed + epoch)
        tl, ta = train_one_epoch(model, loader, optimizer)
        vl, va = evaluate(model, val_loader)
        history.append({"Epoch": epoch + 1, "Train_Loss": tl, "Train_Accuracy": ta, "Val_Loss": vl, "Val_Accuracy": va})
        if va > best_acc or (va == best_acc and vl < best_loss):
            best_acc, best_loss, best_epoch, counter = va, vl, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best_val_acc": best_acc, "best_val_loss": best_loss, "best_epoch": best_epoch,
                    "best_state": best_state, "counter": counter, "history": history}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        torch.save(best_state, best_path)
        atomic_to_csv(pd.DataFrame(history), hist_path)
        print(f"{prefix} | epoch {epoch + 1}/{MAX_EPOCHS} | train acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}")
    return best_epoch, best_acc, best_loss


def run_completed(ck):
    return ck["epoch"] >= MAX_EPOCHS or ck["counter"] >= PATIENCE

# %% [markdown]
# ## A11 · Learning-rate tuning (validation set only)
#
# Search space: learning rate ∈ {0.001, 0.0001} (manual grid, 2 runs), 25 % training data, seed 42, 5 epochs each,
# same initial weights for both. Chosen by the best validation accuracy (ties → validation loss). The test set was not used.

# %%
tuning = pd.read_csv(a_file("CNN_tuning_results.csv")).sort_values(["Best_Val_Accuracy", "Best_Val_Loss"], ascending=[False, True])
tuning_hist = pd.read_csv(a_file("CNN_tuning_history.csv"))
display(tuning)
BEST_LR = float(tuning.iloc[0]["Learning_Rate"])
print("Selected learning rate:", BEST_LR)
atomic_to_csv(tuning, DIRS["tuning"] / "CNN_tuning_results.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for lr, g in tuning_hist.groupby("Learning_Rate"):
    axes[0].plot(g["Epoch"], g["Val_Loss"], marker="o", label=f"lr={lr:g}")
    axes[1].plot(g["Epoch"], g["Val_Accuracy"], marker="o", label=f"lr={lr:g}")
for ax, t in zip(axes, ("Validation loss", "Validation accuracy")):
    ax.set(xlabel="Epoch", title=t); ax.grid(alpha=0.3); ax.legend()
plt.suptitle("CNN learning-rate pilot (25 % data, seed 42, validation only)")
plt.tight_layout()
plt.savefig(DIRS["tuning"] / "CNN_lr_tuning_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## A12 · Data-size experiment (25 % vs 100 %) × three seeds — validation results
#
# Six CNN runs (2 data sizes × seeds 42, 123, 2026) with the selected learning rate. Each value is taken from the run's
# own checkpoint: the selected epoch, and the validation accuracy and loss **of that same epoch**.

# %%
val_rows = []
for pct in DATA_PERCENTAGES:
    for seed in SEEDS:
        prefix = f"CNN_{pct}percent_seed{seed}"
        if a_file(prefix + "_checkpoint.pth", required=False) is None:
            if RUN_MODE != "train":
                raise FileNotFoundError(prefix)
            train_cnn(DataLoader(TRAINSETS[pct], batch_size=BATCH_SIZE, shuffle=True), seed, pct, BEST_LR, RETRAIN_DIR)
        ck = load_trusted(a_file(prefix + "_checkpoint.pth"))
        if not run_completed(ck):
            raise RuntimeError(f"{prefix} is not finished (epoch {ck['epoch']}).")
        best = ck["history"][ck["best_epoch"] - 1]
        assert abs(best["Val_Accuracy"] - ck["best_val_acc"]) < 1e-12 and abs(best["Val_Loss"] - ck["best_val_loss"]) < 1e-12
        val_rows.append({"Model": "CNN", "Data_Percentage": pct, "Seed": seed, "Completed_Epochs": ck["epoch"],
                         "Best_Epoch": ck["best_epoch"],
                         "Stop_Reason": "early stopping" if ck["counter"] >= PATIENCE else f"epoch budget ({MAX_EPOCHS})",
                         "Validation_Accuracy": ck["best_val_acc"], "Validation_Loss": ck["best_val_loss"],
                         "Train_Accuracy_At_Best": best["Train_Accuracy"]})
CNN_VAL = pd.DataFrame(val_rows)
display(CNN_VAL)
atomic_to_csv(CNN_VAL, DIRS["validation"] / "CNN_all_validation_results.csv")

saved = pd.read_csv(a_file("CNN_all_validation_results.csv", required=False)) if a_file("CNN_all_validation_results.csv", required=False) else None
if saved is not None:
    merged = CNN_VAL.merge(saved, on=["Model", "Data_Percentage", "Seed"], suffixes=("", "_saved"))
    assert len(merged) == 6 and np.allclose(merged["Validation_Accuracy"], merged["Validation_Accuracy_saved"])
    print("Matches the original CNN_all_validation_results.csv")

VAL_SUMMARY = CNN_VAL.groupby("Data_Percentage").agg(
    N_Seeds=("Seed", "nunique"), Validation_Accuracy_Mean=("Validation_Accuracy", "mean"),
    Validation_Accuracy_SD=("Validation_Accuracy", lambda s: s.std(ddof=1)),
    Validation_Loss_Mean=("Validation_Loss", "mean"), Completed_Epochs_Mean=("Completed_Epochs", "mean")).reset_index()
display(VAL_SUMMARY)
atomic_to_csv(VAL_SUMMARY, DIRS["validation"] / "CNN_validation_mean_sd.csv")
for r in VAL_SUMMARY.itertuples():
    print(f"CNN {r.Data_Percentage:>3d} %: validation accuracy {100 * r.Validation_Accuracy_Mean:.2f} ± "
          f"{100 * r.Validation_Accuracy_SD:.2f} %")

# %% [markdown]
# ## A13 · Learning curves
#
# Training and validation loss and accuracy for every CNN run (dotted line = selected epoch), plus the MLP baseline.
# Runs with seed 2026 stopped early at epoch 20 (best epoch 15 + patience 5); the others used the full 30 epochs.

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
for col, pct in enumerate(DATA_PERCENTAGES):
    for seed in SEEDS:
        prefix = f"CNN_{pct}percent_seed{seed}"
        h = read_history(a_file(prefix + "_history.csv"))
        best_epoch = int(CNN_VAL.loc[(CNN_VAL["Data_Percentage"] == pct) & (CNN_VAL["Seed"] == seed), "Best_Epoch"].iloc[0])
        for row, metric in enumerate(("Loss", "Accuracy")):
            ax = axes[row, 2 * col]
            line, = ax.plot(h["Epoch"], h[f"Train_{metric}"], ls="--", lw=1)
            ax.plot(h["Epoch"], h[f"Val_{metric}"], color=line.get_color(), lw=1.5, label=f"seed {seed}")
            ax.axvline(best_epoch, color=line.get_color(), ls=":", lw=0.8)
            ax.set(title=f"CNN {pct} % — {metric.lower()} (dashed = train)", xlabel="Epoch", ylabel=metric)
            ax.grid(alpha=0.3); ax.legend(fontsize=8)
for row, metric in enumerate(("Loss", "Accuracy")):
    ax = axes[row, 1]
    for seed, h in MLP_HISTORIES.items():
        line, = ax.plot(h["Epoch"], h[f"Train_{metric}"], ls="--", lw=1)
        ax.plot(h["Epoch"], h[f"Val_{metric}"], color=line.get_color(), label=f"seed {seed}")
    ax.set(title=f"MLP baseline 100 % — {metric.lower()}", xlabel="Epoch", ylabel=metric); ax.grid(alpha=0.3); ax.legend(fontsize=8)
for row in range(2):
    axes[row, 3].axis("off")
axes[0, 3].text(0, 0.5, "Dashed: training\nSolid: validation\nDotted: selected epoch", fontsize=11)
plt.tight_layout()
plt.savefig(DIRS["curves"] / "Model_A_learning_curves.png", dpi=150, bbox_inches="tight")
plt.show()

for pct in DATA_PERCENTAGES:
    for seed in SEEDS:
        h = read_history(a_file(f"CNN_{pct}percent_seed{seed}_history.csv"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, metric in zip(axes, ("Loss", "Accuracy")):
            ax.plot(h["Epoch"], h[f"Train_{metric}"], marker="o", ms=3, label="train")
            ax.plot(h["Epoch"], h[f"Val_{metric}"], marker="o", ms=3, label="validation")
            ax.set(title=f"CNN {pct} % seed {seed} — {metric.lower()}", xlabel="Epoch"); ax.grid(alpha=0.3); ax.legend()
        plt.tight_layout()
        fig.savefig(DIRS["curves"] / f"CNN_{pct}percent_seed{seed}_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

# %% [markdown]
# ## A14 · Final test evaluation (saved predictions, configuration fixed earlier)
#
# All settings were fixed on validation data before the test set was used. The test predictions of every model were
# saved per image when the test set was evaluated; all metrics below are computed from those saved predictions, so the
# test set is **not** used for any new decision here.
#
# With `VERIFY_SAVED_MODELS = True` the saved weights are loaded and asked to predict the test images again. This only
# checks that the stored weights really produce the stored predictions (reproducibility); nothing is chosen from it.

# %%
@torch.no_grad()
def predict(model, loader):
    model.eval()
    return np.concatenate([model(x.to(DEVICE)).argmax(1).cpu().numpy() for x, _ in loader])


def load_predictions(name):
    p = pd.read_csv(a_file(f"{name}_predictions.csv"))
    assert len(p) == 10000 and np.array_equal(p["Index"].values, np.arange(10000))
    assert np.array_equal(p["True_Label"].values, test_true), f"{name}: labels do not match the official test set"
    return p


test_rows, verify_rows, PRED = [], [], {}
test_rows.append({"Model": "Majority Baseline", "Data_Percentage": 100, "Seed": np.nan,
                  **metrics(test_true, np.full_like(test_true, majority_class))})
for seed in SEEDS:
    p = load_predictions(f"MLP_seed{seed}")
    PRED[("MLP", 100, seed)] = p
    test_rows.append({"Model": "MLP", "Data_Percentage": 100, "Seed": seed, **metrics(test_true, p["Predicted_Label"])})
    if VERIFY_SAVED_MODELS:
        m = MLP(); m.load_state_dict(load_trusted(a_file(mlp_files(seed)[0])))
        verify_rows.append({"Run": f"MLP seed {seed}", "Agreement": float((predict(m.to(DEVICE), mlp_test_loader) == p["Predicted_Label"].values).mean())})
for pct in DATA_PERCENTAGES:
    for seed in SEEDS:
        name = f"CNN_{pct}percent_seed{seed}"
        p = load_predictions(name)
        PRED[("CNN", pct, seed)] = p
        test_rows.append({"Model": "CNN", "Data_Percentage": pct, "Seed": seed, **metrics(test_true, p["Predicted_Label"])})
        if VERIFY_SAVED_MODELS:
            m = CNN(); m.load_state_dict(load_trusted(a_file(name + ".pth")))
            verify_rows.append({"Run": f"CNN {pct} % seed {seed}", "Agreement": float((predict(m.to(DEVICE), test_loader) == p["Predicted_Label"].values).mean())})
TEST = pd.DataFrame(test_rows)
atomic_to_csv(TEST, DIRS["eval"] / "Model_A_all_test_results.csv")

original = pd.read_csv(a_file("Model_A_all_test_results.csv"))
check = TEST.merge(original, on=["Model", "Data_Percentage", "Seed"], suffixes=("", "_orig"), how="left")
for col in ("Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1"):
    assert np.allclose(check[col], check[col + "_orig"], atol=1e-9), col
print("All test metrics match the original Model_A_all_test_results.csv")
if verify_rows:
    VERIFY = pd.DataFrame(verify_rows)
    display(VERIFY)
    atomic_to_csv(VERIFY, DIRS["eval"] / "saved_weights_reproduce_predictions.csv")
    print(f"Lowest agreement between saved weights and saved predictions: {100 * VERIFY['Agreement'].min():.2f} % "
          "(tiny differences can come from CPU vs GPU arithmetic)")

sd = lambda s: s.std(ddof=1) if s.count() > 1 else np.nan
REPORT = TEST.groupby(["Model", "Data_Percentage"], sort=False).agg(
    N_Runs=("Accuracy", "size"), Accuracy_Mean=("Accuracy", "mean"), Accuracy_SD=("Accuracy", sd),
    Macro_Precision_Mean=("Macro_Precision", "mean"), Macro_Precision_SD=("Macro_Precision", sd),
    Macro_Recall_Mean=("Macro_Recall", "mean"), Macro_Recall_SD=("Macro_Recall", sd),
    Macro_F1_Mean=("Macro_F1", "mean"), Macro_F1_SD=("Macro_F1", sd)).reset_index()
atomic_to_csv(REPORT, DIRS["eval"] / "Model_A_report_results.csv")
fmt = lambda m, s: f"{100 * m:.2f}" + ("" if pd.isna(s) else f" ± {100 * s:.2f}")
display(pd.DataFrame({"Model": REPORT["Model"], "Training data": REPORT["Data_Percentage"].astype(str) + " %",
                      "Runs": REPORT["N_Runs"],
                      "Test accuracy %": [fmt(r.Accuracy_Mean, r.Accuracy_SD) for r in REPORT.itertuples()],
                      "Macro precision %": [fmt(r.Macro_Precision_Mean, r.Macro_Precision_SD) for r in REPORT.itertuples()],
                      "Macro recall %": [fmt(r.Macro_Recall_Mean, r.Macro_Recall_SD) for r in REPORT.itertuples()],
                      "Macro-F1 %": [fmt(r.Macro_F1_Mean, r.Macro_F1_SD) for r in REPORT.itertuples()]}))
print("Mean ± sample SD over 3 seeds; the majority baseline is deterministic (one value).")

# %% [markdown]
# ## A15 · Error analysis (CNN, seed 42 fixed in advance)
#
# Confusion matrices (rows = true class, columns = predicted class) and per-class scores for the CNN trained on 100 %
# and on 25 % of the data, typical misclassified test images, the most frequent confusions, and which errors disappear
# when more training data is used.

# %%
REPORTS = {}
fig, axes = plt.subplots(1, 2, figsize=(17, 7))
for ax, pct in zip(axes, (100, 25)):
    p = PRED[("CNN", pct, 42)]
    cm = confusion_matrix(p["True_Label"], p["Predicted_Label"], labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(DIRS["errors"] / f"CNN_{pct}percent_seed42_confusion_matrix.csv")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set(xlabel="Predicted class", ylabel="True class", title=f"CNN, {pct} % data, seed 42 — {int((p['True_Label'] != p['Predicted_Label']).sum())} errors")
    rep = pd.DataFrame(classification_report(p["True_Label"], p["Predicted_Label"], labels=list(range(NUM_CLASSES)),
                                             target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T
    rep.to_csv(DIRS["errors"] / f"CNN_{pct}percent_seed42_classification_report.csv")
    REPORTS[pct] = rep
plt.tight_layout()
plt.savefig(DIRS["errors"] / "CNN_confusion_matrices_seed42.png", dpi=150, bbox_inches="tight")
plt.show()
display(pd.DataFrame({f"F1 {pct} %": REPORTS[pct].loc[CLASS_NAMES, "f1-score"] for pct in (25, 100)}).round(4))

p = PRED[("CNN", 100, 42)]
wrong = p[p["True_Label"] != p["Predicted_Label"]]
pairs = wrong.groupby(["True_Label", "Predicted_Label"]).size().reset_index(name="Error_Count").sort_values("Error_Count", ascending=False)
pairs["True_Class"] = pairs["True_Label"].map(lambda i: CLASS_NAMES[i])
pairs["Predicted_Class"] = pairs["Predicted_Label"].map(lambda i: CLASS_NAMES[i])
atomic_to_csv(pairs, DIRS["errors"] / "CNN_100percent_seed42_confused_classes.csv")
print("Most frequent confusions, CNN 100 % seed 42 (true -> predicted):")
display(pairs[["True_Class", "Predicted_Class", "Error_Count"]].head(10))

samples = wrong.sample(n=15, random_state=42)          # same random sample as in the original analysis
fig, axes = plt.subplots(3, 5, figsize=(12, 8))
for ax, r in zip(axes.flat, samples.itertuples()):
    ax.imshow(raw_test.data[int(r.Index)].numpy(), cmap="gray")
    ax.set_title(f"#{r.Index}\ntrue: {CLASS_NAMES[r.True_Label]}\npred: {CLASS_NAMES[r.Predicted_Label]}", fontsize=8)
    ax.axis("off")
plt.suptitle("Misclassified test images — CNN, 100 % data, seed 42 (random sample)")
plt.tight_layout()
plt.savefig(DIRS["errors"] / "CNN_misclassified_images.png", dpi=150, bbox_inches="tight")
plt.show()

w25 = set(PRED[("CNN", 25, 42)].query("True_Label != Predicted_Label")["Index"])
w100 = set(wrong["Index"])
overlap = pd.DataFrame([{"Errors_25": len(w25), "Errors_100": len(w100), "Common": len(w25 & w100),
                         "Fixed_with_100": len(w25 - w100), "New_with_100": len(w100 - w25)}])
display(overlap)
atomic_to_csv(overlap, DIRS["errors"] / "CNN_25_vs_100_error_overlap.csv")

# %% [markdown]
# ## A16 · Comparison table and documentation
#
# Model A's part of the comparison. If Model B's final comparison file exists (written by the Model B notebook), the
# joint table with B1 / B2 / B3 is shown too (read-only).

# %%
cmp_rows = []
for r in REPORT.itertuples():
    v = CNN_VAL[CNN_VAL["Data_Percentage"] == r.Data_Percentage] if r.Model == "CNN" else None
    val_acc = (v["Validation_Accuracy"].mean(), v["Validation_Accuracy"].std(ddof=1)) if v is not None else \
        ((MLP_VAL["Validation_Accuracy"].mean(), MLP_VAL["Validation_Accuracy"].std(ddof=1)) if r.Model == "MLP" else (majority_val["Accuracy"], np.nan))
    cmp_rows.append({"Model": r.Model, "Training data": f"{r.Data_Percentage} %",
                     "Trainable params": {"CNN": CNN_PARAMS, "MLP": MLP_PARAMS}.get(r.Model, 0),
                     "Epochs (mean)": v["Completed_Epochs"].mean() if v is not None else (MLP_EPOCHS if r.Model == "MLP" else "—"),
                     "Validation acc. %": fmt(*val_acc), "Test acc. %": fmt(r.Accuracy_Mean, r.Accuracy_SD),
                     "Test macro-F1 %": fmt(r.Macro_F1_Mean, r.Macro_F1_SD)})
A_TABLE = pd.DataFrame(cmp_rows)
display(A_TABLE)
atomic_to_csv(A_TABLE, DIRS["comparison"] / "Model_A_comparison_rows.csv")

joint = PROJECT / "Fatima" / "Model_B_Final" / "11_Comparison" / "StyleVision_comparison_formatted.csv"
if joint.is_file():
    print("\nJoint comparison with Model B (from Fatima/Model_B_Final, read-only):")
    display(pd.read_csv(joint))
else:
    print("Model B comparison file not found yet.")

reqs = [f"torch=={str(torch.__version__).split('+')[0]}", f"torchvision=={str(torchvision.__version__).split('+')[0]}",
        f"numpy=={np.__version__}", f"pandas=={pd.__version__}", f"scikit-learn=={pkg_version('scikit-learn')}",
        f"matplotlib=={pkg_version('matplotlib')}", f"seaborn=={pkg_version('seaborn')}"]
atomic_write_text(DIRS["docs"] / "requirements.txt", "# Session that rebuilt the Model A results (Colab). Original training: local CPU, see Youmna/requirements.txt\n" + "\n".join(reqs) + "\n")
atomic_write_text(DIRS["config"] / "environment.json", json.dumps(ENVIRONMENT, indent=2))
atomic_write_text(DIRS["docs"] / "README.md", f"""# StyleVision — Model A (baselines + CNN from scratch)

FET312 Derin Öğrenme · Youmna Hawaj (22040301162) · Fatima Sams ALdien (22040301182)

## Run
Google Colab: Runtime > Run all (GPU optional). Drive must contain `MyDrive/Derin Öğrenme/StyleVision/` (with the space).
Local Jupyter: set `STYLEVISION_DIR` to the project folder.
`RUN_MODE = "reuse"` (default) rebuilds all tables and figures from the saved runs without training.
`RUN_MODE = "train"` trains only missing runs into `Model_A_Final/retrain/` (never overwrites the originals).

## Data
Fashion-MNIST (Zalando Research, MIT licence), torchvision copy in `Youmna/01_Dataset/data`;
split `Youmna/01_Dataset/dataset_indices.npz` (SHA256 `{SPLIT_SHA256}`): 54,000 train / 6,000 validation /
10,000 official test, 25 % subset = 13,500 images. Shared with Model B.

## Models
Majority class; MLP 784-128-10 (101,770 parameters, 10 epochs); CNN from scratch (153,962 parameters),
Adam lr {BEST_LR:g} (chosen on validation from {LEARNING_RATES}), batch {BATCH_SIZE}, up to {MAX_EPOCHS} epochs, early stopping patience {PATIENCE},
selection by validation accuracy; seeds {SEEDS}; data sizes 25 % and 100 %.

## Outputs
{chr(10).join(f"- `{v}/`" for v in SUB.values())}
""")
print("Model A notebook finished. Outputs in", OUT)
