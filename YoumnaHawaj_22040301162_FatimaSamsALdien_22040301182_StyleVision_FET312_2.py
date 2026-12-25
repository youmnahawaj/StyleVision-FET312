# Python export of the Colab notebook (percent format: "# %%" marks a cell). Run the .ipynb in Colab; see README.
# %% [markdown]
# # StyleVision — Model B: pretrained ResNet-18 (B1 / B2 / B3)
#
# **FET312 Derin Öğrenme · Istanbul Topkapı University · Dr. Yıldız Karadayı**  
# Student B: Fatima Sams ALdien (22040301182) · Student A: Youmna Hawaj (22040301162)
#
# **Research question.** On Fashion-MNIST, does transfer learning give better classification performance than a CNN
# trained from scratch, especially when training data is limited (25 % vs 100 % of the training split)?
#
# **What this notebook does.** It adapts an ImageNet-pretrained ResNet-18 in the three scenarios required by the
# course criteria and compares them with Model A (Youmna's baselines and CNN, read from her saved files — never retrained here).
#
# | Scenario | Starts from | Trainable | Frozen |
# |---|---|---|---|
# | **B1** feature extraction | ImageNet weights + new head | `fc` only | conv1, bn1, layer1–layer4 |
# | **B2** partial fine-tuning | best B1 of the same data size and seed | `layer4` + `fc` | conv1, bn1, layer1–layer3 |
# | **B3** full fine-tuning | the **same** best B1 (not B2) | everything | nothing |
#
# **Shared protocol (identical to Model A).** Same saved split file `dataset_indices.npz`, same 96×96 three-channel
# inputs and augmentation, batch 64, Adam, cross-entropy, early stopping (patience 5) on validation accuracy
# (ties broken by validation loss), seeds 42 / 123 / 2026, data sizes 25 % and 100 %. The test set is used once, at the end.
#
# **Order of the notebook.** B01–B07 set everything up. The training functions B10 and B12 are defined *before* they
# are used. Then B11 (learning-rate tuning), B08 (B1 runs), B09 (B2/B3 runs), B13–B18 (tables, curves, test, errors, comparison).
#
# **How to run.** Run all cells from the top. Finished work is detected on disk and reused, interrupted runs resume
# from their last epoch, so the notebook can be re-run safely after a Colab disconnect.
#
# > **Disclosure.** An earlier exploratory version of this notebook (kept untouched in `Fatima/outputs/` and backed up)
# > evaluated one older model on the test set. Those numbers are **not** used anywhere here: every setting below is
# > chosen on the validation set only, and the configuration is locked before the final test evaluation.

# %% [markdown]
# ## B01 · Environment setup and configuration

# %%
import os, sys

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
    os.chdir("/content")   # a valid working directory before torch / torchvision are imported
except ImportError:
    IN_COLAB = False

import copy, datetime, hashlib, io, json, math, platform, random, shutil, tempfile, time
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
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from IPython.display import display

# ---------------- switches (the only lines you normally change) ----------------
QUICK = False                 # True = fast trial of the whole notebook (tiny subsets, 1-2 epochs, separate folder)
RUN_SMOKE_TEST = True         # B07 + B12: short sanity and interrupt/resume checks (never touch the test set)
RUN_TUNING = True             # B11: runs only the learning-rate trials that are not finished yet
RUN_TRAINING = True           # B08/B09: trains only stage runs that are missing or interrupted
RUN_ONLY = None               # e.g. [(25, 42, "B1")] -> run only these (data %, seed, stage) combinations
FINAL_CONFIGS_LOCKED = True   # set True ONLY when all 18 runs are finished: locks the configs and runs the test once
RUN_TAG = ""                  # change (e.g. "v2") to restart with a changed protocol without overwriting old runs
BACKUP_LARGE_FILES = True     # also copy the old .pth files into the backup folder

# ---------------- shared protocol (same as Model A) ----------------
SEEDS = [42, 123, 2026]
DATA_PERCENTAGES = [25, 100]
STAGES = ["B1", "B2", "B3"]
BATCH_SIZE = 64
IMAGE_SIZE = 96
MEAN = [0.485, 0.456, 0.406]   # ImageNet statistics published with the pretrained weights
STD = [0.229, 0.224, 0.225]
PATIENCE = 5
NUM_CLASSES = 10
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ---------------- Model B budget and tuning ----------------
B1_MAX_EPOCHS = 10             # head-only stage
FT_MAX_EPOCHS = 20             # B2 and B3: +20 epochs from B1 -> at most 30 epochs in total, like Model A
LR_GRID = {"B1": [1e-3, 1e-4], "B2": [1e-4, 1e-5], "B3": [1e-4, 1e-5]}
PILOT_PERCENTAGE, PILOT_SEED, PILOT_EPOCHS = 25, 42, 5
ERROR_ANALYSIS_SEED = 42       # fixed in advance (not chosen from test results)
USE_AMP = False                # mixed precision is not used
NUM_WORKERS = 2 if IN_COLAB else 0

if QUICK:                      # trial run only: results are written to a separate folder and are never reported
    B1_MAX_EPOCHS, FT_MAX_EPOCHS, PILOT_EPOCHS = 2, 2, 1
    QUICK_N = {"train25": 128, "train100": 256, "val": 128, "test": 128}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()


def pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


ENVIRONMENT = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "torch": str(torch.__version__),
    "torchvision": str(torchvision.__version__),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit-learn": pkg_version("scikit-learn"),
    "matplotlib": pkg_version("matplotlib"),
    "seaborn": pkg_version("seaborn"),
    "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "cuda": torch.version.cuda if torch.cuda.is_available() else "none",
    "in_colab": IN_COLAB,
    "num_workers": NUM_WORKERS,
}
for key, value in ENVIRONMENT.items():
    print(f"{key:13s}: {value}")
if DEVICE.type != "cuda":
    print("\nNOTE: no GPU detected. In Colab choose Runtime > Change runtime type > GPU before training.")

# %% [markdown]
# Small helper functions used everywhere: file hashes, *atomic* saving (write a temporary file, then rename it, so a
# disconnect can never leave a half-written file) and seeding.

# %%
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_bytes(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def atomic_to_csv(df, path):
    atomic_write_text(path, df.to_csv(index=False))


def atomic_torch_save(obj, path):
    """Save with torch.save through a temporary file. Returns the SHA256 of the saved bytes."""
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    data = buffer.getvalue()
    atomic_write_bytes(path, data)
    return hashlib.sha256(data).hexdigest()


def load_trusted(path):
    """Load one of OUR OWN files. weights_only=True refuses arbitrary pickled code."""
    return torch.load(path, map_location="cpu", weights_only=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

# %% [markdown]
# ## B02 · Google Drive, project folders and backup of the original Model B files
#
# The notebook reads the **shared** dataset and split from `Youmna/01_Dataset` (read-only) and writes only inside
# `Fatima/Model_B_Final/`. Nothing under `Youmna/` and nothing in the old `Fatima/outputs/` is changed.
# On a local Jupyter installation set the environment variable `STYLEVISION_DIR` to the project folder.

# %%
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")   # choose the university account if asked
    PROJECT = Path("/content/drive/MyDrive/Derin Öğrenme/StyleVision")   # note the space in "Derin Öğrenme"
else:
    if "STYLEVISION_DIR" not in os.environ:
        raise RuntimeError("Set STYLEVISION_DIR to the local StyleVision project folder.")
    PROJECT = Path(os.environ["STYLEVISION_DIR"]).expanduser().resolve()

if not PROJECT.is_dir():
    raise FileNotFoundError(f"Project folder missing: {PROJECT}")
print("Project folders:", sorted(p.name for p in PROJECT.iterdir() if p.is_dir()))

A_DIR = PROJECT / "Youmna"                      # Model A: read-only
DATA_ROOT = A_DIR / "01_Dataset" / "data"       # torchvision FashionMNIST root
SPLIT_PATH = A_DIR / "01_Dataset" / "dataset_indices.npz"
B_DIR = PROJECT / "Fatima"                      # Model B
for folder in (A_DIR, DATA_ROOT, B_DIR):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
if not SPLIT_PATH.is_file():
    raise FileNotFoundError(f"Shared split file missing: {SPLIT_PATH}. Do not create a new one - ask for the original.")

FINAL_ROOT = B_DIR / "Model_B_Final"
OUT = FINAL_ROOT / "_quick_trial" if QUICK else FINAL_ROOT
SUBFOLDERS = {
    "config": "01_Configuration", "sanity": "02_Sanity_Checks", "tuning": "03_Hyperparameter_Tuning",
    "B1": "04_B1_Feature_Extraction", "B2": "05_B2_Partial_Fine_Tuning", "B3": "06_B3_Full_Fine_Tuning",
    "seeds": "07_Data_Size_and_Seeds", "curves": "08_Learning_Curves", "eval": "09_Final_Evaluation",
    "errors": "10_Error_Analysis", "comparison": "11_Comparison", "docs": "12_Documentation",
}
DIRS = {key: OUT / name for key, name in SUBFOLDERS.items()}
for folder in DIRS.values():
    folder.mkdir(parents=True, exist_ok=True)
(DIRS["eval"] / "predictions").mkdir(exist_ok=True)

print("Data  :", DATA_ROOT)
print("Split :", SPLIT_PATH)
print("Output:", OUT)
_usage = shutil.disk_usage(PROJECT)
print(f"Drive space: {_usage.free / 1e9:.1f} GB free of {_usage.total / 1e9:.1f} GB (the 18 runs need about 1.5 GB)")

atomic_write_json(DIRS["config"] / "environment.json", ENVIRONMENT)
atomic_write_json(DIRS["config"] / "config.json", {
    "seeds": SEEDS, "data_percentages": DATA_PERCENTAGES, "stages": STAGES, "batch_size": BATCH_SIZE,
    "image_size": IMAGE_SIZE, "mean": MEAN, "std": STD, "patience": PATIENCE,
    "b1_max_epochs": B1_MAX_EPOCHS, "finetune_max_epochs": FT_MAX_EPOCHS, "lr_grid": LR_GRID,
    "pilot": {"percentage": PILOT_PERCENTAGE, "seed": PILOT_SEED, "epochs": PILOT_EPOCHS},
    "optimizer": "Adam", "loss": "CrossEntropyLoss", "use_amp": USE_AMP,
    "selection_rule": "highest validation accuracy; ties -> lower validation loss of the same epoch",
    "error_analysis_seed": ERROR_ANALYSIS_SEED, "run_tag": RUN_TAG, "quick": QUICK,
})

# %% [markdown]
# **Backup.** Before anything else, the original Model B notebook and the old `outputs/` folder are copied once to
# `Model_B_Final/00_Original_Backup/<date>/` together with a list of file hashes. The originals stay where they are.
# They are *legacy exploratory* results (direct fine-tuning, one seed, re-created split) and are not used below.

# %%
BACKUP_ROOT = FINAL_ROOT / "00_Original_Backup"
existing_backups = sorted(BACKUP_ROOT.glob("*/backup_manifest.json"))
if existing_backups:
    print("Backup already exists:", existing_backups[-1].parent)
else:
    backup_dir = BACKUP_ROOT / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []
    for src in sorted(B_DIR.rglob("*")):
        if not src.is_file() or FINAL_ROOT in src.parents:
            continue
        rel = src.relative_to(B_DIR)
        size = src.stat().st_size
        is_dataset_copy = rel.parts[0] == "data"                 # old private dataset copy: listed, not copied
        is_large = size > 5 * 1024 * 1024
        do_copy = (not is_dataset_copy) and (BACKUP_LARGE_FILES or not is_large)
        if do_copy:
            target = backup_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
        rows.append({"file": rel.as_posix(), "bytes": size, "copied": do_copy,
                     "modified": datetime.datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds"),
                     "sha256": None if is_dataset_copy else sha256_file(src)})
    backup_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(backup_dir / "backup_manifest.json", {
        "created": datetime.datetime.now().isoformat(timespec="seconds"), "source": str(B_DIR),
        "note": "Legacy exploratory Model B files. Not used for the final results.", "files": rows})
    print(f"Backup created: {backup_dir}  ({sum(r['copied'] for r in rows)} files copied, {len(rows)} listed)")

legacy = [{"file": p.relative_to(B_DIR).as_posix(), "bytes": p.stat().st_size, "status": "legacy exploratory - not used"}
          for p in sorted((B_DIR / "outputs").glob("*"))] if (B_DIR / "outputs").is_dir() else []
if legacy:
    atomic_to_csv(pd.DataFrame(legacy), DIRS["config"] / "legacy_outputs_inventory.csv")
    print(f"Legacy files in Fatima/outputs: {len(legacy)} (kept untouched)")

# %% [markdown]
# ## B03 · Dataset and the shared, saved split
#
# Fashion-MNIST is loaded with `download=False` from the same torchvision folder Model A used, and the split comes from
# Model A's `dataset_indices.npz` — it is **not** re-created. The checks below prove that the indices are unique, do not
# overlap, cover all 60,000 training images, and are perfectly balanced. The SHA256 of the split file is stored with every run.

# %%
with np.load(SPLIT_PATH, allow_pickle=False) as z:
    train_idx = z["train_indices"].astype(np.int64)
    val_idx = z["val_indices"].astype(np.int64)
    small_idx = z["train_25_indices"].astype(np.int64)

assert tuple(map(len, (train_idx, val_idx, small_idx))) == (54000, 6000, 13500)
assert all(len(np.unique(x)) == len(x) for x in (train_idx, val_idx, small_idx)), "duplicate indices"
assert np.array_equal(np.sort(np.r_[train_idx, val_idx]), np.arange(60000)), "train+val must cover 0..59999 exactly once"
assert np.isin(small_idx, train_idx).all(), "the 25 % subset must be inside the training split"
SPLIT_SHA256 = sha256_file(SPLIT_PATH)

raw_train = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False)    # no transform: used for checks/plots
raw_test = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=False)
assert len(raw_train) == 60000 and len(raw_test) == 10000
assert tuple(raw_train.data.shape[1:]) == (28, 28) and raw_train.data.dtype == torch.uint8
assert list(raw_train.classes) == CLASS_NAMES, raw_train.classes

rows = []
for name, labels, per_class in [("train 100 %", raw_train.targets[train_idx], 5400),
                                ("train 25 %", raw_train.targets[small_idx], 1350),
                                ("validation", raw_train.targets[val_idx], 600),
                                ("test (official)", raw_test.targets, 1000)]:
    counts = torch.bincount(labels, minlength=NUM_CLASSES).tolist()
    assert counts == [per_class] * NUM_CLASSES, (name, counts)
    rows.append({"Part": name, "Images": len(labels), **dict(zip(CLASS_NAMES, counts))})
split_table = pd.DataFrame(rows)
display(split_table)
atomic_to_csv(split_table, DIRS["sanity"] / "split_distribution.csv")

raw_dir = DATA_ROOT / "FashionMNIST" / "raw"
atomic_write_json(DIRS["config"] / "split_manifest.json", {
    "split_file": str(SPLIT_PATH.relative_to(PROJECT)), "split_sha256": SPLIT_SHA256,
    "keys": {"train_indices": 54000, "val_indices": 6000, "train_25_indices": 13500},
    "checks": ["unique", "train/val disjoint", "covers 0..59999", "25 % inside train", "balanced classes"],
    "raw_files_sha256": {p.name: sha256_file(p) for p in sorted(raw_dir.glob("*ubyte"))},
    "note": "Split created by Model A (stratified, random_state=42). Model B only reads it.",
})
print("Split SHA256:", SPLIT_SHA256)

# %% [markdown]
# ## B04 · Preprocessing and data loaders
#
# Exactly the inputs of Model A's CNN: resize to 96×96, repeat the grey channel three times, normalise with the ImageNet
# mean/std. Augmentation (horizontal flip, ±10° rotation) is applied to **training images only**. Loaders are seeded so
# that a run can be repeated.
#
# *Adaptation to note in the report:* the official ResNet-18 preprocessing uses 224×224 crops. We keep 96×96 so that
# Model A and Model B see identical inputs and the training fits the compute budget. The ImageNet mean/std are fixed
# constants that come with the weights; they were not computed from Fashion-MNIST or from the test set.

# %%
TRAIN_TF_DESC = "Resize(96,96) > Grayscale(3 channels) > RandomHorizontalFlip(0.5) > RandomRotation(10) > ToTensor > Normalize(ImageNet mean/std)"
EVAL_TF_DESC = "Resize(96,96) > Grayscale(3 channels) > ToTensor > Normalize(ImageNet mean/std)"

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_src = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False, transform=train_transform)
val_src = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=False, transform=eval_transform)
test_src = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=False, transform=eval_transform)

TEST_INDICES = np.arange(len(test_src))
if QUICK:
    small_used, train_used, val_used = small_idx[:QUICK_N["train25"]], train_idx[:QUICK_N["train100"]], val_idx[:QUICK_N["val"]]
    TEST_INDICES = TEST_INDICES[:QUICK_N["test"]]
else:
    small_used, train_used, val_used = small_idx, train_idx, val_idx

TRAINSETS = {25: Subset(train_src, small_used.tolist()), 100: Subset(train_src, train_used.tolist())}
VALSET = Subset(val_src, val_used.tolist())
TESTSET = Subset(test_src, TEST_INDICES.tolist())     # only used in B16, after the configuration lock
TEST_LABELS = raw_test.targets.numpy()[TEST_INDICES]


def make_loader(dataset, shuffle=False, generator=None, workers=None):
    workers = NUM_WORKERS if workers is None else workers
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=workers,
                      generator=generator, worker_init_fn=seed_worker,
                      pin_memory=DEVICE.type == "cuda", drop_last=False)


set_seed(SEEDS[0])
sample_x, sample_y = next(iter(make_loader(TRAINSETS[25], shuffle=True,
                                           generator=torch.Generator().manual_seed(SEEDS[0]), workers=0)))
print("Batch images:", tuple(sample_x.shape), sample_x.dtype, "| labels:", tuple(sample_y.shape), sample_y.dtype)
assert tuple(sample_x.shape[1:]) == (3, IMAGE_SIZE, IMAGE_SIZE) and sample_y.dtype == torch.int64
print("Sizes -> train 25 %:", len(TRAINSETS[25]), "| train 100 %:", len(TRAINSETS[100]),
      "| validation:", len(VALSET), "| test:", len(TESTSET))

mean_t, std_t = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
fig, axes = plt.subplots(1, 8, figsize=(14, 2.2))
for ax, img, lab in zip(axes, sample_x, sample_y):
    ax.imshow((img * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy())
    ax.set_title(CLASS_NAMES[int(lab)], fontsize=8)
    ax.axis("off")
fig.suptitle("Augmented training inputs (96×96, 3 channels)", fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## B05 · Pretrained weights and their source
#
# Weights: `torchvision.models.ResNet18_Weights.IMAGENET1K_V1` (He et al., *Deep Residual Learning for Image
# Recognition*, CVPR 2016; trained on ImageNet-1k). The file is downloaded once from the official PyTorch server, cached
# in the project folder and its hash is checked.
#
# *Pre-training data vs. our test set:* ImageNet-1k consists of colour photographs collected from the web, Fashion-MNIST
# of 28×28 grey product images from Zalando's catalogue — two separate collections. This is a provenance argument;
# an image-by-image duplicate search against ImageNet was not performed.

# %%
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
PRETRAINED_DIR = FINAL_ROOT / "_pretrained_cache"
PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
torch.hub.set_dir(str(PRETRAINED_DIR))
_ = WEIGHTS.get_state_dict(progress=False, check_hash=True)           # downloads only if not cached yet
weights_file = PRETRAINED_DIR / "checkpoints" / Path(WEIGHTS.url).name
PRETRAINED_SHA256 = sha256_file(weights_file)
assert PRETRAINED_SHA256.startswith("f37072fd"), "unexpected pretrained weight file"

official_tf = WEIGHTS.transforms()
atomic_write_json(DIRS["config"] / "pretrained_source.json", {
    "model": "ResNet-18", "weights": "ResNet18_Weights.IMAGENET1K_V1", "url": WEIGHTS.url,
    "sha256": PRETRAINED_SHA256, "pretraining_data": "ImageNet-1k (ILSVRC-2012)",
    "official_preprocessing": {"resize": list(official_tf.resize_size), "crop": list(official_tf.crop_size),
                               "mean": list(official_tf.mean), "std": list(official_tf.std)},
    "our_preprocessing": {"train": TRAIN_TF_DESC, "eval": EVAL_TF_DESC},
    "adaptation": "96x96 inputs (not 224) and grey images repeated on 3 channels, to match Model A and the compute budget",
    "reference": "K. He, X. Zhang, S. Ren, J. Sun, Deep Residual Learning for Image Recognition, CVPR 2016, pp. 770-778",
    "docs": "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html",
    "overlap_check": "provenance only (ImageNet web photos vs. Zalando catalogue images); no image-level duplicate audit",
})
print("Weights :", WEIGHTS.url)
print("SHA256  :", PRETRAINED_SHA256)
print("Official preprocessing: resize", official_tf.resize_size, "-> crop", official_tf.crop_size,
      "| mean", official_tf.mean, "| std", official_tf.std)
print("Ours    :", EVAL_TF_DESC)

# %% [markdown]
# ## B06 · Architecture and the three scenarios
#
# ResNet-18 = a stem (conv1, bn1) + four residual stages (layer1–layer4) + global average pooling + a fully connected
# layer. The 1000-class ImageNet layer is replaced by a new `Linear(512, 10)`.
#
# * `build_model("B1", seed)` loads the ImageNet weights, adds the new head and freezes everything except the head.
# * `build_model("B2" or "B3", seed, b1_best_state)` starts from the **best B1 weights** and unfreezes `layer4 + fc` (B2)
#   or all layers (B3).
# * `configure_train_mode` keeps BatchNorm layers of frozen parts in evaluation mode. Freezing the parameters alone is not
#   enough: in training mode BatchNorm would still update its running mean/variance.

# %%
FROZEN_LAYERS = {"B1": "conv1, bn1, layer1-layer4 (whole backbone)", "B2": "conv1, bn1, layer1-layer3", "B3": "none"}
TRAINABLE_LAYERS = {"B1": "fc", "B2": "layer4 + fc", "B3": "all layers"}
EXPECTED_TRAINABLE = {"B1": 5130, "B2": 8398858, "B3": 11181642}
TOTAL_PARAMS = 11181642


def build_model(stage, seed, b1_best_state=None):
    set_seed(seed)
    if stage == "B1":
        model = resnet18(weights=WEIGHTS)                               # ImageNet weights
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)        # new head, initialised from the seed
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
    elif stage in ("B2", "B3"):
        if b1_best_state is None:
            raise ValueError("The matching B1 best weights are required for B2/B3")
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        model.load_state_dict(b1_best_state, strict=True)              # start from B1, not from ImageNet and not from B2
        for p in model.parameters():
            p.requires_grad = (stage == "B3")
        if stage == "B2":
            for module in (model.layer4, model.fc):
                for p in module.parameters():
                    p.requires_grad = True
    else:
        raise ValueError(stage)
    model = model.to(DEVICE)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total == TOTAL_PARAMS, total
    assert trainable == EXPECTED_TRAINABLE[stage], (stage, trainable)
    return model


def configure_train_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()            # frozen BatchNorm: keep its running statistics fixed


_b1 = build_model("B1", SEEDS[0])
_b1_state = {k: v.detach().cpu().clone() for k, v in _b1.state_dict().items()}
rows = []
for stage in STAGES:
    m = _b1 if stage == "B1" else build_model(stage, SEEDS[0], _b1_state)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    rows.append({"Scenario": stage, "Trainable_Layers": TRAINABLE_LAYERS[stage], "Frozen_Layers": FROZEN_LAYERS[stage],
                 "Trainable_Parameters": trainable, "Frozen_Parameters": TOTAL_PARAMS - trainable,
                 "Total_Parameters": TOTAL_PARAMS, "Trainable_Percent": round(100 * trainable / TOTAL_PARAMS, 2)})
params_table = pd.DataFrame(rows)
display(params_table)
atomic_to_csv(params_table, DIRS["sanity"] / "model_params.csv")
print("Parameters per block:",
      {name: sum(p.numel() for p in child.parameters()) for name, child in _b1.named_children() if sum(p.numel() for p in child.parameters())})
print("For comparison - Model A CNN: 153,962 trainable parameters, MLP baseline: 101,770.")
del m

# %% [markdown]
# ## B07 · Sanity check (one batch, no test data)
#
# For each scenario one training step is done on a single batch. The check confirms that the loss is finite, that only
# the intended layers receive gradients, and that BatchNorm statistics change **only** in layers that are being trained.

# %%
def one_step_check(stage):
    model = build_model(stage, SEEDS[0], None if stage == "B1" else _b1_state)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    stem_before = model.bn1.running_mean.clone()
    last_before = model.layer4[0].bn1.running_mean.clone()
    configure_train_mode(model)
    x, y = sample_x.to(DEVICE), sample_y.to(DEVICE)
    logits = model(x)
    loss = criterion(logits, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    with_grad = [n for n, p in model.named_parameters() if p.grad is not None]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert with_grad == trainable, "gradients do not match the trainable layers"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    result = {"Scenario": stage, "Logits_Shape": tuple(logits.shape), "Loss": round(loss.item(), 4),
              "Loss_Finite": bool(torch.isfinite(loss)), "Layers_With_Gradient": len(with_grad),
              "Stem_BN_Changed": not torch.equal(stem_before, model.bn1.running_mean),
              "Layer4_BN_Changed": not torch.equal(last_before, model.layer4[0].bn1.running_mean)}
    expected = {"B1": (False, False), "B2": (False, True), "B3": (True, True)}[stage]
    assert (result["Stem_BN_Changed"], result["Layer4_BN_Changed"]) == expected, result
    assert tuple(logits.shape) == (len(y), NUM_CLASSES) and result["Loss_Finite"]
    return result


if RUN_SMOKE_TEST:
    sanity_table = pd.DataFrame([one_step_check(stage) for stage in STAGES])
    display(sanity_table)
    atomic_to_csv(sanity_table, DIRS["sanity"] / "one_batch_sanity_check.csv")
    print("Sanity check passed: finite loss, correct gradients, frozen BatchNorm statistics stay fixed.")
del _b1

# %% [markdown]
# ## B10 · Training loop (defined here because B11, B08 and B09 use it)
#
# One function trains for one epoch, one evaluates. Loss and accuracy are averaged over **images** (weighted by batch
# size). Evaluation always uses `model.eval()` and `torch.no_grad()`.
# `is_better` is the selection rule shared with Model A: higher validation accuracy wins; if equal, lower validation loss.

# %%
def train_epoch(model, loader, optimizer):
    configure_train_mode(model)
    loss_sum = correct = count = 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        n = y.size(0)
        loss_sum += loss.item() * n
        correct += (logits.argmax(1) == y).sum().item()
        count += n
    return loss_sum / count, correct / count


@torch.no_grad()
def evaluate_epoch(model, loader):
    model.eval()
    loss_sum = correct = count = 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        logits = model(x)
        n = y.size(0)
        loss_sum += criterion(logits, y).item() * n
        correct += (logits.argmax(1) == y).sum().item()
        count += n
    return loss_sum / count, correct / count


def is_better(val_acc, val_loss, best_acc, best_loss):
    return val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

# %% [markdown]
# ## B12 · Early stopping, checkpoints and resume
#
# `run_stage` trains one scenario for one data size and one seed:
#
# * a **new Adam optimizer** on the trainable parameters, early stopping after 5 epochs without improvement;
# * after **every epoch** it saves a resumable checkpoint (model, optimizer, history, early-stopping counters and all
#   random-number states) and, when the model improved, the best weights — the reported accuracy and loss always come
#   from the *same* best epoch;
# * if a checkpoint exists it **resumes**; if the run is finished it is **reused** without training;
# * a checkpoint made with a different configuration (learning rate, split, parent B1 weights, …) is refused, so results
#   of different protocols can never be mixed.

# %%
def run_prefix(stage, pct, seed):
    return f"ResNet_{stage}_{pct}percent_seed{seed}" + (f"_{RUN_TAG}" if RUN_TAG else "")


def make_config(stage, pct, seed, lr, max_epochs, n_train, n_val, parent_sha):
    return {"model": "ResNet-18", "weights": "IMAGENET1K_V1", "weights_sha256": PRETRAINED_SHA256,
            "stage": stage, "data_percentage": pct, "n_train": n_train, "n_val": n_val, "seed": seed,
            "learning_rate": lr, "optimizer": "Adam", "loss": "CrossEntropyLoss", "batch_size": BATCH_SIZE,
            "max_epochs": max_epochs, "patience": PATIENCE, "image_size": IMAGE_SIZE, "mean": MEAN, "std": STD,
            "train_transform": TRAIN_TF_DESC, "eval_transform": EVAL_TF_DESC, "use_amp": USE_AMP,
            "split_sha256": SPLIT_SHA256, "parent_b1_sha256": parent_sha, "quick": QUICK}


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def get_rng_state(generator):
    py, npy = random.getstate(), np.random.get_state()
    return {"python": [py[0], list(py[1]), py[2]],
            "numpy": [npy[0], torch.from_numpy(npy[1].astype(np.int64)), int(npy[2]), int(npy[3]), float(npy[4])],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state()}


def set_rng_state(state, generator):
    py, npy = state["python"], state["numpy"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    np.random.set_state((npy[0], npy[1].numpy().astype(np.uint32), npy[2], npy[3], npy[4]))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])


def summarize(ckpt):
    """One table row for a finished run (taken from its checkpoint, never typed by hand)."""
    cfg, hist = ckpt["config"], ckpt["history"]
    best = hist[ckpt["best_epoch"] - 1]
    stage_time = sum(h["Epoch_Time_Sec"] for h in hist)
    return {"Model": "ResNet-18", "Scenario": cfg["stage"], "Data_Percentage": cfg["data_percentage"],
            "Seed": cfg["seed"], "Completed_Epochs": len(hist), "Best_Epoch": ckpt["best_epoch"],
            "Validation_Accuracy": best["Val_Accuracy"], "Validation_Loss": best["Val_Loss"],
            "Train_Accuracy_At_Best": best["Train_Accuracy"], "Stop_Reason": ckpt["stop_reason"],
            "Trainable_Parameters": EXPECTED_TRAINABLE[cfg["stage"]], "Total_Parameters": TOTAL_PARAMS,
            "Frozen_Layers": FROZEN_LAYERS[cfg["stage"]], "Learning_Rate": cfg["learning_rate"],
            "Stage_Time_Sec": stage_time, "Cumulative_Time_Sec": ckpt["parent_time_sec"] + stage_time,
            "Cumulative_Epochs": ckpt["parent_epochs"] + len(hist), "Device": ckpt["device"],
            "Split_SHA256": cfg["split_sha256"], "Parent_B1_SHA256": cfg["parent_b1_sha256"],
            "Best_Weights_SHA256": ckpt["best_sha256"], "Config_ID": ckpt["config_id"]}


def run_stage(stage, pct, seed, lr, max_epochs, out_dir, trainset, valset, parent_path=None,
              parent_time_sec=0.0, parent_epochs=0, stop_after=None, workers=None, verbose=True):
    """Train (or resume, or reuse) one stage run. Returns a summary dict, or None if stopped by `stop_after`."""
    out_dir = Path(out_dir)
    prefix = run_prefix(stage, pct, seed)
    best_path, ckpt_path, hist_path = out_dir / f"{prefix}.pth", out_dir / f"{prefix}_checkpoint.pth", out_dir / f"{prefix}_history.csv"
    parent_sha = sha256_file(parent_path) if parent_path is not None else None
    config = make_config(stage, pct, seed, lr, max_epochs, len(trainset), len(valset), parent_sha)
    cid = config_id(config)

    ckpt = load_trusted(ckpt_path) if ckpt_path.is_file() else None
    if ckpt is not None and ckpt["config_id"] != cid:
        raise RuntimeError(f"{prefix}: a checkpoint with a DIFFERENT configuration exists ({ckpt['config_id']} vs {cid}). "
                           "It is not reused and not overwritten. Set RUN_TAG to start a separate run.")
    if ckpt is not None and ckpt["status"] == "completed":
        if not best_path.is_file() or sha256_file(best_path) != ckpt["best_sha256"]:
            raise RuntimeError(f"{prefix}: best weights are missing or were changed after the run finished.")
        if verbose:
            print(f"[reuse ] {prefix}: finished earlier, best epoch {ckpt['best_epoch']}, "
                  f"val acc {ckpt['best_val_acc']:.4f}")
        return {**summarize(ckpt), "Reused": True}

    b1_state = load_trusted(parent_path) if parent_path is not None else None
    model = build_model(stage, seed, b1_state)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)   # fresh optimizer per stage
    generator = torch.Generator().manual_seed(seed)
    train_loader = make_loader(trainset, shuffle=True, generator=generator, workers=workers)
    val_loader = make_loader(valset, shuffle=False, workers=workers)

    epoch, history, counter = 0, [], 0
    best_epoch, best_acc, best_loss, best_sha = 0, -math.inf, math.inf, None
    if ckpt is not None:                                   # interrupted run -> continue exactly where it stopped
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        epoch, history, counter = ckpt["epoch"], ckpt["history"], ckpt["counter"]
        best_epoch, best_acc, best_loss, best_sha = ckpt["best_epoch"], ckpt["best_val_acc"], ckpt["best_val_loss"], ckpt["best_sha256"]
        set_rng_state(ckpt["rng"], generator)
        if best_epoch and (not best_path.is_file() or sha256_file(best_path) != best_sha):
            raise RuntimeError(f"{prefix}: best weights do not match the checkpoint.")
        if verbose:
            print(f"[resume] {prefix}: continuing after epoch {epoch}")
    elif verbose:
        print(f"[start ] {prefix}: lr={lr:g}, up to {max_epochs} epochs, {len(trainset)} training images")

    def save_checkpoint(status, stop_reason=None, keep_tensors=True):
        atomic_torch_save({
            "config": config, "config_id": cid, "status": status, "stop_reason": stop_reason, "epoch": epoch,
            "history": history, "counter": counter, "best_epoch": best_epoch, "best_val_acc": best_acc,
            "best_val_loss": best_loss, "best_sha256": best_sha,
            "parent_time_sec": parent_time_sec, "parent_epochs": parent_epochs,
            "device": ENVIRONMENT["gpu"] if DEVICE.type == "cuda" else "cpu", "torch": str(torch.__version__),
            "num_workers": NUM_WORKERS if workers is None else workers,
            "model": model.state_dict() if keep_tensors else None,
            "optimizer": optimizer.state_dict() if keep_tensors else None,
            "rng": get_rng_state(generator) if keep_tensors else None,
        }, ckpt_path)

    ran_now = 0
    while epoch < max_epochs and counter < PATIENCE:
        if stop_after is not None and ran_now >= stop_after:
            print(f"[pause ] {prefix}: stopped on purpose after epoch {epoch} (interruption test)")
            return None
        start = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer)
        val_loss, val_acc = evaluate_epoch(model, val_loader)
        epoch += 1
        ran_now += 1
        history.append({"Epoch": epoch, "Train_Loss": train_loss, "Train_Accuracy": train_acc,
                        "Val_Loss": val_loss, "Val_Accuracy": val_acc, "Epoch_Time_Sec": time.time() - start,
                        "Stage": stage, "Data_Percentage": pct, "Seed": seed, "Learning_Rate": lr})
        improved = is_better(val_acc, val_loss, best_acc, best_loss)
        if improved:
            best_epoch, best_acc, best_loss, counter = epoch, val_acc, val_loss, 0
            best_sha = atomic_torch_save(cpu_state(model), best_path)       # accuracy and loss of the SAME epoch
        else:
            counter += 1
        save_checkpoint("running")
        atomic_to_csv(pd.DataFrame(history), hist_path)
        if verbose:
            print(f"  epoch {epoch:2d}/{max_epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} | {history[-1]['Epoch_Time_Sec']:.0f}s | "
                  + ("best so far" if improved else f"no improvement {counter}/{PATIENCE}"))

    stop_reason = "early stopping" if counter >= PATIENCE else "epoch budget reached"
    save_checkpoint("completed", stop_reason, keep_tensors=False)   # small final record; best weights are in the .pth file
    atomic_to_csv(pd.DataFrame(history), hist_path)
    final = load_trusted(ckpt_path)
    if verbose:
        print(f"[done  ] {prefix}: {stop_reason} after {epoch} epochs | best epoch {best_epoch} | "
              f"val acc {best_acc:.4f} | val loss {best_loss:.4f}")
    del model, optimizer, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {**summarize(final), "Reused": False}

# %% [markdown]
# **Controlled interrupt / resume test** (small subset, temporary folder, validation data only).
# A short B1 run is trained (a) without interruption and (b) stopped after one epoch and resumed.
# Both must give the same history and the same weights. The test also checks that a finished run is reused, that a
# checkpoint with another configuration is refused, and that B2/B3 start from the B1 weights.

# %%
if RUN_SMOKE_TEST:
    scratch = Path(tempfile.mkdtemp(prefix="stylevision_smoke_"))
    n_smoke = 128 if DEVICE.type == "cpu" else 512
    smoke_train = Subset(train_src, small_idx[:n_smoke].tolist())
    smoke_val = Subset(val_src, val_idx[:n_smoke].tolist())
    kw = dict(pct=25, seed=SEEDS[0], trainset=smoke_train, valset=smoke_val, workers=0)
    (scratch / "ref").mkdir(); (scratch / "int").mkdir()

    ref = run_stage("B1", lr=1e-3, max_epochs=2, out_dir=scratch / "ref", **kw)
    assert run_stage("B1", lr=1e-3, max_epochs=2, out_dir=scratch / "int", stop_after=1, **kw) is None
    resumed = run_stage("B1", lr=1e-3, max_epochs=2, out_dir=scratch / "int", **kw)

    cols = ["Train_Loss", "Train_Accuracy", "Val_Loss", "Val_Accuracy"]
    h_ref = pd.read_csv(scratch / "ref" / f"{run_prefix('B1', 25, SEEDS[0])}_history.csv")
    h_int = pd.read_csv(scratch / "int" / f"{run_prefix('B1', 25, SEEDS[0])}_history.csv")
    history_diff = float(np.abs(h_ref[cols].values - h_int[cols].values).max())
    w_ref = load_trusted(scratch / "ref" / f"{run_prefix('B1', 25, SEEDS[0])}.pth")
    w_int = load_trusted(scratch / "int" / f"{run_prefix('B1', 25, SEEDS[0])}.pth")
    weight_diff = max(float((w_ref[k].float() - w_int[k].float()).abs().max()) for k in w_ref)
    assert len(h_int) == 2 and history_diff < 1e-5 and weight_diff < 1e-5, (history_diff, weight_diff)

    again = run_stage("B1", lr=1e-3, max_epochs=2, out_dir=scratch / "int", **kw)
    assert again["Reused"] and again["Validation_Accuracy"] == resumed["Validation_Accuracy"]
    try:
        run_stage("B1", lr=5e-4, max_epochs=2, out_dir=scratch / "int", **kw)
        refused = False
    except RuntimeError:
        refused = True
    assert refused, "a checkpoint with a different configuration must be refused"

    parent = scratch / "ref" / f"{run_prefix('B1', 25, SEEDS[0])}.pth"
    smoke_rows = [ref]
    for stage in ("B2", "B3"):
        smoke_rows.append(run_stage(stage, lr=1e-4, max_epochs=1, out_dir=scratch / "ref", parent_path=parent,
                                    parent_time_sec=ref["Stage_Time_Sec"], parent_epochs=ref["Completed_Epochs"], **kw))
        assert smoke_rows[-1]["Parent_B1_SHA256"] == ref["Best_Weights_SHA256"]
    smoke_log = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "device": ENVIRONMENT["gpu"],
                 "images": n_smoke, "resume_max_history_difference": history_diff,
                 "resume_max_weight_difference": weight_diff, "finished_run_reused": bool(again["Reused"]),
                 "different_config_refused": refused,
                 "stages": [{k: r[k] for k in ("Scenario", "Completed_Epochs", "Validation_Accuracy", "Validation_Loss",
                                               "Trainable_Parameters", "Stage_Time_Sec")} for r in smoke_rows],
                 "note": "tiny subset, validation data only; these numbers are a functional test, not results"}
    atomic_write_json(DIRS["sanity"] / "smoke_test_log.json", smoke_log)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"\nInterrupt/resume test passed: max history difference {history_diff:.2e}, max weight difference {weight_diff:.2e}")
    print("Finished run reused:", again["Reused"], "| different configuration refused:", refused)

# %% [markdown]
# ## B11 · Learning-rate tuning (validation set only)
#
# A small grid search, **25 % training data, seed 42, 5 epochs per trial, no test data**:
#
# | Scenario | Candidates | Starting point |
# |---|---|---|
# | B1 | 1e-3, 1e-4 | ImageNet weights + new head (same initialisation for both) |
# | B2 | 1e-4, 1e-5 | best epoch of the selected B1 pilot trial (same for both) |
# | B3 | 1e-4, 1e-5 | the same B1 pilot weights |
#
# Six trials in total. Each trial is judged by its best epoch (accuracy first, loss as tie-break). The selected rate of
# each scenario is then used unchanged for all data sizes and seeds.

# %%
def run_trial(stage, lr, origin_path=None):
    name = f"trial_{stage}_lr{lr:g}"
    result_path, hist_path = DIRS["tuning"] / f"{name}_result.json", DIRS["tuning"] / f"{name}_history.csv"
    best_path = DIRS["tuning"] / f"pilot_{stage}_lr{lr:g}_best.pth"
    origin_sha = sha256_file(origin_path) if origin_path is not None else None
    trainset = TRAINSETS[PILOT_PERCENTAGE]
    config = make_config(stage, PILOT_PERCENTAGE, PILOT_SEED, lr, PILOT_EPOCHS, len(trainset), len(VALSET), origin_sha)
    config["purpose"] = "learning-rate pilot"
    cid = config_id(config)
    if result_path.is_file():
        saved = json.loads(result_path.read_text())
        if saved["Config_ID"] == cid:
            print(f"[reuse ] {name}: best val acc {saved['Best_Val_Accuracy']:.4f}")
            return saved
        raise RuntimeError(f"{name}: a trial with a different configuration exists. Set RUN_TAG or use a new folder.")
    if not RUN_TUNING:
        raise RuntimeError(f"{name} is missing and RUN_TUNING is False.")

    model = build_model(stage, PILOT_SEED, load_trusted(origin_path) if origin_path is not None else None)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    generator = torch.Generator().manual_seed(PILOT_SEED)
    train_loader = make_loader(trainset, shuffle=True, generator=generator)
    val_loader = make_loader(VALSET, shuffle=False)
    history, best_epoch, best_acc, best_loss, best_state = [], 0, -math.inf, math.inf, None
    print(f"[start ] {name}")
    for epoch in range(1, PILOT_EPOCHS + 1):
        start = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer)
        val_loss, val_acc = evaluate_epoch(model, val_loader)
        history.append({"Epoch": epoch, "Train_Loss": train_loss, "Train_Accuracy": train_acc, "Val_Loss": val_loss,
                        "Val_Accuracy": val_acc, "Epoch_Time_Sec": time.time() - start, "Stage": stage, "Learning_Rate": lr})
        if is_better(val_acc, val_loss, best_acc, best_loss):
            best_epoch, best_acc, best_loss, best_state = epoch, val_acc, val_loss, cpu_state(model)
        print(f"  epoch {epoch}/{PILOT_EPOCHS} | train acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
    atomic_to_csv(pd.DataFrame(history), hist_path)
    if stage == "B1":                                   # needed as the common starting point of the B2/B3 trials
        atomic_torch_save(best_state, best_path)
    result = {"Stage": stage, "Learning_Rate": lr, "Epochs": PILOT_EPOCHS, "Best_Epoch": best_epoch,
              "Best_Val_Accuracy": best_acc, "Best_Val_Loss": best_loss,
              "Time_Sec": sum(h["Epoch_Time_Sec"] for h in history), "Origin_SHA256": origin_sha, "Config_ID": cid}
    atomic_write_json(result_path, result)
    del model, optimizer
    return result


def pick_best(trials):
    best = trials[0]
    for t in trials[1:]:
        if is_better(t["Best_Val_Accuracy"], t["Best_Val_Loss"], best["Best_Val_Accuracy"], best["Best_Val_Loss"]):
            best = t
    return best


trials = [run_trial("B1", lr) for lr in LR_GRID["B1"]]
SELECTED_LR = {"B1": pick_best(trials)["Learning_Rate"]}
pilot_origin = DIRS["tuning"] / f"pilot_B1_lr{SELECTED_LR['B1']:g}_best.pth"
for stage in ("B2", "B3"):
    stage_trials = [run_trial(stage, lr, pilot_origin) for lr in LR_GRID[stage]]
    SELECTED_LR[stage] = pick_best(stage_trials)["Learning_Rate"]
    trials += stage_trials

tuning_table = pd.DataFrame(trials)
tuning_table["Selected"] = [t["Learning_Rate"] == SELECTED_LR[t["Stage"]] for t in trials]
display(tuning_table[["Stage", "Learning_Rate", "Epochs", "Best_Epoch", "Best_Val_Accuracy", "Best_Val_Loss", "Time_Sec", "Selected"]])
atomic_to_csv(tuning_table, DIRS["tuning"] / "B_lr_tuning_results.csv")
atomic_write_json(DIRS["tuning"] / "lr_selection.json", {
    "selected_learning_rates": SELECTED_LR, "search_space": LR_GRID, "method": "manual grid, 2 values per scenario",
    "trials": len(trials), "data": f"{PILOT_PERCENTAGE} % training subset, seed {PILOT_SEED}, {PILOT_EPOCHS} epochs per trial",
    "rule": "best epoch of each trial by validation accuracy, ties by validation loss", "test_set_used": False,
    "b2_b3_origin": f"best epoch of pilot B1 trial with lr={SELECTED_LR['B1']:g}", "origin_sha256": sha256_file(pilot_origin)})
print("Selected learning rates:", SELECTED_LR)

# %% [markdown]
# ## B08 · B1 — feature extraction runs
#
# For each data size (25 %, 100 %) and each seed (42, 123, 2026) an **independent** B1 model is trained: frozen backbone,
# new head, up to 10 epochs. The best weights of each run are saved and become the fixed starting point of B2 and B3.

# %%
def stage_paths(stage, pct, seed):
    prefix = run_prefix(stage, pct, seed)
    return DIRS[stage] / f"{prefix}.pth", DIRS[stage] / f"{prefix}_checkpoint.pth", DIRS[stage] / f"{prefix}_history.csv"


def read_checkpoint(stage, pct, seed):
    path = stage_paths(stage, pct, seed)[1]
    return load_trusted(path) if path.is_file() else None


def wanted(pct, seed, stage):
    return RUN_ONLY is None or (pct, seed, stage) in [tuple(r) for r in RUN_ONLY]


def run_final(stage, pct, seed):
    budget = B1_MAX_EPOCHS if stage == "B1" else FT_MAX_EPOCHS
    extra = {}
    if stage != "B1":
        b1 = read_checkpoint("B1", pct, seed)
        if b1 is None or b1["status"] != "completed":
            print(f"[skip  ] {run_prefix(stage, pct, seed)}: its B1 run is not finished yet")
            return None
        b1_row = summarize(b1)
        extra = dict(parent_path=stage_paths("B1", pct, seed)[0], parent_time_sec=b1_row["Stage_Time_Sec"],
                     parent_epochs=b1_row["Completed_Epochs"])
    return run_stage(stage, pct, seed, SELECTED_LR[stage], budget, DIRS[stage], TRAINSETS[pct], VALSET, **extra)


def status_table():
    rows = []
    for pct in DATA_PERCENTAGES:
        for seed in SEEDS:
            for stage in STAGES:
                ckpt = read_checkpoint(stage, pct, seed)
                if ckpt is None:
                    status = "pending"
                elif ckpt["status"] == "completed":
                    status = "completed"
                else:
                    status = f"interrupted after epoch {ckpt['epoch']}"
                rows.append({"Data_Percentage": pct, "Seed": seed, "Scenario": stage, "Status": status})
    table = pd.DataFrame(rows)
    done = int((table["Status"] == "completed").sum())
    print(f"Stage runs finished: {done} / {len(table)}   |   remaining: {len(table) - done}")
    return table


if RUN_TRAINING:
    for pct in DATA_PERCENTAGES:
        for seed in SEEDS:
            if wanted(pct, seed, "B1"):
                run_final("B1", pct, seed)
_ = status_table()

# %% [markdown]
# ## B09 · B2 (partial) and B3 (full) fine-tuning runs
#
# Both scenarios load the best B1 weights **of the same data size and seed** and train for up to 20 more epochs with a
# new optimizer. B3 starts from B1, not from B2, so the two are independent branches and can be compared directly.
# The hash of the B1 file is stored in each B2/B3 run, so a changed parent would be detected.

# %%
if RUN_TRAINING:
    for pct in DATA_PERCENTAGES:
        for seed in SEEDS:
            for stage in ("B2", "B3"):
                if wanted(pct, seed, stage):
                    run_final(stage, pct, seed)
STATUS = status_table()
display(STATUS.pivot_table(index=["Data_Percentage", "Seed"], columns="Scenario", values="Status", aggfunc="first"))

# %% [markdown]
# ## B13 · Data-size experiment and B14 · three seeds (validation results)
#
# All numbers are read back from the run files. Mean ± **sample** standard deviation (n = 3 seeds) is computed only
# when all three seeds of a scenario are finished — an average over fewer seeds is never reported.
# The best B scenario of each data size is chosen here, **by mean validation accuracy** (tie: mean validation loss).

# %%
def collect_validation_results():
    rows = []
    for pct in DATA_PERCENTAGES:
        for seed in SEEDS:
            b1 = read_checkpoint("B1", pct, seed)
            for stage in STAGES:
                ckpt = read_checkpoint(stage, pct, seed)
                if ckpt is None or ckpt["status"] != "completed":
                    continue
                best_path = stage_paths(stage, pct, seed)[0]
                assert sha256_file(best_path) == ckpt["best_sha256"], f"{best_path.name} changed after training"
                assert ckpt["config"]["split_sha256"] == SPLIT_SHA256
                if stage != "B1":                       # lineage: B2/B3 must come from the current B1 best weights
                    assert b1 is not None and ckpt["config"]["parent_b1_sha256"] == b1["best_sha256"], "parent B1 changed"
                rows.append(summarize(ckpt))
    return pd.DataFrame(rows)


VAL_RESULTS = collect_validation_results()
ALL_RUNS_DONE = len(VAL_RESULTS) == len(DATA_PERCENTAGES) * len(SEEDS) * len(STAGES)
BEST_SCENARIO = None
if len(VAL_RESULTS):
    atomic_to_csv(VAL_RESULTS, DIRS["seeds"] / "B_all_validation_results.csv")
    display(VAL_RESULTS[["Scenario", "Data_Percentage", "Seed", "Completed_Epochs", "Best_Epoch", "Validation_Accuracy",
                         "Validation_Loss", "Stop_Reason", "Learning_Rate", "Stage_Time_Sec", "Cumulative_Time_Sec"]])

if ALL_RUNS_DONE:
    grouped = VAL_RESULTS.groupby(["Scenario", "Data_Percentage"])
    assert (grouped["Seed"].nunique() == len(SEEDS)).all()
    VAL_SUMMARY = grouped.agg(
        N_Seeds=("Seed", "nunique"),
        Validation_Accuracy_Mean=("Validation_Accuracy", "mean"), Validation_Accuracy_SD=("Validation_Accuracy", lambda s: s.std(ddof=1)),
        Validation_Loss_Mean=("Validation_Loss", "mean"), Validation_Loss_SD=("Validation_Loss", lambda s: s.std(ddof=1)),
        Completed_Epochs_Mean=("Completed_Epochs", "mean"), Cumulative_Epochs_Mean=("Cumulative_Epochs", "mean"),
        Stage_Time_Sec_Mean=("Stage_Time_Sec", "mean"), Cumulative_Time_Sec_Mean=("Cumulative_Time_Sec", "mean"),
    ).reset_index()
    atomic_to_csv(VAL_SUMMARY, DIRS["seeds"] / "B_validation_mean_sd.csv")

    BEST_SCENARIO = {}
    for pct in DATA_PERCENTAGES:
        block = VAL_SUMMARY[VAL_SUMMARY["Data_Percentage"] == pct]
        block = block.sort_values(["Validation_Accuracy_Mean", "Validation_Loss_Mean"], ascending=[False, True])
        BEST_SCENARIO[pct] = block.iloc[0]["Scenario"]

    pretty = VAL_SUMMARY.assign(**{"Validation accuracy (mean ± SD)": VAL_SUMMARY.apply(
        lambda r: f"{100 * r['Validation_Accuracy_Mean']:.2f} ± {100 * r['Validation_Accuracy_SD']:.2f} %", axis=1)})
    data_size_table = pretty.pivot(index="Scenario", columns="Data_Percentage", values="Validation accuracy (mean ± SD)")
    means = VAL_SUMMARY.pivot(index="Scenario", columns="Data_Percentage", values="Validation_Accuracy_Mean")
    data_size_table["Gain 25 % -> 100 % (points)"] = (100 * (means[100] - means[25])).round(2)
    display(data_size_table)
    atomic_to_csv(data_size_table.reset_index(), DIRS["seeds"] / "B_data_size_table.csv")
    atomic_write_json(DIRS["config"] / "validation_selection.json", {
        "selected_learning_rates": SELECTED_LR,
        "best_scenario_per_data_percentage": {str(k): v for k, v in BEST_SCENARIO.items()},
        "rule": "highest mean validation accuracy over 3 seeds; tie -> lower mean validation loss",
        "error_analysis_seed": ERROR_ANALYSIS_SEED, "test_set_used_for_selection": False})
    print("Best B scenario by validation accuracy:", BEST_SCENARIO)
else:
    print(f"{len(VAL_RESULTS)} of 18 runs are finished. Mean ± SD tables are written only when all 18 are complete.")

# %% [markdown]
# ## B15 · Learning curves
#
# Training and validation **loss** and **accuracy** per epoch for every finished run (saved as PNG files). The figure
# shown here is the seed-42 run of each scenario; the dotted line marks the selected (best) epoch.

# %%
def plot_run(stage, pct, seed, axes):
    hist = pd.read_csv(stage_paths(stage, pct, seed)[2])
    ckpt = read_checkpoint(stage, pct, seed)
    for ax, metric, label in zip(axes, ("Loss", "Accuracy"), ("Loss", "Accuracy")):
        ax.plot(hist["Epoch"], hist[f"Train_{metric}"], marker="o", ms=3, label="train")
        ax.plot(hist["Epoch"], hist[f"Val_{metric}"], marker="o", ms=3, label="validation")
        ax.axvline(ckpt["best_epoch"], color="gray", ls=":", lw=1)
        ax.set(xlabel="Epoch", ylabel=label, title=f"{stage} · {pct} % · seed {seed}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)


finished = [(r.Scenario, r.Data_Percentage, r.Seed) for r in VAL_RESULTS.itertuples()] if len(VAL_RESULTS) else []
for stage, pct, seed in finished:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    plot_run(stage, pct, seed, axes)
    plt.tight_layout()
    fig.savefig(DIRS["curves"] / f"{run_prefix(stage, pct, seed)}_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
print(f"Saved {len(finished)} curve files to {DIRS['curves'].name}/")

for pct in DATA_PERCENTAGES:
    shown = [s for s in STAGES if (s, pct, ERROR_ANALYSIS_SEED) in finished]
    if not shown:
        continue
    fig, axes = plt.subplots(2, len(shown), figsize=(4.6 * len(shown), 6.4), squeeze=False)
    for col, stage in enumerate(shown):
        plot_run(stage, pct, ERROR_ANALYSIS_SEED, axes[:, col])
    fig.suptitle(f"ResNet-18 learning curves · {pct} % training data · seed {ERROR_ANALYSIS_SEED}", fontsize=12)
    plt.tight_layout()
    fig.savefig(DIRS["curves"] / f"ResNet_B_combined_{pct}percent_seed{ERROR_ANALYSIS_SEED}.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## B16 · Final test evaluation (locked, once)
#
# The test set is opened only after **all 18 runs are finished** and the configuration is **locked**:
#
# 1. set `FINAL_CONFIGS_LOCKED = True` in B01 and run the notebook again;
# 2. the lock file records every run, its settings and the hash of its weights;
# 3. each fixed model predicts the 10,000 test images once; predictions are saved per image and every later table,
#    plot and analysis re-uses these saved predictions instead of running the test again.
#
# Nothing is selected here: learning rates, epochs and the best scenario were all fixed on validation data in B11–B14.

# %%
LOCK_PATH = DIRS["eval"] / "final_lock_manifest.json"
PRED_DIR = DIRS["eval"] / "predictions"


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, confs, loss_sum, count = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * y.size(0)
        count += y.size(0)
        prob = torch.softmax(logits, dim=1)
        confs.extend(prob.max(1).values.cpu().tolist())
        preds.extend(logits.argmax(1).cpu().tolist())
    return np.array(preds), np.array(confs), loss_sum / count


def test_one_run(row):
    """Predict the test set for one locked run (or re-use its saved predictions)."""
    stage, pct, seed = row["Scenario"], int(row["Data_Percentage"]), int(row["Seed"])
    prefix = run_prefix(stage, pct, seed)
    pred_path, meta_path = PRED_DIR / f"{prefix}_predictions.csv", PRED_DIR / f"{prefix}_test_metrics.json"
    if pred_path.is_file() and meta_path.is_file() and json.loads(meta_path.read_text())["weights_sha256"] == row["Best_Weights_SHA256"]:
        meta = json.loads(meta_path.read_text())
    else:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        model.load_state_dict(load_trusted(stage_paths(stage, pct, seed)[0]), strict=True)
        y_pred, conf, test_loss = predict(model.to(DEVICE), make_loader(TESTSET, shuffle=False))
        atomic_to_csv(pd.DataFrame({"Index": TEST_INDICES, "True_Label": TEST_LABELS, "Predicted_Label": y_pred,
                                    "Confidence": conf}), pred_path)
        meta = {"test_loss": test_loss, "weights_sha256": row["Best_Weights_SHA256"], "n": len(y_pred),
                "evaluated": datetime.datetime.now().isoformat(timespec="seconds")}
        atomic_write_json(meta_path, meta)
        del model
    saved = pd.read_csv(pred_path)
    assert len(saved) == len(TEST_INDICES) and saved["Index"].is_unique
    assert np.array_equal(saved["Index"].values, TEST_INDICES) and np.array_equal(saved["True_Label"].values, TEST_LABELS)
    y_true, y_pred = saved["True_Label"].values, saved["Predicted_Label"].values
    labels = list(range(NUM_CLASSES))
    return {"Model": "ResNet-18", "Scenario": stage, "Data_Percentage": pct, "Seed": seed,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro_Precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "Macro_Recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "Macro_F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "Test_Loss": meta["test_loss"], "Config_ID": row["Config_ID"],
            "Predictions_Path": pred_path.relative_to(OUT).as_posix()}


TEST_RESULTS = REPORT = None
if not ALL_RUNS_DONE:
    print("Final test evaluation skipped: not all 18 runs are finished.")
elif not LOCK_PATH.is_file() and not FINAL_CONFIGS_LOCKED:
    print("All 18 runs are finished. The test set has NOT been used.\n"
          "To lock the configuration and evaluate once: set FINAL_CONFIGS_LOCKED = True in B01 and run again.")
else:
    lock_runs = VAL_RESULTS[["Scenario", "Data_Percentage", "Seed", "Config_ID", "Best_Weights_SHA256", "Learning_Rate",
                             "Best_Epoch", "Validation_Accuracy", "Validation_Loss"]].to_dict("records")
    if LOCK_PATH.is_file():
        lock = json.loads(LOCK_PATH.read_text())
        locked = {(r["Scenario"], r["Data_Percentage"], r["Seed"]): r["Best_Weights_SHA256"] for r in lock["runs"]}
        current = {(r["Scenario"], r["Data_Percentage"], r["Seed"]): r["Best_Weights_SHA256"] for r in lock_runs}
        assert locked == current, "Run files changed after the lock. Do not re-evaluate; investigate first."
        print("Configuration lock found:", lock["locked_at"])
    else:
        lock = {"locked_at": datetime.datetime.now().isoformat(timespec="seconds"), "split_sha256": SPLIT_SHA256,
                "pretrained_sha256": PRETRAINED_SHA256, "selected_learning_rates": SELECTED_LR,
                "best_scenario_per_data_percentage": {str(k): v for k, v in BEST_SCENARIO.items()},
                "selection_rule": "validation only (see validation_selection.json)", "runs": lock_runs,
                "note": "Created before the first final test evaluation. A legacy exploratory model was tested earlier; "
                        "it is not part of these runs and was not used for any choice."}
        atomic_write_json(LOCK_PATH, lock)
        print("Configuration locked:", lock["locked_at"])

    TEST_RESULTS = pd.DataFrame([test_one_run(row) for row in VAL_RESULTS.to_dict("records")])
    atomic_to_csv(TEST_RESULTS, DIRS["eval"] / "B_all_test_results.csv")
    display(TEST_RESULTS.drop(columns=["Predictions_Path", "Config_ID"]))

    merged = TEST_RESULTS.merge(VAL_RESULTS, on=["Model", "Scenario", "Data_Percentage", "Seed", "Config_ID"])
    grouped = merged.groupby(["Scenario", "Data_Percentage"])
    assert (grouped["Seed"].nunique() == len(SEEDS)).all() and (grouped.size() == len(SEEDS)).all()
    sd = lambda s: s.std(ddof=1)                                  # sample standard deviation, n = 3
    REPORT = grouped.agg(
        N_Seeds=("Seed", "nunique"),
        Validation_Accuracy_Mean=("Validation_Accuracy", "mean"), Validation_Accuracy_SD=("Validation_Accuracy", sd),
        Accuracy_Mean=("Accuracy", "mean"), Accuracy_SD=("Accuracy", sd),
        Macro_Precision_Mean=("Macro_Precision", "mean"), Macro_Precision_SD=("Macro_Precision", sd),
        Macro_Recall_Mean=("Macro_Recall", "mean"), Macro_Recall_SD=("Macro_Recall", sd),
        Macro_F1_Mean=("Macro_F1", "mean"), Macro_F1_SD=("Macro_F1", sd),
        Test_Loss_Mean=("Test_Loss", "mean"), Test_Loss_SD=("Test_Loss", sd),
        Trainable_Parameters=("Trainable_Parameters", "first"), Total_Parameters=("Total_Parameters", "first"),
        Frozen_Layers=("Frozen_Layers", "first"), Learning_Rate=("Learning_Rate", "first"),
        Completed_Epochs_Mean=("Completed_Epochs", "mean"), Cumulative_Epochs_Mean=("Cumulative_Epochs", "mean"),
        Stage_Time_Sec_Mean=("Stage_Time_Sec", "mean"), Cumulative_Time_Sec_Mean=("Cumulative_Time_Sec", "mean"),
    ).reset_index()
    atomic_to_csv(REPORT, DIRS["eval"] / "B_report_results.csv")
    print("\nTest results, mean ± sample SD over 3 seeds:")
    for r in REPORT.itertuples():
        print(f"  {r.Scenario} {r.Data_Percentage:>3d} % | accuracy {100 * r.Accuracy_Mean:.2f} ± {100 * r.Accuracy_SD:.2f} % | "
              f"macro-F1 {100 * r.Macro_F1_Mean:.2f} ± {100 * r.Macro_F1_SD:.2f} % | "
              f"validation {100 * r.Validation_Accuracy_Mean:.2f} ± {100 * r.Validation_Accuracy_SD:.2f} %")

# %% [markdown]
# ## B17 · Error analysis
#
# For the best B scenario (chosen on validation data in B14), seed 42: confusion matrix (rows = true class,
# columns = predicted class), per-class precision / recall / F1, the most frequent confusions and examples of
# misclassified images in their original 28×28 form. Then the errors are compared **image by image** with Model A's CNN
# (same data size, same seed), using Model A's saved prediction file.

# %%
def find_a_file(name):
    """Find one of Model A's saved files (read-only). Identical copies are fine; different copies are an error."""
    hits = [p for p in sorted(A_DIR.rglob(name)) if ".ipynb_checkpoints" not in p.parts]
    if not hits:
        return None
    if len({sha256_file(p) for p in hits}) > 1:
        raise RuntimeError(f"Different copies of {name} exist under Youmna/: {[str(p.relative_to(A_DIR)) for p in hits]}")
    return hits[0]


def error_analysis(pct):
    stage, seed = BEST_SCENARIO[pct], ERROR_ANALYSIS_SEED
    tag = f"{stage}_{pct}percent_seed{seed}"
    pred = pd.read_csv(PRED_DIR / f"{run_prefix(stage, pct, seed)}_predictions.csv")
    y_true, y_pred = pred["True_Label"].values, pred["Predicted_Label"].values
    wrong = pred[y_true != y_pred]
    print(f"\n=== Best B scenario at {pct} %: {stage} (seed {seed}) — {len(wrong)} of {len(pred)} test images wrong ===")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(DIRS["errors"] / f"confusion_matrix_{tag}.csv")
    plt.figure(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False)
    plt.xlabel("Predicted class"); plt.ylabel("True class")
    plt.title(f"Confusion matrix — ResNet-18 {stage}, {pct} % data, seed {seed}")
    plt.tight_layout()
    plt.savefig(DIRS["errors"] / f"confusion_matrix_{tag}.png", dpi=150, bbox_inches="tight")
    plt.show()

    report = pd.DataFrame(classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                                target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T
    report.to_csv(DIRS["errors"] / f"classification_report_{tag}.csv")
    display(report.loc[CLASS_NAMES].round(4))

    pairs = (wrong.groupby(["True_Label", "Predicted_Label"]).size().reset_index(name="Error_Count")
             .sort_values("Error_Count", ascending=False))
    pairs["True_Class"] = pairs["True_Label"].map(lambda i: CLASS_NAMES[i])
    pairs["Predicted_Class"] = pairs["Predicted_Label"].map(lambda i: CLASS_NAMES[i])
    atomic_to_csv(pairs, DIRS["errors"] / f"confused_classes_{tag}.csv")
    print("Most frequent confusions (true -> predicted):")
    display(pairs[["True_Class", "Predicted_Class", "Error_Count"]].head(8))

    examples = wrong.sort_values("Confidence", ascending=False).head(12)     # the most confident mistakes
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, examples.itertuples()):
        ax.imshow(raw_test.data[int(r.Index)].numpy(), cmap="gray")
        ax.set_title(f"#{r.Index}\ntrue: {CLASS_NAMES[r.True_Label]}\npred: {CLASS_NAMES[r.Predicted_Label]} ({r.Confidence:.2f})", fontsize=8)
    fig.suptitle(f"Misclassified test images with the highest confidence — {stage}, {pct} % data", fontsize=11)
    plt.tight_layout()
    plt.savefig(DIRS["errors"] / f"misclassified_images_{tag}.png", dpi=150, bbox_inches="tight")
    plt.show()

    a_path = find_a_file(f"CNN_{pct}percent_seed{seed}_predictions.csv")     # Model A, same data size and seed
    if a_path is None:
        print("Model A prediction file not found - A/B overlap skipped.")
        return
    a = pd.read_csv(a_path)
    both = pred.merge(a, on="Index", suffixes=("_B", "_A"))
    assert len(both) == len(pred), "Model A predictions do not cover the same test images"
    assert (both["True_Label_A"] == both["True_Label_B"]).all(), "test labels of A and B differ"
    a_ok, b_ok = both["Predicted_Label_A"] == both["True_Label_A"], both["Predicted_Label_B"] == both["True_Label_B"]
    overlap = pd.DataFrame([
        {"Case": "both correct", "Images": int((a_ok & b_ok).sum())},
        {"Case": "both wrong", "Images": int((~a_ok & ~b_ok).sum())},
        {"Case": f"only CNN (A) wrong, {stage} correct", "Images": int((~a_ok & b_ok).sum())},
        {"Case": f"only {stage} (B) wrong, CNN correct", "Images": int((a_ok & ~b_ok).sum())}])
    overlap["Percent"] = (100 * overlap["Images"] / len(both)).round(2)
    overlap.insert(0, "Comparison", f"CNN vs {stage}, {pct} % data, seed {seed}")
    atomic_to_csv(overlap, DIRS["errors"] / f"A_B_overlap_{pct}percent_seed{seed}.csv")
    display(overlap)

    per_class = pd.DataFrame({"Class": CLASS_NAMES,
                              "CNN_A_Errors": [int(((both["True_Label_A"] == c) & ~a_ok).sum()) for c in range(NUM_CLASSES)],
                              f"{stage}_B_Errors": [int(((both["True_Label_B"] == c) & ~b_ok).sum()) for c in range(NUM_CLASSES)]})
    atomic_to_csv(per_class, DIRS["errors"] / f"A_B_errors_per_class_{pct}percent_seed{seed}.csv")
    display(per_class)


if TEST_RESULTS is not None:
    for pct in sorted(DATA_PERCENTAGES, reverse=True):
        error_analysis(pct)
else:
    print("Error analysis waits for the final test evaluation (B16).")

# %% [markdown]
# ## B18 · Comparison with Model A and documentation
#
# One table with the baselines, Model A's CNN and B1 / B2 / B3 — for both data sizes. Model A's numbers are read from
# Youmna's saved CSV files (they are not re-computed and her models are not retrained). `*` marks the best value of each
# column within a data size. Training times are **not** comparable between A (CPU) and B (GPU) and are listed for B only.

# %%
def mean_sd_text(mean, sd):
    if pd.isna(mean):
        return "—"
    return f"{100 * mean:.2f}" if pd.isna(sd) else f"{100 * mean:.2f} ± {100 * sd:.2f}"


def build_comparison():
    a_test_path, a_val_path = find_a_file("Model_A_all_test_results.csv"), find_a_file("CNN_all_validation_results.csv")
    if a_test_path is None or a_val_path is None:
        raise FileNotFoundError("Model A result files not found under Youmna/.")
    a_test, a_val = pd.read_csv(a_test_path), pd.read_csv(a_val_path)
    rows = []

    def a_row(model, pct, label, trainable, frozen):
        t = a_test[(a_test["Model"] == model) & (a_test["Data_Percentage"] == pct)]
        v = a_val[(a_val["Model"] == model) & (a_val["Data_Percentage"] == pct)] if model == "CNN" else pd.DataFrame()
        n = len(t)
        sd = (lambda s: s.std(ddof=1)) if n > 1 else (lambda s: np.nan)
        return {"Model": label, "Group": "A", "Data_Percentage": pct, "N_Runs": n,
                "Trainable_Parameters": trainable, "Total_Parameters": trainable, "Frozen_Layers": frozen,
                "Epochs_Mean": v["Completed_Epochs"].mean() if len(v) else (10 if model == "MLP" else np.nan),
                "Time_Min_Mean": np.nan,
                "Validation_Accuracy_Mean": v["Validation_Accuracy"].mean() if len(v) else np.nan,
                "Validation_Accuracy_SD": v["Validation_Accuracy"].std(ddof=1) if len(v) > 1 else np.nan,
                "Test_Accuracy_Mean": t["Accuracy"].mean(), "Test_Accuracy_SD": sd(t["Accuracy"]),
                "Macro_F1_Mean": t["Macro_F1"].mean(), "Macro_F1_SD": sd(t["Macro_F1"])}

    rows.append(a_row("Majority Baseline", 100, "Majority class (baseline)", 0, "—"))
    rows.append(a_row("MLP", 100, "MLP (baseline)", 101770, "none"))
    for pct in DATA_PERCENTAGES:
        rows.append(a_row("CNN", pct, "CNN from scratch (A)", 153962, "none"))
        for r in REPORT[REPORT["Data_Percentage"] == pct].itertuples():
            rows.append({"Model": f"ResNet-18 {r.Scenario} ({TRAINABLE_LAYERS[r.Scenario]})", "Group": "B",
                         "Data_Percentage": pct, "N_Runs": r.N_Seeds, "Trainable_Parameters": r.Trainable_Parameters,
                         "Total_Parameters": r.Total_Parameters, "Frozen_Layers": r.Frozen_Layers,
                         "Epochs_Mean": r.Cumulative_Epochs_Mean, "Time_Min_Mean": r.Cumulative_Time_Sec_Mean / 60,
                         "Validation_Accuracy_Mean": r.Validation_Accuracy_Mean, "Validation_Accuracy_SD": r.Validation_Accuracy_SD,
                         "Test_Accuracy_Mean": r.Accuracy_Mean, "Test_Accuracy_SD": r.Accuracy_SD,
                         "Macro_F1_Mean": r.Macro_F1_Mean, "Macro_F1_SD": r.Macro_F1_SD})
    table = pd.DataFrame(rows)

    cnn_acc = {pct: table[(table["Model"] == "CNN from scratch (A)") & (table["Data_Percentage"] == pct)]["Test_Accuracy_Mean"].iloc[0]
               for pct in DATA_PERCENTAGES}
    table["Gain_vs_CNN_Same_Data_Points"] = [100 * (r.Test_Accuracy_Mean - cnn_acc[r.Data_Percentage]) if r.Group == "B" else np.nan
                                             for r in table.itertuples()]
    for column in ("Validation_Accuracy_Mean", "Test_Accuracy_Mean", "Macro_F1_Mean"):
        table[f"Best_{column[:-5]}"] = table.groupby("Data_Percentage")[column].transform(lambda s: s == s.max())
    return table, a_test_path, a_val_path


if REPORT is not None:
    COMPARISON, a_test_path, a_val_path = build_comparison()
    atomic_to_csv(COMPARISON, DIRS["comparison"] / "StyleVision_comparison.csv")

    star = lambda text, best: text + (" *" if best else "")
    shown = pd.DataFrame({
        "Model": COMPARISON["Model"], "Train data": COMPARISON["Data_Percentage"].astype(str) + " %",
        "Trainable params": COMPARISON["Trainable_Parameters"].map("{:,}".format), "Frozen layers": COMPARISON["Frozen_Layers"],
        "Epochs (mean)": COMPARISON["Epochs_Mean"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        "Time, min (B only)": COMPARISON["Time_Min_Mean"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        "Validation acc. %": [star(mean_sd_text(r.Validation_Accuracy_Mean, r.Validation_Accuracy_SD), r.Best_Validation_Accuracy and not pd.isna(r.Validation_Accuracy_Mean)) for r in COMPARISON.itertuples()],
        "Test acc. %": [star(mean_sd_text(r.Test_Accuracy_Mean, r.Test_Accuracy_SD), r.Best_Test_Accuracy) for r in COMPARISON.itertuples()],
        "Test macro-F1 %": [star(mean_sd_text(r.Macro_F1_Mean, r.Macro_F1_SD), r.Best_Macro_F1) for r in COMPARISON.itertuples()],
        "Gain vs CNN (points)": COMPARISON["Gain_vs_CNN_Same_Data_Points"].map(lambda v: "—" if pd.isna(v) else f"{v:+.2f}"),
    })
    atomic_to_csv(shown, DIRS["comparison"] / "StyleVision_comparison_formatted.csv")
    display(shown)
    print("Mean ± sample SD over 3 seeds (majority baseline: deterministic, one value). "
          "'—' = not available in Model A's saved files. * = best of its data size.")

    models = COMPARISON[COMPARISON["Model"].str.contains("CNN|ResNet")]
    labels = ["CNN (A)", "B1", "B2", "B3"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.2
    for i, (pattern, label) in enumerate(zip(["CNN", "B1", "B2", "B3"], labels)):
        block = models[models["Model"].str.contains(pattern)].set_index("Data_Percentage").loc[DATA_PERCENTAGES]
        ax.bar(np.arange(len(DATA_PERCENTAGES)) + (i - 1.5) * width, 100 * block["Test_Accuracy_Mean"], width,
               yerr=100 * block["Test_Accuracy_SD"], capsize=3, label=label)
    ax.set_xticks(np.arange(len(DATA_PERCENTAGES)))
    ax.set_xticklabels([f"{p} % of training data" for p in DATA_PERCENTAGES])
    low = 100 * models["Test_Accuracy_Mean"].min()
    ax.set(ylabel="Test accuracy (%)", ylim=(math.floor(low - 3), 100), title="Test accuracy, mean ± SD over 3 seeds")
    ax.grid(axis="y", alpha=0.3); ax.legend(ncol=4, loc="lower center")
    plt.tight_layout()
    fig.savefig(DIRS["comparison"] / "StyleVision_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for pattern, label in zip(["CNN", "B1", "B2", "B3"], labels):
        block = models[models["Model"].str.contains(pattern)].set_index("Data_Percentage").loc[DATA_PERCENTAGES]
        ax.errorbar(DATA_PERCENTAGES, 100 * block["Test_Accuracy_Mean"], yerr=100 * block["Test_Accuracy_SD"],
                    marker="o", capsize=3, label=label)
    ax.set_xticks(DATA_PERCENTAGES)
    ax.set(xlabel="Training data used (%)", ylabel="Test accuracy (%)", title="Effect of training-set size")
    ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout()
    fig.savefig(DIRS["comparison"] / "data_size_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()

    get = lambda pattern, pct, col: models[models["Model"].str.contains(pattern) & (models["Data_Percentage"] == pct)][col].iloc[0]
    facts = ["# StyleVision — comparison facts (generated from the result files)", ""]
    for pct in DATA_PERCENTAGES:
        best = BEST_SCENARIO[pct]
        facts.append(f"- {pct} % data: best B scenario by validation accuracy = {best}. Test accuracy "
                     f"{mean_sd_text(get(best, pct, 'Test_Accuracy_Mean'), get(best, pct, 'Test_Accuracy_SD'))} % vs CNN "
                     f"{mean_sd_text(get('CNN', pct, 'Test_Accuracy_Mean'), get('CNN', pct, 'Test_Accuracy_SD'))} % "
                     f"({get(best, pct, 'Gain_vs_CNN_Same_Data_Points'):+.2f} points).")
        for s in STAGES:
            facts.append(f"  - {s}: {get(s, pct, 'Gain_vs_CNN_Same_Data_Points'):+.2f} points vs CNN at {pct} %.")
    if 25 in DATA_PERCENTAGES and 100 in DATA_PERCENTAGES:
        facts.append(f"- Gain from 25 % to 100 % data: CNN {100 * (get('CNN', 100, 'Test_Accuracy_Mean') - get('CNN', 25, 'Test_Accuracy_Mean')):+.2f} points; "
                     + "; ".join(f"{s} {100 * (get(s, 100, 'Test_Accuracy_Mean') - get(s, 25, 'Test_Accuracy_Mean')):+.2f}" for s in STAGES) + " points.")
        b25 = BEST_SCENARIO[25]
        facts.append(f"- {b25} with 25 % of the data vs CNN with 100 %: "
                     f"{100 * (get(b25, 25, 'Test_Accuracy_Mean') - get('CNN', 100, 'Test_Accuracy_Mean')):+.2f} points.")
    facts += ["", f"Model A files read (unchanged): {a_test_path.relative_to(PROJECT)}, {a_val_path.relative_to(PROJECT)}",
              f"Model B times are wall-clock on {ENVIRONMENT['gpu'] if DEVICE.type == 'cuda' else 'CPU'}; Model A was trained on CPU, so speed is not compared."]
    atomic_write_text(DIRS["comparison"] / "comparison_facts.md", "\n".join(facts) + "\n")
    print("\n".join(facts))
else:
    print("The comparison table is built after the final test evaluation (B16).")

# %% [markdown]
# **Documentation files.** README, requirements (the versions of *this* session), the configuration table and execution
# notes with the real status of every run are written to `12_Documentation/`.

# %%
config_rows = []
for stage in STAGES:
    config_rows.append({
        "Scenario": stage, "Pretrained_Weights": "ResNet18_Weights.IMAGENET1K_V1", "Starts_From": "ImageNet weights + new fc" if stage == "B1" else "best B1 (same data size and seed)",
        "Trainable_Layers": TRAINABLE_LAYERS[stage], "Frozen_Layers": FROZEN_LAYERS[stage],
        "Trainable_Parameters": EXPECTED_TRAINABLE[stage], "Total_Parameters": TOTAL_PARAMS,
        "Learning_Rate": SELECTED_LR[stage], "LR_Candidates": str(LR_GRID[stage]),
        "Max_Epochs": B1_MAX_EPOCHS if stage == "B1" else FT_MAX_EPOCHS, "Patience": PATIENCE, "Optimizer": "Adam",
        "Batch_Size": BATCH_SIZE, "Input": f"3x{IMAGE_SIZE}x{IMAGE_SIZE}", "Augmentation": "horizontal flip, rotation 10 deg (training only)",
        "Seeds": str(SEEDS), "Data_Percentages": str(DATA_PERCENTAGES)})
atomic_to_csv(pd.DataFrame(config_rows), DIRS["docs"] / "model_B_configuration.csv")

requirements = [f"torch=={torch.__version__.split('+')[0]}", f"torchvision=={torchvision.__version__.split('+')[0]}",
                f"numpy=={np.__version__}", f"pandas=={pd.__version__}", f"scikit-learn=={pkg_version('scikit-learn')}",
                f"matplotlib=={pkg_version('matplotlib')}", f"seaborn=={pkg_version('seaborn')}"]
atomic_write_text(DIRS["docs"] / "requirements.txt",
                  "# Versions of the session that produced the Model B results (Google Colab, GPU build of PyTorch).\n"
                  "# In Colab these packages are pre-installed; do not force-install CPU wheels there.\n" + "\n".join(requirements) + "\n")

n_done = int((STATUS["Status"] == "completed").sum())
readme = f"""# StyleVision — Model B (pretrained ResNet-18)

FET312 Derin Öğrenme · Fashion-MNIST: CNN ve Aktarım Öğrenmesi Karşılaştırması
Student B: Fatima Sams ALdien (22040301182) · Student A: Youmna Hawaj (22040301162)

## What is here
`StyleVision_Model_B_Final.ipynb` adapts an ImageNet-pretrained ResNet-18 to Fashion-MNIST in three scenarios:
B1 feature extraction (fc only), B2 partial fine-tuning (layer4 + fc, from B1), B3 full fine-tuning (all layers, from B1).
Each scenario is trained on 25 % and 100 % of the training split with seeds {SEEDS} and compared with Model A.

## Data
Fashion-MNIST (Zalando Research, MIT licence): https://github.com/zalandoresearch/fashion-mnist
The notebook reads the torchvision copy and the saved split of Model A:
`Youmna/01_Dataset/data` and `Youmna/01_Dataset/dataset_indices.npz` (SHA256 `{SPLIT_SHA256}`).
54,000 train / 6,000 validation / 10,000 official test images; the 25 % subset has 13,500 images.
The dataset and model weights are not stored in the Git repository.

## Pretrained weights
torchvision `ResNet18_Weights.IMAGENET1K_V1` — {WEIGHTS.url}

## How to run
1. Google Colab: Runtime > Change runtime type > GPU, then Run all. Drive must contain `Derin Öğrenme/StyleVision/`.
   Local Jupyter: set the environment variable `STYLEVISION_DIR` to the project folder, then run all cells.
2. Finished runs are reused and interrupted runs resume, so "Run all" is safe to repeat.
3. `QUICK = True` gives a fast trial of the whole notebook in a separate folder (not for results).
4. The test set is evaluated only after all 18 runs are finished and `FINAL_CONFIGS_LOCKED = True` is set.

## Protocol
Inputs 3x{IMAGE_SIZE}x{IMAGE_SIZE} (grey image repeated on three channels), ImageNet mean/std, augmentation on training data only
(horizontal flip, rotation 10°), batch {BATCH_SIZE}, Adam, cross-entropy, early stopping patience {PATIENCE},
selection by validation accuracy (tie: validation loss). Budget: B1 up to {B1_MAX_EPOCHS} epochs, B2/B3 up to {FT_MAX_EPOCHS} more.
Learning rates selected on validation data: {SELECTED_LR}.

## Folders
{chr(10).join(f"- `{name}/`" for name in SUBFOLDERS.values())}
- `00_Original_Backup/` copy of the original (legacy) Model B notebook and outputs

## Status when this file was written
{n_done} of 18 stage runs finished · final test evaluation {"done" if TEST_RESULTS is not None else "not done yet"} · environment: torch {torch.__version__}, {ENVIRONMENT["gpu"]}.
"""
atomic_write_text(DIRS["docs"] / "README.md", readme)

notes = f"""# Execution notes — Model B

Written: {datetime.datetime.now().isoformat(timespec="seconds")} · device: {ENVIRONMENT["gpu"]} · torch {torch.__version__}

## Status
- Stage runs finished: {n_done} / 18
- Learning rates (validation only): {SELECTED_LR}
- Best scenario per data size (validation only): {BEST_SCENARIO if BEST_SCENARIO else "not decided yet (runs incomplete)"}
- Final test evaluation: {"done, lock file " + LOCK_PATH.name if TEST_RESULTS is not None else "not done"}

## Disclosures and limitations
- Legacy access to the test set: the earlier exploratory notebook evaluated one older model (direct layer4 fine-tuning,
  one seed) on the test set. Those files are kept in `Fatima/outputs/` and in the backup; they were not used for tuning,
  for selection or in any table here.
- Model A's test results also existed before Model B was finalised. All Model B choices were made on validation data.
- Inputs are 96x96 instead of the 224x224 used in ImageNet pre-training; grey images are repeated on three channels.
- ImageNet mean/std are constants of the pretrained weights, not statistics of the Fashion-MNIST training set.
- B1 has a shorter budget ({B1_MAX_EPOCHS} epochs); B2/B3 add up to {FT_MAX_EPOCHS} epochs (at most 30 in total, like Model A).
- Three seeds give only a rough estimate of the variation.
- Model A was trained on CPU and Model B on GPU: training times are not comparable.
- The MLP baseline uses 1x28x28 inputs, the CNN and ResNet-18 use 3x96x96 inputs.
- One balanced benchmark with low-resolution images; no claim about real e-commerce deployment.
- The overlap between ImageNet and the Fashion-MNIST test set was assessed by provenance only.
"""
atomic_write_text(DIRS["docs"] / "execution_notes.md", notes)
print("Documentation written to", DIRS["docs"])
print(f"\nSUMMARY: {n_done}/18 runs finished | test evaluation: {'done' if TEST_RESULTS is not None else 'not done'}")
