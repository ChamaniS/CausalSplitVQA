# ============================================================
# 7_BottleNetPP_Split_VQARAD_10seeds.py
#
# VQA-RAD BottleNet++-style centralized split baseline
#
# Same VQA-RAD protocol as the existing centralized baseline:
#   - Closed YES / NO only
#   - Fixed image-disjoint split, seed = 42
#   - Expected QA counts:
#         Train      = 817
#         Validation = 177
#         Test       = 199
#   - Frozen ViT-S/16
#   - Frozen DistilBERT
#   - Weighted CE
#   - hidden_dim = 192
#   - representation dropout = 0.20
#   - AdamW
#   - LR = 1e-4
#   - weight decay = 5e-4
#   - 40 epochs
#   - early stopping patience = 7
#   - model selection by validation balanced accuracy
#   - seeds 42..51
#
# ------------------------------------------------------------
# BottleNet++-style split:
#
# Z_full [B,196,384]
#       |
# reshape
#       v
# [B,384,14,14]
#       |
# BottleNet++ Encoder
# Conv2d(384 -> 31, kernel=2, stride=2)
# BatchNorm
# Sigmoid
#       |
#       v
# [B,31,7,7]  <-- TRANSMITTED VISUAL REPRESENTATION
#       |
# Identity communication channel
#       |
# BottleNet++ Decoder
# ConvTranspose2d(31 -> 384, kernel=2, stride=2)
# BatchNorm
# ReLU
#       |
#       v
# reconstructed [B,384,14,14]
#       |
# reshape
#       v
# [B,196,384]
#       |
# ServerVQAModel + q
#       |
# Yes / No
#
# ------------------------------------------------------------
# Communication:
#
# BottleNet++ visual:
#   31 * 7 * 7 = 1519 float32 values
#   1519 * 4 / 1024
#   = 5.93359375 KiB/sample
#
# Question:
#   768 * 4 / 1024
#   = 3.00 KiB/sample
#
# Total:
#   8.93359375 KiB/sample
#
# CausalSplit-VQA K=4:
#   4 * 384 * 4 / 1024
#   = 6.00 KiB visual
#
# Therefore BottleNet++ is approximately communication-matched.
# NOTE:
# This is a BottleNet++-STYLE reliable-channel baseline.
# Original BottleNet++ explicitly studies AWGN/BEC channels.
# Here an identity channel is used to isolate learned feature
# compression from wireless-channel effects.
import sys
import json
import csv
import gc
import random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (Dataset, DataLoader, )
from PIL import Image
from torchvision import transforms
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]"
                   r"\causalsplitVQA[VQA-RAD]"
                   r"\89kps-osfstorage-archive")
IMAGE_FOLDER = (VQARAD_ROOT / "VQA_RAD Image Folder")
JSON_CANDIDATES = [
    VQARAD_ROOT / "VQA_RAD Dataset Public.json",
    VQARAD_ROOT / "VQA_RAD Dataset Public", ]

SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RUN_SEEDS = list(range(42, 52, ))
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 7
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_CLASSES = 2
GRID_SIZE = 14
NUM_PATCH_TOKENS = (GRID_SIZE * GRID_SIZE)
VISUAL_DIM = 384
QUESTION_DIM = 768
BYTES_PER_FLOAT = 4
# ============================================================
# BOTTLENET++ BOTTLENECK
# ============================================================
# 384 x 14 x 14->
# 31 x 7 x 7
# 31*7*7 = 1519 values
# ============================================================
BOTTLENECK_CHANNELS = 31
BOTTLENECK_KERNEL_SIZE = 2
BOTTLENECK_STRIDE = 2
BOTTLENECK_HEIGHT = 7
BOTTLENECK_WIDTH = 7
BOTTLENECK_VALUES = (BOTTLENECK_CHANNELS * BOTTLENECK_HEIGHT * BOTTLENECK_WIDTH)

VISUAL_KIB_PER_SAMPLE = (BOTTLENECK_VALUES * BYTES_PER_FLOAT / 1024.0)
QUESTION_KIB_PER_SAMPLE = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
TOTAL_KIB_PER_SAMPLE = (VISUAL_KIB_PER_SAMPLE + QUESTION_KIB_PER_SAMPLE)
FULL_VISUAL_KIB_PER_SAMPLE = (NUM_PATCH_TOKENS * VISUAL_DIM * BYTES_PER_FLOAT / 1024.0)
VISUAL_REDUCTION_PERCENT = (1.0 - VISUAL_KIB_PER_SAMPLE / FULL_VISUAL_KIB_PER_SAMPLE) * 100.0

OUTPUT_DIR = (PROJECT_ROOT / "bottlenetpp_split_vqarad_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
SPLIT_INFO_PATH = (OUTPUT_DIR / "vqarad_fixed_image_disjoint_split_seed42.json")
ALL_RUNS_JSON = (OUTPUT_DIR / "bottlenetpp_split_vqarad_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "bottlenetpp_split_vqarad_10seed_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "bottlenetpp_split_vqarad_10seed_summary.csv")

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def normalize_text(text):
    return " ".join(str(text).strip().lower().split())
def answer_to_label(answer):
    answer = normalize_text(answer)
    if answer in {"no", "n", "false", }:
        return 0
    if answer in {"yes", "y", "true", }:
        return 1
    return None
def first_available(row, keys, default=None, ):
    for key in keys:
        if (key in row and row[key] is not None):
            return row[key]
    return default

def find_vqarad_json():
    for path in JSON_CANDIDATES:
        if path.exists():
            return path
    json_files = list(VQARAD_ROOT.glob("*.json"))
    preferred = [
        path
        for path in json_files
        if ("vqa_rad" in path.name.lower() and "public" in path.name.lower())]
    if preferred:
        return preferred[0]
    if len(json_files) == 1:
        return json_files[0]
    raise FileNotFoundError("Could not find VQA-RAD JSON inside:\n"
    f"{VQARAD_ROOT}")

def build_image_lookup():
    valid_extensions = {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", }
    lookup = {}
    for path in IMAGE_FOLDER.rglob("*"):
        if (path.is_file() and path.suffix.lower() in valid_extensions):
            lookup[path.name.lower()] = path
    if not lookup:
        raise RuntimeError("No images found inside:\n"
        f"{IMAGE_FOLDER}")
    return lookup

def load_closed_vqarad_records():
    json_path = (find_vqarad_json())
    print("\nUsing VQA-RAD JSON:")
    print(json_path)
    with open(json_path, "r", encoding="utf-8", ) as f:
        data = json.load(f)
    if isinstance(data, list, ):
        rows = data
    elif isinstance(data, dict, ):
        rows = None
        for key in [
            "data", "questions", "annotations", "records", "dataset",
        ]:
            if (key in data and isinstance(data[key], list, )):
                rows = data[key]
                break
        if rows is None:
            raise RuntimeError("No record list found "
                               "inside VQA-RAD JSON.")
    else:
        raise RuntimeError("Unexpected VQA-RAD JSON structure.")
    image_lookup = (build_image_lookup())
    records = []
    skipped_open = 0
    skipped_missing = 0
    skipped_missing_image = 0
    for row in rows:
        image_name = first_available(row, ["image_name", "img_name", "image", "image_id", "img", ], )
        question = first_available(row, ["question", "Question", "query", ], )
        answer = first_available(row, ["answer", "Answer", "label", ], )
        if (image_name is None or question is None or answer is None):
            skipped_missing += 1
            continue
        label = (answer_to_label(answer))
        if label is None:
            skipped_open += 1
            continue
        basename = (Path(str(image_name)).name.lower())
        image_path = (image_lookup.get(basename, None, ))
        if image_path is None:
            stem = (Path(basename).stem.lower())
            candidates = [
                path
                for key, path in image_lookup.items()
                if (Path(key).stem.lower() == stem)]
            if candidates:
                image_path = candidates[0]
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({
            "image_name": basename,
            "image_path": str(image_path),
            "question": str(question),
            "answer": ("yes" if label == 1 else "no"),
            "label": int(label), })
    print(f"Raw records          : "
    f"{len(rows)}")
    print(f"Closed YES/NO        : "
    f"{len(records)}")
    print(f"Skipped open         : "
    f"{skipped_open}")
    print(f"Skipped missing      : "
    f"{skipped_missing}")
    print(f"Missing images       : "
    f"{skipped_missing_image}")
    counts = Counter(row["label"] for row in records)
    print(f"NO={counts[0]} | "
    f"YES={counts[1]}")
    return records

def image_disjoint_split(records, ):
    image_to_rows = defaultdict(list)
    for row in records:
        image_to_rows[row["image_name"]].append(row)
    unique_images = sorted(image_to_rows.keys())
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(unique_images)
    num_images = len(unique_images)
    num_train = int(round(TRAIN_RATIO * num_images))
    num_val = int(round(VAL_RATIO * num_images))
    train_images = set(unique_images[:num_train])
    val_images = set(unique_images[num_train:
                                   num_train + num_val])
    test_images = set(unique_images[num_train + num_val:])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [
        row for row in records if row["image_name"] in train_images]
    val_records = [
        row for row in records if row["image_name"] in val_images]
    test_records = [
        row for row in records if row["image_name"] in test_images]
    print("\n" + "=" * 75)
    print("FIXED IMAGE-DISJOINT SPLIT")
    print("=" * 75)
    print(f"Split seed : "
    f"{SPLIT_SEED}")
    print(f"Train      : "
    f"{len(train_records)}")
    print(f"Validation : "
    f"{len(val_records)}")
    print(f"Test       : "
    f"{len(test_records)}")
    # Expected fixed split.
    expected = {
        "train": 817,
        "validation": 177,
        "test": 199, }
    actual = {
        "train": len(train_records),
        "validation": len(val_records),
        "test": len(test_records), }
    for split_name in expected:
        if (actual[split_name] != expected[split_name]):
            print(f"WARNING: {split_name}: "
            f"expected "
            f"{expected[split_name]}, "
            f"found "
            f"{actual[split_name]}")
    split_info = {
        "split_seed": int(SPLIT_SEED),
        "train_images": sorted(train_images),
        "validation_images": sorted(val_images),
        "test_images": sorted(test_images),
        "train_size": len(train_records),
        "validation_size": len(val_records),
        "test_size": len(test_records), }
    with open(SPLIT_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(split_info, f, indent=2, )
    return (train_records, val_records, test_records,)

class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = list(records)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224,)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
                std=[0.229, 0.224, 0.225, ], ), ])
    def __len__(self, ):
        return len(self.records)
    def __getitem__(self, index, ):
        row = (self.records[index])
        image = (Image.open(row["image_path"]).convert("RGB"))
        image = (self.transform(image))
        return {
            "image": image,
            "question": row["question"],
            "label": torch.tensor(row["label"], dtype=torch.long, ), }

def collate_fn(batch, ):
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(), }

def keep_patch_tokens_only(z, ):
    if z.ndim != 3:
        raise RuntimeError(f"Expected [B,N,D], "
        f"received {tuple(z.shape)}")
    if z.size(1) == 196:
        return z
    if z.size(1) == 197:
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 tokens, "
    f"received {z.size(1)}")
# ============================================================
# BOTTLENET++ ENCODER
# ============================================================
class BottleNetPPEncoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=VISUAL_DIM,
            out_channels=BOTTLENECK_CHANNELS,
            kernel_size=BOTTLENECK_KERNEL_SIZE,
            stride=BOTTLENECK_STRIDE,
            padding=0,
            bias=False, )
        self.bn = nn.BatchNorm2d(BOTTLENECK_CHANNELS)
        self.activation = (nn.Sigmoid())
    def forward(self, x, ):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class IdentityChannel(nn.Module):
    def forward(self, x, ):
        return x
# ============================================================
# BOTTLENET++ DECODER
# ============================================================
class BottleNetPPDecoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_channels=BOTTLENECK_CHANNELS,
            out_channels=VISUAL_DIM,
            kernel_size=BOTTLENECK_KERNEL_SIZE,
            stride=BOTTLENECK_STRIDE,
            padding=0,
            bias=False, )
        self.bn = nn.BatchNorm2d(VISUAL_DIM)
        self.activation = nn.ReLU(inplace=False)
    def forward(self, x, ):
        x = self.deconv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x
# ============================================================
# BOTTLENET++ CENTRALIZED SPLIT VQA
# ============================================================
class BottleNetPPVQA(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
            pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False
        self.bottleneck_encoder = (BottleNetPPEncoder())
        self.channel = (IdentityChannel())
        self.bottleneck_decoder = (BottleNetPPDecoder())
        self.visual_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.question_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.vqa_model = (ServerVQAModel(visual_dim=VISUAL_DIM,
            question_dim=QUESTION_DIM,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, ))
    def encode_bottleneck(self, z, ):
        batch_size = (z.size(0))
        # [B,196,384]
        # ->
        # [B,384,14,14]
        x = (z.reshape(batch_size, GRID_SIZE, GRID_SIZE, VISUAL_DIM, ).permute(0, 3, 1, 2, ).contiguous())
        compressed = (self.bottleneck_encoder(x))
        return compressed
    def decode_bottleneck(self, compressed, ):
        decoded = (self.bottleneck_decoder(compressed))
        batch_size = (decoded.size(0))
        # [B,384,14,14]
        # ->
        # [B,196,384]
        z_reconstructed = (
            decoded.permute(0, 2, 3, 1, ).contiguous().reshape(batch_size, NUM_PATCH_TOKENS, VISUAL_DIM, ))
        return z_reconstructed
    def forward(self, images, questions, ):
        device = (images.device)
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z_full = (self.vision_encoder(images))
            z_full = (keep_patch_tokens_only(z_full))
            q = (self.question_encoder(questions, device, ))
        # BottleNet++ compression.
        compressed = (self.encode_bottleneck(z_full))
        transmitted = (self.channel(compressed))
        z_reconstructed = (self.decode_bottleneck(transmitted))
        # Same VQA-RAD regularization.
        z_reconstructed = (self.visual_dropout(z_reconstructed))
        q = (self.question_dropout(q))
        logits = (self.vqa_model(z_reconstructed, q, ))
        return (logits, compressed, z_reconstructed,)

def compute_class_weights(train_records, device, ):
    counts = Counter(row["label"] for row in train_records)
    total = len(train_records)
    weights = []
    for cls in [0, 1, ]:
        n_cls = counts[cls]
        if n_cls == 0:
            weights.append(1.0)
        else:
            weights.append(total / (2.0 * n_cls))
    weights = torch.tensor(weights, dtype=torch.float32, device=device, )
    print("\nClass weights:")
    print(f"NO  : "
    f"{weights[0].item():.4f}")
    print(f"YES : "
    f"{weights[1].item():.4f}")
    return weights

def balanced_accuracy(labels, predictions, ):
    labels = np.asarray(labels, dtype=np.int64, )
    predictions = np.asarray(predictions, dtype=np.int64, )
    recalls = []
    for cls in [0, 1, ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            continue
        recalls.append(float((predictions[mask] == cls).mean()))
    if not recalls:
        return 0.0
    return float(np.mean(recalls))
def class_accuracies(labels, predictions, ):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    result = {}
    for cls, name in [(0, "NO",), (1, "YES",), ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            result[name] = None
        else:
            result[name] = float((predictions[mask] == cls).mean())
    return result

def train_one_epoch(model, loader, optimizer, criterion, device, ):
    model.train()
    # Frozen modules stay fixed.
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _, _,) = model(images, questions, )
        loss = (criterion(logits, labels, ))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad],
            max_norm=5.0, )
        optimizer.step()
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        predictions = (logits.argmax(dim=1))
        total_correct += int((predictions == labels).sum().item())
        total_samples += (batch_size)
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ), }

@torch.no_grad()
def evaluate(model, loader, criterion, device, ):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    predictions_all = []
    for batch in loader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _, _,) = model(images, questions, )
        loss = (criterion(logits, labels, ))
        predictions = (logits.argmax(dim=1))
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_samples += (batch_size)
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(predictions.detach().cpu().tolist())
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    predictions_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == predictions_np).mean())
    bal_acc = (balanced_accuracy(labels_np, predictions_np, ))
    cls_acc = (class_accuracies(labels_np, predictions_np, ))
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": accuracy,
        "balanced_accuracy": float(bal_acc),
        "NO_accuracy": cls_acc["NO"],
        "YES_accuracy": cls_acc["YES"], }

def run_one_seed(seed, train_records, val_records, test_records, device, ):
    print("\n\n" + "#" * 95)
    print(f"VQA-RAD BOTTLENET++ SPLIT "
    f"| SEED {seed}")
    print("#" * 95)
    set_seed(seed)
    train_dataset = (VQARadDataset(train_records))
    val_dataset = (VQARadDataset(val_records))
    test_dataset = (VQARadDataset(test_records))
    train_generator = (torch.Generator())
    train_generator.manual_seed(int(seed))
    train_loader = DataLoader(train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=train_generator, )
    val_loader = DataLoader(val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False, )
    test_loader = DataLoader(test_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False, )
    model = (BottleNetPPVQA().to(device))
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad]
    print("\nBottleNet++ compressed shape:")
    print(f"[{BOTTLENECK_CHANNELS}, "
    f"{BOTTLENECK_HEIGHT}, "
    f"{BOTTLENECK_WIDTH}]")
    print(f"Compressed float values : "
    f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample       : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample        : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print(f"Visual reduction        : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print(f"Trainable parameters    : "
    f"{sum(p.numel() for p in trainable_parameters):,}")
    class_weights = (compute_class_weights(train_records, device, ))
    criterion = (nn.CrossEntropyLoss(weight=class_weights))
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
    checkpoint_path = (OUTPUT_DIR / ("bottlenetpp_split_vqarad_"
                                     f"seed{seed}_best.pth"))
    best_val_balanced_accuracy = -1.0
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = (train_one_epoch(model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device, ))
        val_metrics = (evaluate(model=model,
            loader=val_loader,
            criterion=criterion,
            device=device, ))
        print(f"\nEpoch "
        f"{epoch}/{NUM_EPOCHS}")
        print(f"Train loss     : "
        f"{train_metrics['loss']:.4f}")
        print(f"Train accuracy : "
        f"{train_metrics['accuracy']:.4f}")
        print(f"Val loss       : "
        f"{val_metrics['loss']:.4f}")
        print(f"Val accuracy   : "
        f"{val_metrics['accuracy']:.4f}")
        print(f"Val bal. acc.  : "
        f"{val_metrics['balanced_accuracy']:.4f}")
        history.append({
            "epoch": int(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]), })
        improved_balanced = (val_metrics["balanced_accuracy"] > best_val_balanced_accuracy + 1e-6)
        tied_balanced = (abs(val_metrics["balanced_accuracy"] - best_val_balanced_accuracy) <= 1e-6)
        better_accuracy = (tied_balanced and val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        tied_accuracy = (tied_balanced and abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12)
        better_loss = (tied_accuracy and val_metrics["loss"] < best_val_loss)
        improved = (improved_balanced or better_accuracy or better_loss)
        if improved:
            best_val_balanced_accuracy = float(val_metrics["balanced_accuracy"])
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({
                "dataset": "VQA-RAD",
                "method": ("BottleNet++-style "
                           "centralized split"),
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_balanced_accuracy": float(best_val_balanced_accuracy),
                "best_val_loss": float(best_val_loss),
                "model_state_dict": model.state_dict(),
                "bottleneck_channels": int(BOTTLENECK_CHANNELS),
                "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
                "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
                "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE), },
                checkpoint_path, )
            print("*** Best model updated ***")
        else:
            epochs_without_improvement += 1
        print(f"Early stopping: "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("Early stopping triggered.")
            break
    checkpoint = torch.load(checkpoint_path,
        map_location=device, )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, )
    final_val = evaluate(model=model,
        loader=val_loader,
        criterion=criterion,
        device=device, )
    final_test = evaluate(model=model,
        loader=test_loader,
        criterion=criterion,
        device=device, )
    print("\n" + "=" * 85)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 85)
    print(f"Best epoch              : "
    f"{best_epoch}")
    print(f"Validation accuracy     : "
    f"{final_val['accuracy']:.4f}")
    print(f"Validation balanced acc.: "
    f"{final_val['balanced_accuracy']:.4f}")
    print(f"Test accuracy           : "
    f"{final_test['accuracy']:.4f}")
    print(f"Test balanced accuracy  : "
    f"{final_test['balanced_accuracy']:.4f}")
    print(f"Visual KiB/sample       : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample        : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print("=" * 85)
    result = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "validation": final_val,
        "test": final_test,
        "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT),
        "checkpoint": str(checkpoint_path),
        "history": history, }
    del model
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    if len(values) > 1:
        std = float(np.std(values, ddof=1, ))
    else:
        std = 0.0
    return (mean, std,)

def save_summary_csv(summary, ):
    rows = [
        ("Validation Accuracy", summary["val_accuracy_mean"], summary["val_accuracy_std"],),
        ("Validation Balanced Accuracy", summary["val_balanced_accuracy_mean"], summary["val_balanced_accuracy_std"],),
        ("Test Accuracy", summary["test_accuracy_mean"], summary["test_accuracy_std"],),
        ("Test Balanced Accuracy", summary["test_balanced_accuracy_mean"], summary["test_balanced_accuracy_std"],),
        ("Visual KiB/sample", summary["visual_kib"], 0.0,),
        ("Total KiB/sample", summary["total_kib"], 0.0,), ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean", "Sample Std", ])
        writer.writerows(rows)

def main():
    print("\n" + "=" * 100)
    print("VQA-RAD BOTTLENET++-STYLE "
          "CENTRALIZED SPLIT")
    print("=" * 100)
    print(f"Split seed            : "
    f"{SPLIT_SEED}")
    print(f"Training seeds        : "
    f"{RUN_SEEDS}")
    print(f"Bottleneck shape      : "
    f"{BOTTLENECK_CHANNELS}"
    f"x{BOTTLENECK_HEIGHT}"
    f"x{BOTTLENECK_WIDTH}")
    print(f"Compressed values     : "
    f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample     : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Question KiB/sample   : "
    f"{QUESTION_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample      : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print(f"Visual reduction      : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("=" * 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )

    records = (load_closed_vqarad_records())
    (train_records, val_records, test_records,) = (image_disjoint_split(records))

    all_results = []
    for run_number, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 100)
        print(f"RUN {run_number}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 100)
        result = run_one_seed(seed=seed,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            device=device, )
        all_results.append(result)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results}, f, indent=2, )

    (val_accuracy_mean, val_accuracy_std,) = mean_std([result["validation"]["accuracy"] for result in all_results])
    (val_balanced_accuracy_mean, val_balanced_accuracy_std,) = mean_std(
        [result["validation"]["balanced_accuracy"] for result in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([result["test"]["accuracy"] for result in all_results])
    (test_balanced_accuracy_mean, test_balanced_accuracy_std,) = mean_std(
        [result["test"]["balanced_accuracy"] for result in all_results])
    summary = {
        "num_seeds": len(RUN_SEEDS),
        "seeds": RUN_SEEDS,
        "bottleneck_channels": int(BOTTLENECK_CHANNELS),
        "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
        "compressed_values": int(BOTTLENECK_VALUES),
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "val_balanced_accuracy_mean": val_balanced_accuracy_mean,
        "val_balanced_accuracy_std": val_balanced_accuracy_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "test_balanced_accuracy_mean": test_balanced_accuracy_mean,
        "test_balanced_accuracy_std": test_balanced_accuracy_std,
        "visual_kib": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT), }
    final_output = {
        "experiment": ("VQA-RAD BottleNet++-style "
                       "centralized split 10-seed baseline"),
        "configuration": {
            "split_seed": SPLIT_SEED,
            "epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "server_hidden_dim": SERVER_HIDDEN_DIM,
            "representation_dropout": REPRESENTATION_DROPOUT,
            "bottleneck_channels": BOTTLENECK_CHANNELS,
            "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
            "identity_channel": True, },
        "runs": all_results,
        "summary": summary, }
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_summary_csv(summary)

    print("\n\n" + "=" * 100)
    print("FINAL VQA-RAD BOTTLENET++ RESULTS")
    print("=" * 100)
    print("\nValidation Accuracy:")
    print(f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("\nValidation Balanced Accuracy:")
    print(f"{100.0 * val_balanced_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_balanced_accuracy_std:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("\nTest Balanced Accuracy:")
    print(f"{100.0 * test_balanced_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_balanced_accuracy_std:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample  : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print(f"Visual reduction  : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\n" + "=" * 75)
    print("PAPER-READY RESULT")
    print("=" * 75)
    print("BottleNet++ Split Val Acc.  : "
    f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("BottleNet++ Split Test Acc. : "
    f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("Visual communication        : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f} KiB/sample")
    print("Total communication         : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f} KiB/sample")
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print("=" * 100 + "\n")

if __name__ == "__main__":
    main()
