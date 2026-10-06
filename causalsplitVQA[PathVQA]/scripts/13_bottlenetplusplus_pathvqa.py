# ============================================================
# 7_BottleNetPP_Split_PathVQA_10seeds.py
#
# PathVQA BottleNet++-style centralized split baseline
#
# DATA:
#   Official PathVQA train / validation / test splits
#   Closed YES / NO questions only
#
# PathVQA settings:
#   batch size        = 8
#   max epochs        = 40
#   learning rate     = 2e-4
#   weight decay      = 1e-4
#   hidden dim        = 384
#   loss              = CrossEntropyLoss
#   early stopping    = patience 8
#   model selection   = highest validation accuracy
#                       lower val loss as tie-break
#
# Seeds:
#   42 ... 51
#
# ------------------------------------------------------------
# CLIENT:
#
# Image
#   |
# Frozen ViT-S/16
#   |
# Z_full [B,196,384]
#   |
# reshape
#   v
# [B,384,14,14]
#   |
# BottleNet++ Encoder:
# Conv2d(384 -> 8, kernel=2, stride=2)
# BatchNorm2d
# Sigmoid
#   |
#   v
# [B,8,7,7]
#
# THIS is the transmitted visual representation.
#
# ------------------------------------------------------------
# SERVER:
#
# [B,8,7,7]
#   |
# Identity channel
#   |
# BottleNet++ Decoder:
# ConvTranspose2d(8 -> 384, kernel=2, stride=2)
# BatchNorm2d
# ReLU
#   |
# [B,384,14,14]
#   |
# reshape
#   v
# [B,196,384]
#   |
# ServerVQAModel + DistilBERT question embedding
#   |
# Yes / No
#
# ------------------------------------------------------------
# COMMUNICATION
#
# BottleNet++:
#   8 x 7 x 7 = 392 float32 values
#
# Visual:
#   392 * 4 / 1024
#   = 1.53125 KiB/sample
#
# Question:
#   768 * 4 / 1024
#   = 3.00 KiB/sample
#
# Total:
#   4.53125 KiB/sample
#
# CausalSplit-VQA K=1:
#   1 x 384 float32
#   = 1.50 KiB visual
#   = 4.50 KiB total
#
# Thus BottleNet++ and CausalSplit-VQA are nearly
# communication-matched.
#
# NOTE:
# This is a BottleNet++-STYLE reliable-channel baseline.
# The original BottleNet++ paper models AWGN/BEC channels.
# Here an identity channel is used so the comparison focuses
# specifically on learned split-point feature compression.
import sys
import json
import csv
import gc
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (Dataset, DataLoader, )
from torchvision import transforms
from datasets import load_from_disk
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )

PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
NUM_CLASSES = 2
GRID_SIZE = 14
NUM_PATCH_TOKENS = (GRID_SIZE * GRID_SIZE)
VISUAL_DIM = 384
QUESTION_DIM = 768
BYTES_PER_FLOAT = 4
BOTTLENECK_CHANNELS = 8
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

RUN_SEEDS = list(range(42, 52, ))
OUTPUT_DIR = (PROJECT_ROOT / "bottlenetpp_split_pathvqa_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
ALL_RUNS_JSON = (OUTPUT_DIR / "bottlenetpp_split_pathvqa_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "bottlenetpp_split_pathvqa_10seed_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "bottlenetpp_split_pathvqa_10seed_summary.csv")

def set_seed(seed, ):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224,)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
        std=[0.229, 0.224, 0.225, ], ), ])

class PathVQADataset(Dataset):
    def __init__(self, dataset_dict, split, transform=None, ):
        super().__init__()
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
            f"Available splits: "
            f"{list(dataset_dict.keys())}")
        self.dataset = (dataset_dict[split])
        self.split = (split)
        self.transform = (transform)
        required_columns = {"image", "question", "answer", }
        missing_columns = (required_columns - set(self.dataset.column_names))
        if missing_columns:
            raise KeyError(f"Missing columns in "
            f"'{split}': "
            f"{sorted(missing_columns)}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for index, answer in enumerate(self.dataset["answer"]):
            normalized = (self.normalize_answer(answer))
            if normalized == "yes":
                self.indices.append(index)
                self.labels.append(1)
                yes_count += 1
            elif normalized == "no":
                self.indices.append(index)
                self.labels.append(0)
                no_count += 1
        print(f"\nPathVQA {split}")
        print(f"Original QA pairs : "
        f"{len(self.dataset):,}")
        print(f"Yes/No QA pairs   : "
        f"{len(self.indices):,}")
        print(f"YES               : "
        f"{yes_count:,}")
        print(f"NO                : "
        f"{no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No samples "
            f"found in {split}.")
    @staticmethod
    def normalize_answer(answer, ):
        if answer is None:
            return None
        answer = (str(answer).strip().lower().strip(" .,!?:;\"'"))
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        original_index = (self.indices[index])
        sample = (self.dataset[original_index])
        image = (sample["image"].convert("RGB"))
        if self.transform is not None:
            image = (self.transform(image))
        question = (str(sample["question"]).strip())
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {
            "image": image,
            "question": question,
            "label": label,
            "original_index": int(original_index), }

def collate_fn(batch, ):
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(), }

def keep_patch_tokens_only(z, ):
    if z.ndim != 3:
        raise RuntimeError(f"Expected [B,N,D], got "
        f"{tuple(z.shape)}")
    if (z.size(1) == NUM_PATCH_TOKENS):
        return z
    if (z.size(1) == NUM_PATCH_TOKENS + 1):
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 "
    f"tokens, got {z.size(1)}")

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

class BottleNetPPDecoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.deconv = (nn.ConvTranspose2d(in_channels=BOTTLENECK_CHANNELS,
            out_channels=VISUAL_DIM,
            kernel_size=BOTTLENECK_KERNEL_SIZE,
            stride=BOTTLENECK_STRIDE,
            padding=0,
            bias=False, ))
        self.bn = nn.BatchNorm2d(VISUAL_DIM)
        self.activation = (nn.ReLU(inplace=False))
    def forward(self, x, ):
        x = self.deconv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class BottleNetPPPathVQA(nn.Module):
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

        self.vqa_model = (ServerVQAModel(visual_dim=VISUAL_DIM,
            question_dim=QUESTION_DIM,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, ))
    def encode_visual(self, z_full, ):
        batch_size = (z_full.size(0))
        # ----------------------------------------------------
        # [B,196,384]
        # ->
        # [B,384,14,14]
        # ----------------------------------------------------
        x = (z_full.reshape(batch_size, GRID_SIZE, GRID_SIZE, VISUAL_DIM, ).permute(0, 3, 1, 2, ).contiguous())
        compressed = (self.bottleneck_encoder(x))
        return compressed
    def decode_visual(self, compressed, ):
        decoded = (self.bottleneck_decoder(compressed))
        batch_size = (decoded.size(0))
        # ----------------------------------------------------
        # [B,384,14,14]
        # ->
        # [B,196,384]
        # ----------------------------------------------------
        z_reconstructed = (
            decoded.permute(0, 2, 3, 1, ).contiguous().reshape(batch_size, NUM_PATCH_TOKENS, VISUAL_DIM, ))
        return z_reconstructed
    def forward(self, images, questions, ):
        device = (images.device)
        # Keep frozen encoders fixed.
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z_full = (self.vision_encoder(images))
            z_full = (keep_patch_tokens_only(z_full))
            q = (self.question_encoder(questions, device, ))

        compressed = (self.encode_visual(z_full))

        transmitted = (self.channel(compressed))

        z_reconstructed = (self.decode_visual(transmitted))

        logits = (self.vqa_model(z_reconstructed, q, ))
        return (logits, compressed, z_reconstructed,)

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    # Frozen encoders must remain in eval mode.
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _, _,) = model(images, questions, )
        loss = (criterion(logits, labels, ))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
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
def evaluate(model, dataloader, criterion, device, ):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    yes_correct = 0
    yes_total = 0
    no_correct = 0
    no_total = 0
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _, _,) = model(images, questions, )
        loss = (criterion(logits, labels, ))
        predictions = (logits.argmax(dim=1))
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((predictions == labels).sum().item())
        total_samples += (batch_size)
        yes_mask = (labels == 1)
        no_mask = (labels == 0)
        yes_total += int(yes_mask.sum().item())
        no_total += int(no_mask.sum().item())
        if yes_mask.any():
            yes_correct += int((predictions[yes_mask] == labels[yes_mask]).sum().item())
        if no_mask.any():
            no_correct += int((predictions[no_mask] == labels[no_mask]).sum().item())
    accuracy = (total_correct / max(total_samples, 1, ))
    yes_accuracy = (yes_correct / yes_total
    if yes_total > 0
    else 0.0)
    no_accuracy = (no_correct / no_total
    if no_total > 0
    else 0.0)
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": float(accuracy),
        "YES_accuracy": float(yes_accuracy),
        "NO_accuracy": float(no_accuracy),
        "balanced_accuracy": float(balanced_accuracy), }

def run_one_seed(seed, train_dataset, val_dataset, test_dataset, device, ):
    print("\n\n" + "#" * 100)
    print(f"PATHVQA BOTTLENET++ SPLIT "
    f"| SEED {seed}")
    print("#" * 100)
    set_seed(seed)

    train_generator = (torch.Generator())
    train_generator.manual_seed(int(seed) + 100000)
    train_loader = (DataLoader(train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        drop_last=False,
        generator=train_generator, ))
    val_loader = (DataLoader(val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        drop_last=False, ))
    test_loader = (DataLoader(test_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        drop_last=False, ))

    set_seed(seed)
    model = (BottleNetPPPathVQA().to(device))
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad]
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    print(f"Total parameters       : "
    f"{total_parameters:,}")
    print(f"Trainable parameters   : "
    f"{trainable_count:,}")
    print(f"Frozen parameters      : "
    f"{total_parameters - trainable_count:,}")
    print(f"Compressed shape       : "
    f"{BOTTLENECK_CHANNELS}"
    f"x{BOTTLENECK_HEIGHT}"
    f"x{BOTTLENECK_WIDTH}")
    print(f"Compressed values      : "
    f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample      : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Question KiB/sample    : "
    f"{QUESTION_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample       : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction       : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")

    criterion = (nn.CrossEntropyLoss())
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))

    seed_dir = (OUTPUT_DIR / f"seed_{seed}")
    seed_dir.mkdir(parents=True, exist_ok=True, )
    checkpoint_path = (seed_dir / "bottlenetpp_pathvqa_best.pth")
    history_path = (seed_dir / "training_history.json")
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = (train_one_epoch(model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device, ))
        val_metrics = (evaluate(model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device, ))
        print(f"\nSeed {seed} | "
        f"Epoch {epoch:03d}/"
        f"{NUM_EPOCHS:03d}")
        print(f"Train loss = "
        f"{train_metrics['loss']:.4f}")
        print(f"Train acc  = "
        f"{train_metrics['accuracy']:.4f}")
        print(f"Val loss   = "
        f"{val_metrics['loss']:.4f}")
        print(f"Val acc    = "
        f"{val_metrics['accuracy']:.4f}")
        print(f"Val bal    = "
        f"{val_metrics['balanced_accuracy']:.4f}")
        history.append({
            "epoch": int(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "validation_loss": float(val_metrics["loss"]),
            "validation_accuracy": float(val_metrics["accuracy"]),
            "validation_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "validation_YES_accuracy": float(val_metrics["YES_accuracy"]),
            "validation_NO_accuracy": float(val_metrics["NO_accuracy"]), })

        improved = (val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        tied_better_loss = (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12
                            and
                            val_metrics["loss"] < best_val_loss)
        if (improved or tied_better_loss):
            best_val_accuracy = (float(val_metrics["accuracy"]))
            best_val_loss = (float(val_metrics["loss"]))
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({
                "dataset": "PathVQA",
                "task": "binary_yes_no",
                "method": ("BottleNet++-style "
                           "centralized split"),
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "model_state_dict": model.state_dict(),
                "configuration": {
                    "batch_size": int(BATCH_SIZE),
                    "num_epochs": int(NUM_EPOCHS),
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                    "bottleneck_channels": int(BOTTLENECK_CHANNELS),
                    "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
                    "compressed_values": int(BOTTLENECK_VALUES),
                    "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
                    "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
                    "identity_channel": True, }, },
                str(checkpoint_path), )
            print(f">>> Best model updated "
            f"at epoch {best_epoch}")
        else:
            epochs_without_improvement += 1
        print(f"Early-stop counter: "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print(f"Early stopping "
            f"at epoch {epoch}.")
            break

    with open(history_path, "w", encoding="utf-8", ) as f:
        json.dump(history, f, indent=2, )

    checkpoint = (torch.load(str(checkpoint_path), map_location=device, ))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, )

    final_val = (evaluate(model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device, ))

    final_test = (evaluate(model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device, ))

    result = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "validation_loss": float(final_val["loss"]),
        "validation_accuracy": float(final_val["accuracy"]),
        "validation_balanced_accuracy": float(final_val["balanced_accuracy"]),
        "validation_YES_accuracy": float(final_val["YES_accuracy"]),
        "validation_NO_accuracy": float(final_val["NO_accuracy"]),
        "test_loss": float(final_test["loss"]),
        "test_accuracy": float(final_test["accuracy"]),
        "test_balanced_accuracy": float(final_test["balanced_accuracy"]),
        "test_YES_accuracy": float(final_test["YES_accuracy"]),
        "test_NO_accuracy": float(final_test["NO_accuracy"]),
        "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT),
        "checkpoint": str(checkpoint_path),
        "history": str(history_path), }
    print("\n" + "=" * 90)
    print(f"FINAL | PATHVQA "
    f"BOTTLENET++ | SEED {seed}")
    print("=" * 90)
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
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample        : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction        : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("=" * 90)

    del model
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values, ):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    if len(values) > 1:
        std = float(np.std(values, ddof=1, ))
    else:
        std = 0.0
    return (mean, std,)

def build_summary(all_results, ):
    metric_names = [
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_YES_accuracy",
        "validation_NO_accuracy",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_YES_accuracy",
        "test_NO_accuracy",
        "validation_loss",
        "test_loss", ]
    summary = {
        "experiment": ("PathVQA BottleNet++-style "
                       "centralized split 10-seed baseline"),
        "dataset": "PathVQA",
        "num_seeds": len(RUN_SEEDS),
        "seeds": RUN_SEEDS,
        "dataset_sizes": {
            "train": 9751,
            "validation": 3125,
            "test": 3362, },
        "training": {
            "max_epochs": NUM_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "server_hidden_dim": SERVER_HIDDEN_DIM, },
        "bottlenetpp": {
            "bottleneck_channels": BOTTLENECK_CHANNELS,
            "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
            "compressed_values": BOTTLENECK_VALUES,
            "identity_channel": True,
            "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
            "question_kib_per_sample": float(QUESTION_KIB_PER_SAMPLE),
            "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
            "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT), },
        "std_definition": ("sample standard deviation "
                           "across seeds, ddof=1"), }
    for metric in metric_names:
        values = [
            result[metric]
            for result in all_results
        ]
        mean_value, std_value = (mean_std(values))
        summary[metric] = {
            "mean": mean_value,
            "std": std_value,
            "values": values, }
    return summary

def save_summary_csv(all_results, summary, ):
    fields = [
        "seed",
        "best_epoch",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "test_accuracy",
        "test_balanced_accuracy",
        "validation_loss",
        "test_loss",
        "visual_KiB",
        "total_KiB",
        "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for result in all_results:
            writer.writerow({
                "seed": result["seed"],
                "best_epoch": result["best_epoch"],
                "validation_accuracy": result["validation_accuracy"],
                "validation_balanced_accuracy": result["validation_balanced_accuracy"],
                "test_accuracy": result["test_accuracy"],
                "test_balanced_accuracy": result["test_balanced_accuracy"],
                "validation_loss": result["validation_loss"],
                "test_loss": result["test_loss"],
                "visual_KiB": VISUAL_KIB_PER_SAMPLE,
                "total_KiB": TOTAL_KIB_PER_SAMPLE,
                "checkpoint": result["checkpoint"], })
        writer.writerow({})
        writer.writerow({
            "seed": "MEAN",
            "validation_accuracy": summary["validation_accuracy"]["mean"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["mean"],
            "validation_loss": summary["validation_loss"]["mean"],
            "test_loss": summary["test_loss"]["mean"],
            "visual_KiB": VISUAL_KIB_PER_SAMPLE,
            "total_KiB": TOTAL_KIB_PER_SAMPLE, })
        writer.writerow({
            "seed": "STD",
            "validation_accuracy": summary["validation_accuracy"]["std"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["std"],
            "validation_loss": summary["validation_loss"]["std"],
            "test_loss": summary["test_loss"]["std"], })

def main():
    print("\n" + "=" * 110)
    print("PATHVQA BOTTLENET++-STYLE "
          "CENTRALIZED SPLIT | 10 SEEDS")
    print("=" * 110)
    print(f"PathVQA root          : "
    f"{PATHVQA_ROOT}")
    print(f"Seeds                 : "
    f"{RUN_SEEDS}")
    print(f"Epochs                : "
    f"{NUM_EPOCHS}")
    print(f"Patience              : "
    f"{EARLY_STOPPING_PATIENCE}")
    print(f"Batch size            : "
    f"{BATCH_SIZE}")
    print(f"Learning rate         : "
    f"{LEARNING_RATE}")
    print(f"Weight decay          : "
    f"{WEIGHT_DECAY}")
    print(f"Hidden dim            : "
    f"{SERVER_HIDDEN_DIM}")
    print(f"Compressed shape      : "
    f"{BOTTLENECK_CHANNELS}"
    f"x{BOTTLENECK_HEIGHT}"
    f"x{BOTTLENECK_WIDTH}")
    print(f"Compressed values     : "
    f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample     : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Question KiB/sample   : "
    f"{QUESTION_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample      : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction      : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("=" * 110)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA:", torch.version.cuda, )

    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError("PATHVQA_ROOT not found:\n"
        f"{PATHVQA_ROOT}")
    print("\nLoading PathVQA dataset...")
    dataset_dict = (load_from_disk(str(PATHVQA_ROOT)))
    train_dataset = (PathVQADataset(dataset_dict=dataset_dict,
        split="train",
        transform=IMAGE_TRANSFORM, ))
    val_dataset = (PathVQADataset(dataset_dict=dataset_dict,
        split="validation",
        transform=IMAGE_TRANSFORM, ))
    test_dataset = (PathVQADataset(dataset_dict=dataset_dict,
        split="test",
        transform=IMAGE_TRANSFORM, ))

    expected_sizes = (9751, 3125, 3362,)
    actual_sizes = (
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),)
    print("\nFinal Yes/No sizes:")
    print(f"Train      : "
    f"{actual_sizes[0]}")
    print(f"Validation : "
    f"{actual_sizes[1]}")
    print(f"Test       : "
    f"{actual_sizes[2]}")
    if (actual_sizes != expected_sizes):
        raise RuntimeError("Unexpected PathVQA "
                           "Yes/No subset sizes.\n"
        f"Expected: {expected_sizes}\n"
        f"Found   : {actual_sizes}")

    all_results = []
    for run_index, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 110)
        print(f"RUN "
        f"{run_index}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 110)
        result = (run_one_seed(seed=seed,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            device=device, ))
        all_results.append(result)
        # Save progress after each run.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({
                "completed_runs": len(all_results),
                "target_runs": len(RUN_SEEDS),
                "runs": all_results,
            }, f, indent=2, )

    summary = (build_summary(all_results))
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    save_summary_csv(all_results, summary, )
    print("\n\n" + "=" * 110)
    print("FINAL PATHVQA BOTTLENET++ "
          "10-SEED RESULTS")
    print("=" * 110)
    print("\nValidation Accuracy:")
    print(f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * summary['test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("\nTest Balanced Accuracy:")
    print(f"{100.0 * summary['test_balanced_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_balanced_accuracy']['std']:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample  : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction  : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\n" + "=" * 75)
    print("PAPER-READY RESULTS")
    print("=" * 75)
    print("BottleNet++ Split Val Acc.  : "
    f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("BottleNet++ Split Test Acc. : "
    f"{100.0 * summary['test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("Visual communication        : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Total communication         : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Visual reduction            : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print("=" * 110 + "\n")

if __name__ == "__main__":
    main()
