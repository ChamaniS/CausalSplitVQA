# ============================================================
# 7_BottleNetPP_Split_SLAKE_10seeds.py
#
# SLAKE BottleNet++-style learned activation compression
#
# PURPOSE
# -------
# Communication-efficient split-learning baseline for comparison
# with CausalSplit-VQA.
#
# Frozen client encoders:
#   Frozen ViT-S/16
#   Frozen DistilBERT
#
# Visual representation:
#   Full Z = [B,196,384]
#
# Reshape:
#   [B,196,384]
#       ->
#   [B,384,14,14]
#
# BottleNet++ encoder:
#   Conv2d(384 -> 8, kernel=2, stride=2)
#   BatchNorm2d
#   Sigmoid
#
# Compressed activation:
#   [B,8,7,7]
#
# Number of transmitted values:
#   8 * 7 * 7 = 392
#
# Float32 visual communication:
#   392 * 4 bytes / 1024
#   = 1.53125 KiB/sample
#
# Question communication:
#   768 * 4 / 1024
#   = 3.00 KiB/sample
#
# Total:
#   1.53125 + 3.00
#   = 4.53125 KiB/sample
#
# BottleNet++ decoder:
#   ConvTranspose2d(8 -> 384, kernel=2, stride=2)
#   BatchNorm2d
#   ReLU
#
# Restore:
#   [B,384,14,14]
#       ->
#   [B,196,384]
#
# Then:
#   ServerVQAModel
#
# IMPORTANT
# ---------
# This is a BottleNet++-STYLE reliable-channel baseline.
# The original BottleNet++ paper explicitly models AWGN/BEC.
# Here the communication channel is identity so that we compare
# learned split-point feature compression rather than wireless
# channel robustness.
#
# Training:
#   40 epochs
#   batch size = 8
#   lr = 2e-4
#   weight decay = 1e-4
#   hidden dim = 384
#   validation-accuracy model selection
#   early stopping patience = 8
import sys
import json
import csv
import gc
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (DataLoader, )
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "groundedcf").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "groundedcf").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )
from causalsplit.data import (SlakeDataset, )
from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )
SLAKE_ROOT = Path(r"C:\Users\csj5\Projects\Data\Slake\SLAKE")
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
NUM_CLASSES = 2
NUM_PATCH_TOKENS = 196
GRID_SIZE = 14
VISUAL_DIM = 384
QUESTION_DIM = 768
# Original:
#   384 channels x 14 x 14
# Encoder:
#   384 -> 8 channels
#   14x14 -> 7x7
# Compressed:
#   8 x 7 x 7 = 392 float32 values
# ============================================================
BOTTLENECK_CHANNELS = 8
BOTTLENECK_KERNEL_SIZE = 2
BOTTLENECK_STRIDE = 2
BYTES_PER_FLOAT = 4

BOTTLENECK_VALUES = (BOTTLENECK_CHANNELS * 7 * 7)
VISUAL_KIB_PER_SAMPLE = (BOTTLENECK_VALUES * BYTES_PER_FLOAT / 1024.0)
QUESTION_KIB_PER_SAMPLE = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
TOTAL_KIB_PER_SAMPLE = (VISUAL_KIB_PER_SAMPLE + QUESTION_KIB_PER_SAMPLE)
FULL_VISUAL_KIB_PER_SAMPLE = (NUM_PATCH_TOKENS * VISUAL_DIM * BYTES_PER_FLOAT / 1024.0)
VISUAL_REDUCTION_PERCENT = (1.0 - VISUAL_KIB_PER_SAMPLE / FULL_VISUAL_KIB_PER_SAMPLE) * 100.0

RUN_SEEDS = list(range(42, 52, ))

OUTPUT_DIR = (PROJECT_ROOT / "bottlenetpp_split_slake_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON = (OUTPUT_DIR / "bottlenetpp_split_slake_all_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "bottlenetpp_split_slake_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "bottlenetpp_split_slake_summary.csv")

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

def collate_fn(batch):
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(), }
# ============================================================
# KEEP PATCH TOKENS ONLY
# ============================================================
def keep_patch_tokens_only(z):
    if z.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got "
        f"{tuple(z.shape)}")
    if z.size(1) == 196:
        return z
    if z.size(1) == 197:
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 ViT tokens, "
    f"got {z.size(1)}")
# ============================================================
# BOTTLENET++ ENCODER
#
# Paper:
#   convolution
#   batch normalization
#   sigmoid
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
# ============================================================
# RELIABLE CHANNEL
#
# BottleNet++ includes a non-trainable communication channel.
# For this baseline we use an identity channel to isolate
# learned feature compression.
# ============================================================
class IdentityChannel(nn.Module):
    def forward(self, x, ):
        return x
# ============================================================
# BOTTLENET++ DECODER
#
# Paper:
#   deconvolution
#   batch normalization
#   ReLU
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
        self.activation = (nn.ReLU(inplace=False))
    def forward(self, x, ):
        x = self.deconv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class BottleNetPPSplitVQA(nn.Module):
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
    def encode_visual(self, visual_tokens, ):
        # ----------------------------------------------------
        # [B,196,384]
        # ->
        # [B,384,14,14]
        # ----------------------------------------------------
        batch_size = (visual_tokens.size(0))
        x = (visual_tokens.reshape(batch_size, GRID_SIZE, GRID_SIZE, VISUAL_DIM, ).permute(0, 3, 1, 2, ).contiguous())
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
        visual_tokens = (decoded.permute(0, 2, 3, 1, ).contiguous().reshape(batch_size, NUM_PATCH_TOKENS, VISUAL_DIM, ))
        return visual_tokens
    def forward(self, images, questions, ):
        device = (images.device)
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
    # Frozen modules must remain in eval mode.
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
        "yes_accuracy": float(yes_accuracy),
        "no_accuracy": float(no_accuracy),
        "balanced_accuracy": float(balanced_accuracy), }

def run_one_seed(seed, train_dataset, val_dataset, test_dataset, device, ):
    print("\n\n" + "#" * 90)
    print(f"SLAKE BottleNet++ Split "
    f"| SEED {seed}")
    print("#" * 90)
    set_seed(seed)

    train_generator = (torch.Generator())
    train_generator.manual_seed(seed)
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

    model = (BottleNetPPSplitVQA().to(device))
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad]
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(parameter.numel() for parameter in trainable_parameters)
    print(f"Total parameters     : "
    f"{total_parameters:,}")
    print(f"Trainable parameters : "
    f"{trainable_parameter_count:,}")
    print(f"Visual payload       : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print(f"Total payload        : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print(f"Visual reduction     : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")

    criterion = (nn.CrossEntropyLoss())
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))

    checkpoint_path = (OUTPUT_DIR / (f"bottlenetpp_split_slake_"
                                     f"seed{seed}_best.pth"))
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
        print("\n"
        f"Epoch {epoch}/{NUM_EPOCHS}")
        print(f"Train loss : "
        f"{train_metrics['loss']:.4f}")
        print(f"Train acc  : "
        f"{train_metrics['accuracy']:.4f}")
        print(f"Val loss   : "
        f"{val_metrics['loss']:.4f}")
        print(f"Val acc    : "
        f"{val_metrics['accuracy']:.4f}")
        history.append({
            "epoch": int(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]), })
        improved = False

        if (val_metrics["accuracy"] > best_val_accuracy):
            improved = True
        elif (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12
              and
              val_metrics["loss"] < best_val_loss):
            improved = True
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({
                "dataset": "SLAKE",
                "method": ("BottleNet++-style "
                           "activation compression"),
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "model_state_dict": model.state_dict(),
                "bottleneck_channels": int(BOTTLENECK_CHANNELS),
                "compressed_shape": [BOTTLENECK_CHANNELS, 7, 7, ],
                "compressed_values": int(BOTTLENECK_VALUES),
                "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
                "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE), },
                checkpoint_path, )
            print(f"*** Best model updated "
            f"(epoch {best_epoch}) ***")
        else:
            epochs_without_improvement += 1
        print(f"Early stopping: "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            break

    checkpoint = torch.load(checkpoint_path,
        map_location=device, )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, )

    val_metrics = (evaluate(model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device, ))
    test_metrics = (evaluate(model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device, ))
    result = {
        "seed": int(seed),
        "best_epoch": int(checkpoint["best_epoch"]),
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT),
        "checkpoint": str(checkpoint_path),
        "history": history, }
    print("\n" + "=" * 80)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 80)
    print(f"Best epoch             : "
    f"{result['best_epoch']}")
    print(f"Validation Accuracy    : "
    f"{result['val_accuracy']:.4f}")
    print(f"Test Accuracy          : "
    f"{result['test_accuracy']:.4f}")
    print(f"Visual KiB/sample      : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample       : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction       : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("=" * 80)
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
        ("Test Accuracy", summary["test_accuracy_mean"], summary["test_accuracy_std"],),
        ("Visual KiB/sample", summary["visual_kib"], 0.0,),
        ("Total KiB/sample", summary["total_kib"], 0.0,),
        ("Visual Reduction %", summary["visual_reduction_percent"], 0.0,), ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean", "Sample Std", ])
        writer.writerows(rows)

def main():
    print("\n" + "=" * 100)
    print("SLAKE BOTTLENET++-STYLE "
          "SPLIT BASELINE")
    print("=" * 100)
    print(f"Compressed shape     : "
    f"[{BOTTLENECK_CHANNELS},7,7]")
    print(f"Compressed values    : "
    f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample    : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Question KiB/sample  : "
    f"{QUESTION_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample     : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction     : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print(f"Seeds                : "
    f"{RUN_SEEDS}")
    print("=" * 100)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA:", torch.version.cuda, )

    print("\nLoading SLAKE datasets...")
    train_dataset = (SlakeDataset(slake_root=SLAKE_ROOT,
        split="train",
        english_only=True,
        closed_only=True, ))
    val_dataset = (SlakeDataset(slake_root=SLAKE_ROOT,
        split="validate",
        english_only=True,
        closed_only=True, ))
    test_dataset = (SlakeDataset(slake_root=SLAKE_ROOT,
        split="test",
        english_only=True,
        closed_only=True, ))
    print("\nDataset sizes:")
    print(f"Train      : "
    f"{len(train_dataset)}")
    print(f"Validation : "
    f"{len(val_dataset)}")
    print(f"Test       : "
    f"{len(test_dataset)}")

    expected_sizes = {
        "train": 1681,
        "validation": 358,
        "test": 355, }
    actual_sizes = {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset), }
    for split_name in expected_sizes:
        if (actual_sizes[split_name] != expected_sizes[split_name]):
            print(f"WARNING: {split_name} expected "
            f"{expected_sizes[split_name]}, "
            f"found "
            f"{actual_sizes[split_name]}")

    all_results = []
    for run_number, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 100)
        print(f"RUN {run_number}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 100)
        result = (run_one_seed(seed=seed,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            device=device, ))
        all_results.append(result)

        with open(RESULTS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({
                "completed_runs": all_results
            }, f, indent=2, )

    (val_accuracy_mean, val_accuracy_std,) = mean_std([
        result["val_accuracy"]
        for result in all_results
    ])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([
        result["test_accuracy"]
        for result in all_results
    ])
    (test_balanced_accuracy_mean, test_balanced_accuracy_std,) = mean_std([
        result["test_balanced_accuracy"]
        for result in all_results
    ])
    summary = {
        "num_seeds": len(RUN_SEEDS),
        "seeds": RUN_SEEDS,
        "bottleneck_channels": BOTTLENECK_CHANNELS,
        "compressed_shape": [BOTTLENECK_CHANNELS, 7, 7, ],
        "compressed_values": BOTTLENECK_VALUES,
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "test_balanced_accuracy_mean": test_balanced_accuracy_mean,
        "test_balanced_accuracy_std": test_balanced_accuracy_std,
        "visual_kib": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT), }
    final_output = {
        "experiment": ("SLAKE BottleNet++-style "
                       "centralized split baseline"),
        "configuration": {
            "epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "server_hidden_dim": SERVER_HIDDEN_DIM,
            "bottleneck_channels": BOTTLENECK_CHANNELS,
            "compressed_shape": [BOTTLENECK_CHANNELS, 7, 7, ],
            "identity_channel": True,
            "float_bits": 32, },
        "runs": all_results,
        "summary": summary, }
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_summary_csv(summary)
    print("\n\n" + "=" * 100)
    print("FINAL SLAKE BOTTLENET++ "
          "10-SEED RESULTS")
    print("=" * 100)
    print("\nValidation Accuracy:")
    print(f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("\nTest Balanced Accuracy:")
    print(f"{100.0 * test_balanced_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_balanced_accuracy_std:.2f}%")
    print("\nCommunication:")
    print(f"Compressed shape     : "
    f"{BOTTLENECK_CHANNELS} x 7 x 7")
    print(f"Compressed values    : "
    f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample    : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample     : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction     : "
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
    f"{VISUAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Total communication         : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Visual reduction            : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\nSaved:")
    print(RESULTS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print("=" * 100 + "\n")

if __name__ == "__main__":
    main()
