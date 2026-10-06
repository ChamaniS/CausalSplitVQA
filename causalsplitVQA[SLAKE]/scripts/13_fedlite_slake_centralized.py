# ============================================================
# train_fedlite_centralized_SLAKE_10seeds.py
#
# CausalSplit-VQA
# SLAKE CENTRALIZED FEDLITE-STYLE BASELINE
# 10-SEED EXPERIMENT
#
# Seeds:
#   42, 43, ..., 51
#
# For every seed:
#   - Same SLAKE train / validate / test splits
#   - Frozen ViT
#   - Frozen DistilBERT
#   - FedLite-style split-point activation quantization
#   - Trainable ServerVQAModel
#   - 40 maximum epochs
#   - Best checkpoint selected by validation accuracy
#
# Final reporting:
#   - Per-seed validation/test accuracy
#   - Mean +/- SAMPLE std (ddof=1)
#   - Communication statistics
#   - CSV and JSON summaries
#
# IMPORTANT:
#   This is CENTRALIZED split VQA with FedLite-style
#   activation compression.
import sys
import math
import json
import csv
import random
import gc
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

SLAKE_ROOT = (r"C:\Users\csj5\Projects\Data\Slake\SLAKE")
OUTPUT_DIR = (PROJECT_ROOT / "fedlite_centralized_slake_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON_PATH = (OUTPUT_DIR / "fedlite_slake_10seeds_results.json")
RESULTS_CSV_PATH = (OUTPUT_DIR / "fedlite_slake_10seeds_results.csv")
BASE_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_SEED, BASE_SEED + NUM_SEEDS, ))
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
#
# Full ViT representation:
#
#       Z = [196, 384]
#
# Flattened activation:
#
#       d = 196 * 384
#         = 75,264
#
# FedLite notation:
#
# q:
#   Number of subvectors into which each activation is divided.
#
# R:
#   Number of codebook groups.
#
# L:
#   Number of centroids per group.
#
# Starting configuration:
#
#       q = 384
#       R = 1
#       L = 4
#
# ============================================================
FEDLITE_Q = 384
FEDLITE_R = 1
FEDLITE_L = 4
# Number of K-means refinement iterations
# within each mini-batch.
KMEANS_ITERS = 10
# Activations are float32.
FLOAT_BITS = 32
# DistilBERT question representation:
#
# 768 float32
# = 3072 bytes
# = 3 KiB
QUESTION_DIM = 768
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator

def collate(batch):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch])
    return {"image": images, "question": questions, "label": labels, }

@torch.no_grad()
def kmeans(x, num_clusters, num_iters=10, ):
    """
    K-means used by the FedLite-style quantizer.
    Parameters
    ----------
    x:
        Tensor [N, D]
    num_clusters:
        L in FedLite.
    num_iters:
        Number of Lloyd refinement iterations.
    Returns
    -------
    centroids:
        [L, D]
    assignments:
        [N]
    """
    if x.ndim != 2:
        raise ValueError("kmeans expects [N, D], "
        f"but received {tuple(x.shape)}")
    n, _ = x.shape
    effective_clusters = min(int(num_clusters), int(n), )
    # --------------------------------------------------------
    # Random initialization.
    # Because each complete experiment resets the RNG using
    # its own run seed, this also becomes seed-specific.
    # --------------------------------------------------------
    permutation = torch.randperm(n, device=x.device, )
    centroids = (x[permutation[:effective_clusters]].clone())
    # --------------------------------------------------------
    # Lloyd iterations
    # --------------------------------------------------------
    for _ in range(num_iters):
        distances = torch.cdist(x, centroids, p=2, )
        assignments = torch.argmin(distances, dim=1, )
        new_centroids = []
        for cluster_id in range(effective_clusters):
            mask = (assignments == cluster_id)
            if mask.any():
                centroid = (x[mask].mean(dim=0))
            else:
                # Empty cluster:
                # reinitialize with a random point.
                random_index = torch.randint(low=0, high=n, size=(1,), device=x.device, )
                centroid = (x[random_index].squeeze(0))
            new_centroids.append(centroid)
        new_centroids = torch.stack(new_centroids, dim=0, )
        if torch.allclose(centroids, new_centroids, atol=1e-5, rtol=1e-4, ):
            centroids = (new_centroids)
            break
        centroids = (new_centroids)
    distances = torch.cdist(x, centroids, p=2, )
    assignments = torch.argmin(distances, dim=1, )
    return (centroids, assignments,)
# ============================================================
# FEDLITE ACTIVATION QUANTIZER
# ============================================================
class FedLiteQuantizer(nn.Module):
    def __init__(self, q=384, r=1, l=4, kmeans_iters=10, ):
        super().__init__()
        self.q = int(q)
        self.r = int(r)
        self.l = int(l)
        self.kmeans_iters = int(kmeans_iters)
        if (self.q % self.r != 0):
            raise ValueError("q must be divisible by R. "
            f"Received q={self.q}, "
            f"R={self.r}")
    @torch.no_grad()
    def forward(self, visual_tokens, ):
        """
        Input:
            visual_tokens:
                [B, 196, 384]
        Output:
            quantized_tokens:
                [B, 196, 384]
            stats:
                communication information
        """
        if visual_tokens.ndim != 3:
            raise ValueError("Expected visual tokens "
                             "with shape [B, T, D].")
        (batch_size, num_tokens, feature_dim,) = visual_tokens.shape
        original_shape = (visual_tokens.shape)
        # ----------------------------------------------------
        # Flatten each sample
        #
        # [B,196,384]
        #
        # ->
        #
        # [B,75264]
        # ----------------------------------------------------
        flattened = (visual_tokens.reshape(batch_size, -1, ))
        d = (flattened.shape[1])
        if (d % self.q != 0):
            raise ValueError(f"Activation dimension d={d} "
            f"must be divisible by "
            f"q={self.q}.")
        if (self.q % self.r != 0):
            raise ValueError(f"q={self.q} must be "
            f"divisible by R={self.r}.")
        subvector_dim = (d // self.q)
        # ----------------------------------------------------
        # Divide each activation into q subvectors.
        #
        # [B,d]
        #
        # ->
        #
        # [B,q,d/q]
        # ----------------------------------------------------
        subvectors = (flattened.reshape(batch_size, self.q, subvector_dim, ))
        quantized_subvectors = (torch.empty_like(subvectors))
        subvectors_per_group = (self.q // self.r)
        total_centroid_values = 0
        total_codewords = 0
        # ----------------------------------------------------
        # R codebook groups
        # ----------------------------------------------------
        for group_id in range(self.r):
            start = (group_id * subvectors_per_group)
            end = (start + subvectors_per_group)
            group = (subvectors[:, start:end, :])
            # ------------------------------------------------
            # Stack the subvectors in this group:
            #
            # [B,q/R,d/q]
            #
            # ->
            #
            # [B*q/R,d/q]
            # ------------------------------------------------
            group_vectors = (group.reshape(-1, subvector_dim, ))
            # ------------------------------------------------
            # K-means
            # ------------------------------------------------
            (centroids, assignments,) = kmeans(group_vectors, num_clusters=self.l, num_iters=(self.kmeans_iters), )
            # ------------------------------------------------
            # Reconstruct quantized activation
            # ------------------------------------------------
            reconstructed = (centroids[assignments])
            reconstructed = (reconstructed.reshape(batch_size, subvectors_per_group, subvector_dim, ))
            quantized_subvectors[:, start:end, :] = reconstructed
            # ------------------------------------------------
            # Communication accounting
            # ------------------------------------------------
            total_centroid_values += (centroids.numel())
            total_codewords += (assignments.numel())
        # ----------------------------------------------------
        # Restore flattened tensor
        # ----------------------------------------------------
        quantized_flat = (quantized_subvectors.reshape(batch_size, d, ))
        # ----------------------------------------------------
        # Restore visual token geometry
        # ----------------------------------------------------
        quantized_tokens = (quantized_flat.reshape(original_shape))
        # ====================================================
        # COMMUNICATION
        # ====================================================
        # Original batch communication:
        #
        # B * d * 32 bits
        original_visual_bits = (batch_size * d * FLOAT_BITS)
        # ----------------------------------------------------
        # FedLite codebook
        # ----------------------------------------------------
        codebook_bits = (total_centroid_values * FLOAT_BITS)
        # ----------------------------------------------------
        # Number of bits needed for one centroid assignment.
        # ----------------------------------------------------
        bits_per_codeword = max(1, math.ceil(math.log2(self.l)), )
        codeword_bits = (total_codewords * bits_per_codeword)
        compressed_visual_bits = (codebook_bits + codeword_bits)
        compression_ratio = (original_visual_bits / compressed_visual_bits)
        visual_kib_batch = (compressed_visual_bits / 8.0 / 1024.0)
        visual_kib_per_sample = (visual_kib_batch / batch_size)
        full_visual_kib_per_sample = (d * FLOAT_BITS / 8.0 / 1024.0)
        question_kib_per_sample = (QUESTION_DIM * FLOAT_BITS / 8.0 / 1024.0)
        total_kib_per_sample = (visual_kib_per_sample + question_kib_per_sample)
        stats = {
            "batch_size": int(batch_size),
            "d": int(d),
            "q": int(self.q),
            "R": int(self.r),
            "L": int(self.l),
            "subvector_dim": int(subvector_dim),
            "original_visual_bits": int(original_visual_bits),
            "compressed_visual_bits": int(compressed_visual_bits),
            "compression_ratio": float(compression_ratio),
            "full_visual_kib_per_sample": float(full_visual_kib_per_sample),
            "visual_kib_per_sample": float(visual_kib_per_sample),
            "question_kib_per_sample": float(question_kib_per_sample),
            "total_kib_per_sample": float(total_kib_per_sample), }
        return (quantized_tokens, stats,)
# ============================================================
# FEDLITE VQA MODEL
# ============================================================
class FedLiteVQA(nn.Module):
    def __init__(self, fedlite_q=384, fedlite_r=1, fedlite_l=4, ):
        super().__init__()
        # ----------------------------------------------------
        # Frozen ViT
        # ----------------------------------------------------
        self.vision_encoder = (FrozenVisionEncoder(name=("vit_small_patch16_224"), pretrained=True, ))
        # ----------------------------------------------------
        # Frozen DistilBERT
        # ----------------------------------------------------
        self.question_encoder = (FrozenQuestionEncoder(name=("distilbert-base-uncased")))
        # ----------------------------------------------------
        # FedLite split-point quantizer
        # ----------------------------------------------------
        self.quantizer = (FedLiteQuantizer(q=fedlite_q, r=fedlite_r, l=fedlite_l, kmeans_iters=(KMEANS_ITERS), ))
        # ----------------------------------------------------
        # SAME SLAKE server architecture
        # ----------------------------------------------------
        self.vqa_model = (ServerVQAModel(visual_dim=(self.vision_encoder.dim),
            question_dim=(self.question_encoder.dim),
            hidden_dim=384,
            num_classes=2, ))
    def forward(self, images, questions, return_stats=False, ):
        device = (images.device)
        # ====================================================
        # CLIENT SIDE
        # ====================================================
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device, ))
            # ------------------------------------------------
            # FedLite compression at split point
            # ------------------------------------------------
            (quantized_visual_tokens, stats,) = self.quantizer(visual_tokens)
        # ====================================================
        # SERVER
        # ====================================================
        logits = (self.vqa_model(quantized_visual_tokens, question_embedding, ))
        if return_stats:
            return (logits, stats,)
        return logits

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    # --------------------------------------------------------
    # Keep frozen encoders in inference mode.
    # Only the server VQA model is being trained.
    # --------------------------------------------------------
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    compression_sum = 0.0
    visual_kib_sum = 0.0
    total_kib_sum = 0.0
    for batch in dataloader:
        images = (batch["image"].to(device))
        labels = (batch["label"].to(device))
        questions = (batch["question"])
        (logits, stats,) = model(images, questions, return_stats=True, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        current_batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * current_batch_size)
        predictions = (torch.argmax(logits, dim=1, ))
        total_correct += (predictions == labels).sum().item()
        total_samples += (current_batch_size)
        # Weighted by actual number of samples.
        compression_sum += (stats["compression_ratio"] * current_batch_size)
        visual_kib_sum += (stats["visual_kib_per_sample"] * current_batch_size)
        total_kib_sum += (stats["total_kib_per_sample"] * current_batch_size)
    epoch_loss = (total_loss / total_samples)
    epoch_accuracy = (total_correct / total_samples)
    mean_compression = (compression_sum / total_samples)
    mean_visual_kib = (visual_kib_sum / total_samples)
    mean_total_kib = (total_kib_sum / total_samples)
    return (epoch_loss, epoch_accuracy, mean_compression, mean_visual_kib, mean_total_kib,)

@torch.no_grad()
def evaluate(model, dataloader, criterion, device, ):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    compression_sum = 0.0
    visual_kib_sum = 0.0
    total_kib_sum = 0.0
    for batch in dataloader:
        images = (batch["image"].to(device))
        labels = (batch["label"].to(device))
        questions = (batch["question"])
        (logits, stats,) = model(images, questions, return_stats=True, )
        loss = criterion(logits, labels, )
        current_batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * current_batch_size)
        predictions = (torch.argmax(logits, dim=1, ))
        total_correct += (predictions == labels).sum().item()
        total_samples += (current_batch_size)
        compression_sum += (stats["compression_ratio"] * current_batch_size)
        visual_kib_sum += (stats["visual_kib_per_sample"] * current_batch_size)
        total_kib_sum += (stats["total_kib_per_sample"] * current_batch_size)
    loss = (total_loss / total_samples)
    accuracy = (total_correct / total_samples)
    mean_compression = (compression_sum / total_samples)
    mean_visual_kib = (visual_kib_sum / total_samples)
    mean_total_kib = (total_kib_sum / total_samples)
    return (loss, accuracy, mean_compression, mean_visual_kib, mean_total_kib,)

def build_datasets():
    print("\nLoading SLAKE datasets...")
    train_dataset = (SlakeDataset(slake_root=SLAKE_ROOT, split="train", english_only=True, closed_only=True, ))
    val_dataset = (SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True, ))
    test_dataset = (SlakeDataset(slake_root=SLAKE_ROOT, split="test", english_only=True, closed_only=True, ))
    print("Train samples      :", len(train_dataset), )
    print("Validation samples :", len(val_dataset), )
    print("Test samples       :", len(test_dataset), )
    return (train_dataset, val_dataset, test_dataset,)

def build_loaders(train_dataset, val_dataset, test_dataset, seed, ):
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate, drop_last=True, generator=make_generator(seed), )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, drop_last=False, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, drop_last=False, )
    return (train_loader, val_loader, test_loader,)

def print_configuration():
    d = (196 * 384)
    if (d % FEDLITE_Q != 0):
        raise ValueError(f"d={d} is not divisible "
        f"by q={FEDLITE_Q}")
    if (FEDLITE_Q % FEDLITE_R != 0):
        raise ValueError(f"q={FEDLITE_Q} "
        f"is not divisible by "
        f"R={FEDLITE_R}")
    subvector_dim = (d // FEDLITE_Q)
    print("\n" + "=" * 75)
    print("SLAKE CENTRALIZED FEDLITE "
          "10-SEED CONFIGURATION")
    print("=" * 75)
    print(f"Seeds                     : "
    f"{RUN_SEEDS}")
    print(f"Number of runs            : "
    f"{NUM_SEEDS}")
    print(f"Maximum epochs / run      : "
    f"{NUM_EPOCHS}")
    print(f"Batch size                : "
    f"{BATCH_SIZE}")
    print(f"Learning rate             : "
    f"{LEARNING_RATE}")
    print(f"Weight decay              : "
    f"{WEIGHT_DECAY}")
    print(f"Original Z                : "
    f"196 x 384")
    print(f"Flattened dimension       : "
    f"{d}")
    print(f"FedLite q                 : "
    f"{FEDLITE_Q}")
    print(f"FedLite R                 : "
    f"{FEDLITE_R}")
    print(f"FedLite L                 : "
    f"{FEDLITE_L}")
    print(f"Subvector dimension       : "
    f"{subvector_dim}")
    print(f"K-means iterations        : "
    f"{KMEANS_ITERS}")
    print("=" * 75 + "\n")

def run_one_seed(seed, train_dataset, val_dataset, test_dataset, device, ):
    print("\n" + "#" * 85)
    print(f"RUNNING SEED {seed}")
    print("#" * 85 + "\n")
    set_seed(seed)
    (train_loader, val_loader, test_loader,) = build_loaders(train_dataset, val_dataset, test_dataset, seed, )
    model = (FedLiteVQA(fedlite_q=FEDLITE_Q, fedlite_r=FEDLITE_R, fedlite_l=FEDLITE_L, ).to(device))
    for parameter in (model.vision_encoder.parameters()):
        parameter.requires_grad = False
    for parameter in (model.question_encoder.parameters()):
        parameter.requires_grad = False
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if seed == RUN_SEEDS[0]:
        total_params = sum(parameter.numel() for parameter in model.parameters())
        trainable_params = sum(parameter.numel() for parameter in trainable_parameters)
        print(f"Total parameters     : "
        f"{total_params:,}")
        print(f"Trainable parameters : "
        f"{trainable_params:,}")
    criterion = (nn.CrossEntropyLoss())
    optimizer = (torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, ))
    checkpoint_path = (OUTPUT_DIR / (f"fedlite_slake_"
                                     f"q{FEDLITE_Q}_"
                                     f"R{FEDLITE_R}_"
                                     f"L{FEDLITE_L}_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = -1.0
    best_epoch = -1
    print(f"\nStarting training for "
    f"seed {seed}...\n")

    for epoch in range(1, NUM_EPOCHS + 1, ):
        (train_loss, train_acc, train_compression, train_visual_kib, train_total_kib,) = train_one_epoch(model,
            train_loader, optimizer, criterion, device, )
        (val_loss, val_acc, val_compression, val_visual_kib, val_total_kib,) = evaluate(model, val_loader, criterion,
            device, )
        print(f"[Seed {seed}] "
        f"Epoch "
        f"{epoch:02d}/"
        f"{NUM_EPOCHS}")
        print(f"  Train loss       : "
        f"{train_loss:.4f}")
        print(f"  Train acc        : "
        f"{train_acc:.4f}")
        print(f"  Val loss         : "
        f"{val_loss:.4f}")
        print(f"  Val acc          : "
        f"{val_acc:.4f}")
        print(f"  Compression      : "
        f"{val_compression:.2f}x")
        print(f"  Visual KiB/sample: "
        f"{val_visual_kib:.4f}")
        print(f"  Total KiB/sample : "
        f"{val_total_kib:.4f}")
        print("-" * 55)
        if (val_acc > best_val_accuracy):
            best_val_accuracy = float(val_acc)
            best_epoch = int(epoch)
            checkpoint = {
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "model_state_dict": model.state_dict(),
                "best_val_accuracy": float(best_val_accuracy),
                "fedlite_q": int(FEDLITE_Q),
                "fedlite_r": int(FEDLITE_R),
                "fedlite_l": int(FEDLITE_L),
                "batch_size": int(BATCH_SIZE),
                "num_epochs": int(NUM_EPOCHS),
                "learning_rate": float(LEARNING_RATE),
                "weight_decay": float(WEIGHT_DECAY), }
            torch.save(checkpoint, checkpoint_path, )
            print(f"  Best model saved "
            f"for seed {seed}!")

    print(f"\nLoading best model "
    f"for seed {seed}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, )
    model.load_state_dict(checkpoint["model_state_dict"])
    (test_loss, test_accuracy, test_compression, test_visual_kib, test_total_kib,) = evaluate(model, test_loader,
        criterion, device, )
    visual_reduction = (1.0 - test_visual_kib / 294.0) * 100.0
    result = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_val_accuracy),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "compression_ratio": float(test_compression),
        "visual_kib_per_sample": float(test_visual_kib),
        "total_kib_per_sample": float(test_total_kib),
        "visual_reduction_percent": float(visual_reduction),
        "checkpoint": str(checkpoint_path), }
    print("\n" + "=" * 65)
    print(f"SEED {seed} RESULT")
    print("=" * 65)
    print(f"Best epoch        : "
    f"{best_epoch}")
    print(f"Best Val Acc      : "
    f"{best_val_accuracy:.4f}")
    print(f"Test Acc          : "
    f"{test_accuracy:.4f}")
    print(f"Test Loss         : "
    f"{test_loss:.4f}")
    print(f"Compression       : "
    f"{test_compression:.2f}x")
    print(f"Visual KiB/sample : "
    f"{test_visual_kib:.4f}")
    print(f"Total KiB/sample  : "
    f"{test_total_kib:.4f}")
    print(f"Visual reduction  : "
    f"{visual_reduction:.2f}%")
    print("=" * 65)
    del optimizer
    del model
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

def save_csv(results, summary, ):
    fieldnames = [
        "seed",
        "best_epoch",
        "best_val_accuracy",
        "test_loss",
        "test_accuracy",
        "compression_ratio",
        "visual_kib_per_sample",
        "total_kib_per_sample",
        "visual_reduction_percent",
        "checkpoint", ]
    with open(RESULTS_CSV_PATH, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, )
        writer.writeheader()
        for result in results:
            writer.writerow(result)
        # Add blank row.
        writer.writerow({})
        writer.writerow({"seed": "MEAN",
            "best_epoch": summary["best_epoch_mean"],
            "best_val_accuracy": summary["val_accuracy_mean"],
            "test_loss": summary["test_loss_mean"],
            "test_accuracy": summary["test_accuracy_mean"],
            "compression_ratio": summary["compression_ratio_mean"],
            "visual_kib_per_sample": summary["visual_kib_mean"],
            "total_kib_per_sample": summary["total_kib_mean"],
            "visual_reduction_percent": summary["visual_reduction_mean"], })
        writer.writerow({"seed": "STD",
            "best_epoch": summary["best_epoch_std"],
            "best_val_accuracy": summary["val_accuracy_std"],
            "test_loss": summary["test_loss_std"],
            "test_accuracy": summary["test_accuracy_std"],
            "compression_ratio": summary["compression_ratio_std"],
            "visual_kib_per_sample": summary["visual_kib_std"],
            "total_kib_per_sample": summary["total_kib_std"],
            "visual_reduction_percent": summary["visual_reduction_std"], })

def main():
    print_configuration()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    (train_dataset, val_dataset, test_dataset,) = build_datasets()
    all_results = []
    for run_index, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 85)
        print(f"RUN "
        f"{run_index}/"
        f"{NUM_SEEDS} "
        f"| SEED = {seed}")
        print("=" * 85)
        result = run_one_seed(seed=seed,
            train_dataset=(train_dataset),
            val_dataset=(val_dataset),
            test_dataset=(test_dataset),
            device=device, )
        all_results.append(result)
        with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results}, f, indent=2, )

    (val_accuracy_mean, val_accuracy_std,) = mean_std([r["best_val_accuracy"] for r in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([r["test_accuracy"] for r in all_results])
    (test_loss_mean, test_loss_std,) = mean_std([r["test_loss"] for r in all_results])
    (best_epoch_mean, best_epoch_std,) = mean_std([r["best_epoch"] for r in all_results])
    (compression_ratio_mean, compression_ratio_std,) = mean_std([r["compression_ratio"] for r in all_results])
    (visual_kib_mean, visual_kib_std,) = mean_std([r["visual_kib_per_sample"] for r in all_results])
    (total_kib_mean, total_kib_std,) = mean_std([r["total_kib_per_sample"] for r in all_results])
    (visual_reduction_mean, visual_reduction_std,) = mean_std([r["visual_reduction_percent"] for r in all_results])

    summary = {
        "num_seeds": int(NUM_SEEDS),
        "seeds": [int(x) for x in RUN_SEEDS],
        "fedlite_q": int(FEDLITE_Q),
        "fedlite_R": int(FEDLITE_R),
        "fedlite_L": int(FEDLITE_L),
        "num_epochs": int(NUM_EPOCHS),
        "batch_size": int(BATCH_SIZE),
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "test_loss_mean": test_loss_mean,
        "test_loss_std": test_loss_std,
        "best_epoch_mean": best_epoch_mean,
        "best_epoch_std": best_epoch_std,
        "compression_ratio_mean": compression_ratio_mean,
        "compression_ratio_std": compression_ratio_std,
        "visual_kib_mean": visual_kib_mean,
        "visual_kib_std": visual_kib_std,
        "total_kib_mean": total_kib_mean,
        "total_kib_std": total_kib_std,
        "visual_reduction_mean": visual_reduction_mean,
        "visual_reduction_std": visual_reduction_std, }

    final_output = {
        "experiment": ("SLAKE centralized "
                       "FedLite-style "
                       "10-seed experiment"),
        "configuration": {
            "fedlite_q": int(FEDLITE_Q),
            "fedlite_R": int(FEDLITE_R),
            "fedlite_L": int(FEDLITE_L),
            "kmeans_iters": int(KMEANS_ITERS),
            "batch_size": int(BATCH_SIZE),
            "num_epochs": int(NUM_EPOCHS),
            "learning_rate": float(LEARNING_RATE),
            "weight_decay": float(WEIGHT_DECAY), },
        "runs": all_results,
        "summary": summary, }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_csv(all_results, summary, )
    print("\n\n" + "=" * 95)
    print("SLAKE FEDLITE CENTRALIZED "
          "10-SEED RESULTS")
    print("=" * 95)
    print(f"{'Seed':<8}"
    f"{'Best Epoch':<14}"
    f"{'Val Acc':<14}"
    f"{'Test Acc':<14}"
    f"{'Visual KiB':<15}"
    f"{'Total KiB':<15}")
    print("-" * 95)
    for result in all_results:
        print(f"{result['seed']:<8}"
        f"{result['best_epoch']:<14}"
        f"{result['best_val_accuracy']:<14.4f}"
        f"{result['test_accuracy']:<14.4f}"
        f"{result['visual_kib_per_sample']:<15.4f}"
        f"{result['total_kib_per_sample']:<15.4f}")
    print("-" * 95)
    print("\nFINAL MEAN +/- SAMPLE STD")
    print(f"Validation Accuracy : "
    f"{val_accuracy_mean:.4f} "
    f"+/- "
    f"{val_accuracy_std:.4f}")
    print(f"Test Accuracy       : "
    f"{test_accuracy_mean:.4f} "
    f"+/- "
    f"{test_accuracy_std:.4f}")
    print(f"Test Loss           : "
    f"{test_loss_mean:.4f} "
    f"+/- "
    f"{test_loss_std:.4f}")
    print(f"Best Epoch          : "
    f"{best_epoch_mean:.2f} "
    f"+/- "
    f"{best_epoch_std:.2f}")
    print(f"Compression Ratio   : "
    f"{compression_ratio_mean:.2f}x "
    f"+/- "
    f"{compression_ratio_std:.2f}")
    print(f"Visual KiB/sample   : "
    f"{visual_kib_mean:.4f} "
    f"+/- "
    f"{visual_kib_std:.4f}")
    print(f"Total KiB/sample    : "
    f"{total_kib_mean:.4f} "
    f"+/- "
    f"{total_kib_std:.4f}")
    print(f"Visual Reduction    : "
    f"{visual_reduction_mean:.2f}% "
    f"+/- "
    f"{visual_reduction_std:.2f}")
    print("\nPAPER-READY RESULTS")
    print("Validation Accuracy : "
    f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("Test Accuracy       : "
    f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("\nConfiguration:")
    print(f"q={FEDLITE_Q}, "
    f"R={FEDLITE_R}, "
    f"L={FEDLITE_L}")
    print("\nSaved JSON:")
    print(RESULTS_JSON_PATH)
    print("\nSaved CSV:")
    print(RESULTS_CSV_PATH)
    print("=" * 95 + "\n")

if __name__ == "__main__":
    main()
