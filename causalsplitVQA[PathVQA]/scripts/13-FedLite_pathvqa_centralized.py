# ============================================================
# train_fedlite_centralized_pathvqa_10seeds.py
#
# CausalSplit-VQA - PathVQA
# CENTRALIZED FEDLITE-STYLE ACTIVATION COMPRESSION
# 10-SEED EXPERIMENT
#
# Seeds:
#   42, 43, ..., 51
#
# Dataset:
#   - Official PathVQA train / validation / test splits
#   - Binary YES / NO subset only
#
# Architecture:
#
#   Image
#     |
#     v
#   Frozen ViT
#     |
#     v
#   Full Z [B, 196, 384]
#     |
#     v
#   FedLite-style activation quantization
#     |
#     v
#   Reconstructed quantized Z [B, 196, 384]
#     |
#     |------------------------------\
#                                     \
#   Question -> Frozen DistilBERT ------> Server VQA -> Yes/No
#
# IMPORTANT:
#   This is a CENTRALIZED split-learning-style baseline.
#   It is NOT SplitFed.
#
# FedLite parameters:
#   q = number of activation subvectors
#   R = number of codebook groups
#   L = number of centroids per group
#
# Starting operating point:
#   q = 384
#   R = 1
#   L = 4
#
# Outputs:
#   - one checkpoint per seed
#   - JSON results
#   - CSV results
#   - mean +/- sample std (ddof=1)
#   - visual KiB/sample
#   - total KiB/sample
#   - compression ratio
#
import sys
import math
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

PATHVQA_ROOT = (r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")

BASE_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_SEED, BASE_SEED + NUM_SEEDS, ))
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
NUM_WORKERS = 0
SERVER_HIDDEN_DIM = 384

#
# Original visual representation:
#
#       Z = [196, 384]
#
# Flattened:
#
#       d = 196 * 384
#         = 75,264
#
# q must divide d.
FEDLITE_Q = 384
FEDLITE_R = 1
FEDLITE_L = 4
KMEANS_ITERS = 10
# float32
BITS_PER_FLOAT = 32
BYTES_PER_FLOAT = 4
# Question embedding:
#
# 768 float32
# = 3 KiB
QUESTION_DIM = 768
OUTPUT_DIR = (PROJECT_ROOT / "fedlite_centralized_pathvqa_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON_PATH = (OUTPUT_DIR / (f"fedlite_pathvqa_"
                                   f"q{FEDLITE_Q}_"
                                   f"R{FEDLITE_R}_"
                                   f"L{FEDLITE_L}_"
                                   f"10seeds_results.json"))
RESULTS_CSV_PATH = (OUTPUT_DIR / (f"fedlite_pathvqa_"
                                  f"q{FEDLITE_Q}_"
                                  f"R{FEDLITE_R}_"
                                  f"L{FEDLITE_L}_"
                                  f"10seeds_results.csv"))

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

IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((224, 224,)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
        std=[0.229, 0.224, 0.225, ], ), ])

class PathVQADataset(Dataset):
    """
    PathVQA binary Yes/No subset.
    Uses the official PathVQA splits.
    Labels:
        NO  -> 0
        YES -> 1
    """
    def __init__(self, pathvqa_root, split, transform=None, ):
        super().__init__()
        self.pathvqa_root = (pathvqa_root)
        self.split = (split)
        self.transform = (transform)
        print(f"\nLoading PathVQA split: "
        f"{split}")
        dataset_dict = (load_from_disk(pathvqa_root))
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
            f"Available splits: "
            f"{list(dataset_dict.keys())}")
        full_dataset = (dataset_dict[split])
        print(f"Original {split} QA pairs: "
        f"{len(full_dataset):,}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for idx in range(len(full_dataset)):
            answer = (full_dataset[idx]["answer"])
            answer = (self.normalize_answer(answer))
            if answer == "yes":
                self.indices.append(idx)
                self.labels.append(1)
                yes_count += 1
            elif answer == "no":
                self.indices.append(idx)
                self.labels.append(0)
                no_count += 1
        self.dataset = (full_dataset)
        print(f"Yes/No {split} QA pairs: "
        f"{len(self.indices):,}")
        print(f"  YES: "
        f"{yes_count:,}")
        print(f"  NO : "
        f"{no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError("No Yes/No samples found "
            f"in split '{split}'.")
    @staticmethod
    def normalize_answer(answer, ):
        if answer is None:
            return None
        answer = str(answer)
        answer = (answer.strip().lower())
        answer = (answer.strip(" .,!?:;\"'"))
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        original_index = (self.indices[index])
        sample = (self.dataset[original_index])
        image = (sample["image"])
        image = (image.convert("RGB"))
        if (self.transform is not None):
            image = (self.transform(image))
        question = str(sample["question"]).strip()
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {
            "image": image,
            "question": question,
            "label": label,
            "original_index": original_index, }
# ============================================================
# COLLATE
# ============================================================
def collate(batch, ):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch])
    original_indices = [sample["original_index"] for sample in batch]
    return {
        "image": images,
        "question": questions,
        "label": labels,
        "original_index": original_indices, }
# ============================================================
# DETERMINISTIC K-MEANS
# ============================================================
#
# Deterministic initialization is used so validation/test
# results do not change simply because of random K-means
# initialization.
#
# ============================================================
@torch.no_grad()
def kmeans(x, num_clusters, num_iters=10, ):
    if x.ndim != 2:
        raise ValueError("kmeans expects [N,D], "
        f"received {tuple(x.shape)}")
    n = (x.shape[0])
    if n <= 0:
        raise RuntimeError("Cannot cluster "
                           "an empty tensor.")
    effective_clusters = min(int(num_clusters),
        int(n), )
    # --------------------------------------------------------
    # Deterministic initialization
    # --------------------------------------------------------
    if effective_clusters == 1:
        init_indices = (torch.zeros(1, dtype=torch.long, device=x.device, ))
    else:
        init_indices = (torch.linspace(0, n - 1,
            steps=effective_clusters,
            device=x.device, ).round().long())
    centroids = (x[init_indices].clone())

    for _ in range(num_iters):
        distances = (torch.cdist(x, centroids, p=2, ))
        assignments = (distances.argmin(dim=1))
        new_centroids = (centroids.clone())
        for cluster_id in range(effective_clusters):
            mask = (assignments == cluster_id)
            if mask.any():
                new_centroids[cluster_id] = (x[mask].mean(dim=0))
        if torch.allclose(centroids, new_centroids,
                atol=1e-5,
                rtol=1e-4, ):
            centroids = (new_centroids)
            break
        centroids = (new_centroids)
    distances = (torch.cdist(x, centroids, p=2, ))
    assignments = (distances.argmin(dim=1))
    return (centroids, assignments,)

class FedLiteQuantizer(nn.Module):
    def __init__(self, q, r, l, kmeans_iters, ):
        super().__init__()
        self.q = int(q)
        self.r = int(r)
        self.l = int(l)
        self.kmeans_iters = int(kmeans_iters)
        if (self.q % self.r != 0):
            raise ValueError("q must be divisible "
                             "by R. "
            f"q={self.q}, "
            f"R={self.r}")
    @torch.no_grad()
    def forward(self, visual_tokens, ):
        """
        Input:
            [B,196,384]
        FedLite-style compression:
            flatten
                ->
            divide into q subvectors
                ->
            R codebook groups
                ->
            L-centroid K-means
                ->
            codebook + codeword indices
                ->
            reconstructed quantized activation
        """
        if (visual_tokens.ndim != 3):
            raise ValueError("Expected "
                             "[B,T,D] visual tokens.")
        (batch_size, num_tokens, feature_dim,) = (visual_tokens.shape)
        original_shape = (visual_tokens.shape)
        # ----------------------------------------------------
        # Flatten:
        #
        # [B,196,384]
        # ->
        # [B,75264]
        # ----------------------------------------------------
        flat = (visual_tokens.reshape(batch_size, -1, ))
        d = (flat.shape[1])
        if (d % self.q != 0):
            raise ValueError(f"d={d} must be divisible "
            f"by q={self.q}")
        subvector_dim = (d // self.q)
        # ----------------------------------------------------
        # Divide into q subvectors.
        #
        # [B,d]
        # ->
        # [B,q,d/q]
        # ----------------------------------------------------
        subvectors = (flat.reshape(batch_size, self.q, subvector_dim, ))
        quantized_subvectors = (torch.empty_like(subvectors))
        subvectors_per_group = (self.q // self.r)
        total_centroid_values = 0
        total_codewords = 0
        # ----------------------------------------------------
        # R groups
        # ----------------------------------------------------
        for group_id in range(self.r):
            start = (group_id * subvectors_per_group)
            end = (start + subvectors_per_group)
            group = (subvectors[:, start:end, :])
            group_vectors = (group.reshape(-1, subvector_dim, ))
            (centroids, assignments,) = kmeans(group_vectors,
                num_clusters=self.l,
                num_iters=self.kmeans_iters, )
            reconstructed = (centroids[assignments])
            reconstructed = (reconstructed.reshape(batch_size, subvectors_per_group, subvector_dim, ))
            quantized_subvectors[:, start:end, :] = reconstructed
            total_centroid_values += (centroids.numel())
            total_codewords += (assignments.numel())

        quantized_flat = (quantized_subvectors.reshape(batch_size, d, ))
        quantized_tokens = (quantized_flat.reshape(original_shape))

        original_visual_bits = (batch_size * d * BITS_PER_FLOAT)
        # Codebook consists of float32 centroids.
        codebook_bits = (total_centroid_values * BITS_PER_FLOAT)
        # Cluster assignments.
        bits_per_codeword = max(1,
            int(math.ceil(math.log2(max(self.l, 2, )))), )
        codeword_bits = (total_codewords * bits_per_codeword)
        compressed_visual_bits = (codebook_bits + codeword_bits)
        compression_ratio = (float(original_visual_bits) / float(compressed_visual_bits))
        full_visual_kib_per_sample = (d * BYTES_PER_FLOAT / 1024.0)
        visual_kib_batch = (compressed_visual_bits / 8.0 / 1024.0)
        visual_kib_per_sample = (visual_kib_batch / batch_size)
        question_kib_per_sample = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
        total_kib_per_sample = (visual_kib_per_sample + question_kib_per_sample)
        visual_reduction_percent = (1.0 - (visual_kib_per_sample / full_visual_kib_per_sample)) * 100.0
        quantization_mse = (torch.mean((visual_tokens - quantized_tokens) ** 2).item())
        stats = {
            "batch_size": int(batch_size),
            "num_tokens": int(num_tokens),
            "feature_dim": int(feature_dim),
            "flat_dim": int(d),
            "q": int(self.q),
            "R": int(self.r),
            "L": int(self.l),
            "subvector_dim": int(subvector_dim),
            "bits_per_codeword": int(bits_per_codeword),
            "codebook_bits": int(codebook_bits),
            "codeword_bits": int(codeword_bits),
            "original_visual_bits": int(original_visual_bits),
            "compressed_visual_bits": int(compressed_visual_bits),
            "compression_ratio": float(compression_ratio),
            "full_visual_kib_per_sample": float(full_visual_kib_per_sample),
            "visual_kib_per_sample": float(visual_kib_per_sample),
            "question_kib_per_sample": float(question_kib_per_sample),
            "total_kib_per_sample": float(total_kib_per_sample),
            "visual_reduction_percent": float(visual_reduction_percent),
            "quantization_mse": float(quantization_mse), }
        return (quantized_tokens, stats,)

class FedLiteVQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased"))

        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False

        self.fedlite_quantizer = (
            FedLiteQuantizer(q=FEDLITE_Q, r=FEDLITE_R, l=FEDLITE_L, kmeans_iters=(KMEANS_ITERS), ))
        self.vqa_model = (ServerVQAModel(visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=2, ))
    def forward(self, images, questions, return_stats=False, ):
        device = (images.device)
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device, ))
            (quantized_visual_tokens, communication_stats,) = (self.fedlite_quantizer(visual_tokens))
        logits = (self.vqa_model(quantized_visual_tokens, question_embedding, ))
        if return_stats:
            return (logits, communication_stats,)
        return logits

class CommunicationMeter:
    def __init__(self):
        self.samples = 0
        self.visual_kib_sum = 0.0
        self.total_kib_sum = 0.0
        self.compression_sum = 0.0
        self.quantization_mse_sum = 0.0
    def update(self, stats, ):
        batch_size = int(stats["batch_size"])
        self.samples += (batch_size)
        self.visual_kib_sum += (stats["visual_kib_per_sample"] * batch_size)
        self.total_kib_sum += (stats["total_kib_per_sample"] * batch_size)
        self.compression_sum += (stats["compression_ratio"] * batch_size)
        self.quantization_mse_sum += (stats["quantization_mse"] * batch_size)
    def averages(self):
        denominator = max(self.samples, 1, )
        visual_kib = (self.visual_kib_sum / denominator)
        total_kib = (self.total_kib_sum / denominator)
        compression_ratio = (self.compression_sum / denominator)
        quantization_mse = (self.quantization_mse_sum / denominator)
        visual_reduction = (1.0 - visual_kib / 294.0) * 100.0
        return {
            "visual_kib_per_sample": float(visual_kib),
            "total_kib_per_sample": float(total_kib),
            "compression_ratio": float(compression_ratio),
            "visual_reduction_percent": float(visual_reduction),
            "quantization_mse": float(quantization_mse), }

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    # Frozen encoders remain in evaluation mode.
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    communication_meter = (CommunicationMeter())
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, communication_stats,) = model(images, questions, return_stats=True, )
        loss = (criterion(logits, labels, ))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        predictions = (torch.argmax(logits, dim=1, ))
        total_correct += ((predictions == labels).sum().item())
        total_samples += (batch_size)
        communication_meter.update(communication_stats)
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "communication": communication_meter.averages(), }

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
    communication_meter = (CommunicationMeter())
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, communication_stats,) = model(images, questions, return_stats=True, )
        loss = (criterion(logits, labels, ))
        predictions = (torch.argmax(logits, dim=1, ))
        batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_correct += ((predictions == labels).sum().item())
        total_samples += (batch_size)
        yes_mask = (labels == 1)
        no_mask = (labels == 0)
        yes_total += (yes_mask.sum().item())
        no_total += (no_mask.sum().item())
        yes_correct += ((predictions[yes_mask] == labels[yes_mask]).sum().item())
        no_correct += ((predictions[no_mask] == labels[no_mask]).sum().item())
        communication_meter.update(communication_stats)
    average_loss = (total_loss / max(total_samples, 1, ))
    accuracy = (total_correct / max(total_samples, 1, ))
    yes_accuracy = (yes_correct / yes_total
    if yes_total > 0
    else 0.0)
    no_accuracy = (no_correct / no_total
    if no_total > 0
    else 0.0)
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "yes_accuracy": float(yes_accuracy),
        "no_accuracy": float(no_accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "communication": communication_meter.averages(), }

def build_datasets():
    print("\nLoading PathVQA datasets...")
    train_dataset = (PathVQADataset(pathvqa_root=PATHVQA_ROOT,
        split="train",
        transform=IMAGE_TRANSFORM, ))
    val_dataset = (PathVQADataset(pathvqa_root=PATHVQA_ROOT,
        split="validation",
        transform=IMAGE_TRANSFORM, ))
    test_dataset = (PathVQADataset(pathvqa_root=PATHVQA_ROOT,
        split="test",
        transform=IMAGE_TRANSFORM, ))
    print("\n" + "=" * 70)
    print("FINAL YES/NO PATHVQA DATASET SIZES")
    print("=" * 70)
    print(f"Train      : "
    f"{len(train_dataset):,}")
    print(f"Validation : "
    f"{len(val_dataset):,}")
    print(f"Test       : "
    f"{len(test_dataset):,}")
    return (train_dataset, val_dataset, test_dataset,)

def build_loaders(train_dataset, val_dataset, test_dataset, seed, ):
    train_loader = (DataLoader(train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=False,
        generator=make_generator(seed), ))
    val_loader = (DataLoader(val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=False, ))
    test_loader = (DataLoader(test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=False, ))
    return (train_loader, val_loader, test_loader,)

def run_one_seed(seed, train_dataset, val_dataset, test_dataset, device, ):
    print("\n\n" + "#" * 90)
    print(f"RUNNING PATHVQA "
    f"SEED {seed}")
    print("#" * 90)
    set_seed(seed)
    (train_loader, val_loader, test_loader,) = build_loaders(train_dataset, val_dataset, test_dataset, seed, )
    model = (FedLiteVQA().to(device))
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in trainable_parameters)
    if seed == RUN_SEEDS[0]:
        print(f"Total parameters     : "
        f"{total_params:,}")
        print(f"Trainable parameters : "
        f"{trainable_params:,}")
        print(f"Frozen parameters    : "
        f"{total_params - trainable_params:,}")

    criterion = (nn.CrossEntropyLoss())
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
    checkpoint_path = (OUTPUT_DIR / (f"fedlite_pathvqa_"
                                     f"q{FEDLITE_Q}_"
                                     f"R{FEDLITE_R}_"
                                     f"L{FEDLITE_L}_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = (-1.0)
    best_epoch = (-1)
    epochs_without_improvement = (0)

    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = (train_one_epoch(model, train_loader, optimizer, criterion, device, ))
        val_metrics = (evaluate(model, val_loader, criterion, device, ))
        print(f"\n[Seed {seed}] "
        f"Epoch "
        f"{epoch}/"
        f"{NUM_EPOCHS}")
        print(f"  Train loss          : "
        f"{train_metrics['loss']:.4f}")
        print(f"  Train accuracy      : "
        f"{train_metrics['accuracy']:.4f}")
        print(f"  Val loss            : "
        f"{val_metrics['loss']:.4f}")
        print(f"  Val accuracy        : "
        f"{val_metrics['accuracy']:.4f}")
        print(f"  Val YES accuracy    : "
        f"{val_metrics['yes_accuracy']:.4f}")
        print(f"  Val NO accuracy     : "
        f"{val_metrics['no_accuracy']:.4f}")
        print(f"  Val balanced acc    : "
        f"{val_metrics['balanced_accuracy']:.4f}")
        val_comm = (val_metrics["communication"])
        print(f"  Visual KiB/sample   : "
        f"{val_comm['visual_kib_per_sample']:.4f}")
        print(f"  Total KiB/sample    : "
        f"{val_comm['total_kib_per_sample']:.4f}")
        print(f"  Compression ratio   : "
        f"{val_comm['compression_ratio']:.2f}x")
        print(f"  Visual reduction    : "
        f"{val_comm['visual_reduction_percent']:.2f}%")
        print(f"  Quantization MSE    : "
        f"{val_comm['quantization_mse']:.6f}")

        if (val_metrics["accuracy"] > best_val_accuracy):
            best_val_accuracy = (float(val_metrics["accuracy"]))
            best_epoch = (int(epoch))
            epochs_without_improvement = (0)
            torch.save({
                "dataset": "PathVQA",
                "task": "binary_yes_no",
                "method": "FedLite-style",
                "setting": "centralized_split",
                "training_seed": int(seed),
                "epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "fedlite_q": int(FEDLITE_Q),
                "fedlite_R": int(FEDLITE_R),
                "fedlite_L": int(FEDLITE_L),
                "kmeans_iters": int(KMEANS_ITERS),
                "batch_size": int(BATCH_SIZE),
                "maximum_epochs": int(NUM_EPOCHS),
                "learning_rate": float(LEARNING_RATE),
                "weight_decay": float(WEIGHT_DECAY),
                "label_mapping": {
                    "no": 0,
                    "yes": 1, },
                "model_config": {
                    "vision_encoder": "vit_small_patch16_224",
                    "question_encoder": "distilbert-base-uncased",
                    "hidden_dim": int(SERVER_HIDDEN_DIM),
                    "num_classes": 2, }, },
                checkpoint_path, )
            print("  Best model saved!")
        else:
            epochs_without_improvement += (1)
        print(f"  Best val acc       : "
        f"{best_val_accuracy:.4f} "
        f"(epoch {best_epoch})")
        print(f"  Early stop counter : "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")

        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            break

    checkpoint = (torch.load(checkpoint_path, map_location=device, ))
    model.load_state_dict(checkpoint["model_state_dict"])

    final_val_metrics = (evaluate(model, val_loader, criterion, device, ))
    test_metrics = (evaluate(model, test_loader, criterion, device, ))
    test_comm = (test_metrics["communication"])
    result = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(final_val_metrics["accuracy"]),
        "val_balanced_accuracy": float(final_val_metrics["balanced_accuracy"]),
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "test_yes_accuracy": float(test_metrics["yes_accuracy"]),
        "test_no_accuracy": float(test_metrics["no_accuracy"]),
        "visual_kib_per_sample": float(test_comm["visual_kib_per_sample"]),
        "total_kib_per_sample": float(test_comm["total_kib_per_sample"]),
        "compression_ratio": float(test_comm["compression_ratio"]),
        "visual_reduction_percent": float(test_comm["visual_reduction_percent"]),
        "quantization_mse": float(test_comm["quantization_mse"]),
        "checkpoint": str(checkpoint_path), }

    print("\n" + "=" * 75)
    print(f"PATHVQA SEED {seed} "
    f"FINAL RESULT")
    print("=" * 75)
    print(f"Best epoch             : "
    f"{best_epoch}")
    print(f"Validation Accuracy    : "
    f"{result['best_val_accuracy']:.4f}")
    print(f"Test Accuracy          : "
    f"{result['test_accuracy']:.4f}")
    print(f"Test Balanced Accuracy : "
    f"{result['test_balanced_accuracy']:.4f}")
    print(f"Test YES Accuracy      : "
    f"{result['test_yes_accuracy']:.4f}")
    print(f"Test NO Accuracy       : "
    f"{result['test_no_accuracy']:.4f}")
    print(f"Visual KiB/sample      : "
    f"{result['visual_kib_per_sample']:.4f}")
    print(f"Total KiB/sample       : "
    f"{result['total_kib_per_sample']:.4f}")
    print(f"Compression ratio      : "
    f"{result['compression_ratio']:.2f}x")
    print(f"Visual reduction       : "
    f"{result['visual_reduction_percent']:.2f}%")
    print("=" * 75)

    del optimizer
    del model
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

def save_csv(results, summary, ):
    fieldnames = [
        "seed",
        "best_epoch",
        "best_val_accuracy",
        "val_balanced_accuracy",
        "test_loss",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_yes_accuracy",
        "test_no_accuracy",
        "visual_kib_per_sample",
        "total_kib_per_sample",
        "compression_ratio",
        "visual_reduction_percent",
        "quantization_mse",
        "checkpoint", ]
    with open(RESULTS_CSV_PATH, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, )
        writer.writeheader()
        for result in results:
            writer.writerow(result)
        writer.writerow({})
        writer.writerow({
            "seed": "MEAN",
            "best_epoch": summary["best_epoch_mean"],
            "best_val_accuracy": summary["val_accuracy_mean"],
            "val_balanced_accuracy": summary["val_balanced_accuracy_mean"],
            "test_loss": summary["test_loss_mean"],
            "test_accuracy": summary["test_accuracy_mean"],
            "test_balanced_accuracy": summary["test_balanced_accuracy_mean"],
            "test_yes_accuracy": summary["test_yes_accuracy_mean"],
            "test_no_accuracy": summary["test_no_accuracy_mean"],
            "visual_kib_per_sample": summary["visual_kib_mean"],
            "total_kib_per_sample": summary["total_kib_mean"],
            "compression_ratio": summary["compression_ratio_mean"],
            "visual_reduction_percent": summary["visual_reduction_mean"],
            "quantization_mse": summary["quantization_mse_mean"], })
        writer.writerow({
            "seed": "STD",
            "best_epoch": summary["best_epoch_std"],
            "best_val_accuracy": summary["val_accuracy_std"],
            "val_balanced_accuracy": summary["val_balanced_accuracy_std"],
            "test_loss": summary["test_loss_std"],
            "test_accuracy": summary["test_accuracy_std"],
            "test_balanced_accuracy": summary["test_balanced_accuracy_std"],
            "test_yes_accuracy": summary["test_yes_accuracy_std"],
            "test_no_accuracy": summary["test_no_accuracy_std"],
            "visual_kib_per_sample": summary["visual_kib_std"],
            "total_kib_per_sample": summary["total_kib_std"],
            "compression_ratio": summary["compression_ratio_std"],
            "visual_reduction_percent": summary["visual_reduction_std"],
            "quantization_mse": summary["quantization_mse_std"], })

def main():
    print("\n" + "=" * 90)
    print("PATHVQA CENTRALIZED FEDLITE "
          "10-SEED EXPERIMENT")
    print("=" * 90)
    print(f"Seeds                    : "
    f"{RUN_SEEDS}")
    print(f"Maximum epochs/run       : "
    f"{NUM_EPOCHS}")
    print(f"Early stopping patience  : "
    f"{EARLY_STOPPING_PATIENCE}")
    print(f"Batch size               : "
    f"{BATCH_SIZE}")
    print(f"Learning rate            : "
    f"{LEARNING_RATE}")
    print(f"Weight decay             : "
    f"{WEIGHT_DECAY}")
    print(f"Server hidden dim        : "
    f"{SERVER_HIDDEN_DIM}")
    print(f"FedLite q                : "
    f"{FEDLITE_Q}")
    print(f"FedLite R                : "
    f"{FEDLITE_R}")
    print(f"FedLite L                : "
    f"{FEDLITE_L}")
    print(f"K-means iterations       : "
    f"{KMEANS_ITERS}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA version:", torch.version.cuda, )
    (train_dataset, val_dataset, test_dataset,) = build_datasets()

    all_results = []
    for (run_index, seed,) in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 90)
        print(f"RUN "
        f"{run_index}/"
        f"{NUM_SEEDS} "
        f"| SEED = {seed}")
        print("=" * 90)
        result = (run_one_seed(seed=seed,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            device=device, ))
        all_results.append(result)
        # Save completed runs after every seed.
        with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results},
                f,
                indent=2, )

    (best_epoch_mean, best_epoch_std,) = mean_std([r["best_epoch"] for r in all_results])
    (val_accuracy_mean, val_accuracy_std,) = mean_std([r["best_val_accuracy"] for r in all_results])
    (val_balanced_accuracy_mean, val_balanced_accuracy_std,) = mean_std(
        [r["val_balanced_accuracy"] for r in all_results])
    (test_loss_mean, test_loss_std,) = mean_std([r["test_loss"] for r in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([r["test_accuracy"] for r in all_results])
    (test_balanced_accuracy_mean, test_balanced_accuracy_std,) = mean_std(
        [r["test_balanced_accuracy"] for r in all_results])
    (test_yes_accuracy_mean, test_yes_accuracy_std,) = mean_std([r["test_yes_accuracy"] for r in all_results])
    (test_no_accuracy_mean, test_no_accuracy_std,) = mean_std([r["test_no_accuracy"] for r in all_results])
    (visual_kib_mean, visual_kib_std,) = mean_std([r["visual_kib_per_sample"] for r in all_results])
    (total_kib_mean, total_kib_std,) = mean_std([r["total_kib_per_sample"] for r in all_results])
    (compression_ratio_mean, compression_ratio_std,) = mean_std([r["compression_ratio"] for r in all_results])
    (visual_reduction_mean, visual_reduction_std,) = mean_std([r["visual_reduction_percent"] for r in all_results])
    (quantization_mse_mean, quantization_mse_std,) = mean_std([r["quantization_mse"] for r in all_results])

    summary = {
        "num_seeds": int(NUM_SEEDS),
        "seeds": [int(seed) for seed in RUN_SEEDS],
        "best_epoch_mean": best_epoch_mean,
        "best_epoch_std": best_epoch_std,
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "val_balanced_accuracy_mean": val_balanced_accuracy_mean,
        "val_balanced_accuracy_std": val_balanced_accuracy_std,
        "test_loss_mean": test_loss_mean,
        "test_loss_std": test_loss_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "test_balanced_accuracy_mean": test_balanced_accuracy_mean,
        "test_balanced_accuracy_std": test_balanced_accuracy_std,
        "test_yes_accuracy_mean": test_yes_accuracy_mean,
        "test_yes_accuracy_std": test_yes_accuracy_std,
        "test_no_accuracy_mean": test_no_accuracy_mean,
        "test_no_accuracy_std": test_no_accuracy_std,
        "visual_kib_mean": visual_kib_mean,
        "visual_kib_std": visual_kib_std,
        "total_kib_mean": total_kib_mean,
        "total_kib_std": total_kib_std,
        "compression_ratio_mean": compression_ratio_mean,
        "compression_ratio_std": compression_ratio_std,
        "visual_reduction_mean": visual_reduction_mean,
        "visual_reduction_std": visual_reduction_std,
        "quantization_mse_mean": quantization_mse_mean,
        "quantization_mse_std": quantization_mse_std, }

    final_output = {
        "experiment": ("PathVQA centralized "
                       "FedLite-style "
                       "10-seed experiment"),
        "configuration": {
            "fedlite_q": int(FEDLITE_Q),
            "fedlite_R": int(FEDLITE_R),
            "fedlite_L": int(FEDLITE_L),
            "kmeans_iters": int(KMEANS_ITERS),
            "batch_size": int(BATCH_SIZE),
            "maximum_epochs": int(NUM_EPOCHS),
            "learning_rate": float(LEARNING_RATE),
            "weight_decay": float(WEIGHT_DECAY),
            "early_stopping_patience": int(EARLY_STOPPING_PATIENCE),
            "server_hidden_dim": int(SERVER_HIDDEN_DIM), },
        "runs": all_results,
        "summary": summary, }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )

    save_csv(all_results, summary, )

    print("\n\n" + "=" * 118)
    print("PATHVQA FEDLITE CENTRALIZED "
          "10-SEED RESULTS")
    print("=" * 118)
    print(f"{'Seed':<8}"
    f"{'Epoch':<8}"
    f"{'Val Acc':<13}"
    f"{'Test Acc':<13}"
    f"{'Test Bal':<13}"
    f"{'YES Acc':<13}"
    f"{'NO Acc':<13}"
    f"{'Visual KiB':<15}"
    f"{'Total KiB':<15}")
    print("-" * 118)
    for result in all_results:
        print(f"{result['seed']:<8}"
        f"{result['best_epoch']:<8}"
        f"{result['best_val_accuracy']:<13.4f}"
        f"{result['test_accuracy']:<13.4f}"
        f"{result['test_balanced_accuracy']:<13.4f}"
        f"{result['test_yes_accuracy']:<13.4f}"
        f"{result['test_no_accuracy']:<13.4f}"
        f"{result['visual_kib_per_sample']:<15.4f}"
        f"{result['total_kib_per_sample']:<15.4f}")
    print("-" * 118)

    print("\nFINAL MEAN +/- SAMPLE STD "
          "(ddof=1)")
    print(f"\nValidation Accuracy      : "
    f"{val_accuracy_mean:.4f} "
    f"+/- "
    f"{val_accuracy_std:.4f}")
    print(f"Validation Balanced Acc. : "
    f"{val_balanced_accuracy_mean:.4f} "
    f"+/- "
    f"{val_balanced_accuracy_std:.4f}")
    print(f"\nTest Accuracy            : "
    f"{test_accuracy_mean:.4f} "
    f"+/- "
    f"{test_accuracy_std:.4f}")
    print(f"Test Balanced Accuracy   : "
    f"{test_balanced_accuracy_mean:.4f} "
    f"+/- "
    f"{test_balanced_accuracy_std:.4f}")
    print(f"Test YES Accuracy        : "
    f"{test_yes_accuracy_mean:.4f} "
    f"+/- "
    f"{test_yes_accuracy_std:.4f}")
    print(f"Test NO Accuracy         : "
    f"{test_no_accuracy_mean:.4f} "
    f"+/- "
    f"{test_no_accuracy_std:.4f}")
    print(f"Test Loss                : "
    f"{test_loss_mean:.4f} "
    f"+/- "
    f"{test_loss_std:.4f}")
    print("\nCommunication:")
    print(f"Visual KiB/sample        : "
    f"{visual_kib_mean:.4f} "
    f"+/- "
    f"{visual_kib_std:.4f}")
    print(f"Total KiB/sample         : "
    f"{total_kib_mean:.4f} "
    f"+/- "
    f"{total_kib_std:.4f}")
    print(f"Compression Ratio        : "
    f"{compression_ratio_mean:.2f}x "
    f"+/- "
    f"{compression_ratio_std:.2f}")
    print(f"Visual Reduction         : "
    f"{visual_reduction_mean:.2f}% "
    f"+/- "
    f"{visual_reduction_std:.2f}")
    print(f"Quantization MSE         : "
    f"{quantization_mse_mean:.6f} "
    f"+/- "
    f"{quantization_mse_std:.6f}")

    print("\n" + "=" * 70)
    print("PAPER-READY RESULTS")
    print("=" * 70)
    print("Validation Accuracy : "
    f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("Test Accuracy       : "
    f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("\nFedLite configuration:")
    print(f"q={FEDLITE_Q}, "
    f"R={FEDLITE_R}, "
    f"L={FEDLITE_L}")
    print(f"Visual communication : "
    f"{visual_kib_mean:.4f} KiB/sample")
    print(f"Total communication  : "
    f"{total_kib_mean:.4f} KiB/sample")
    print(f"Visual reduction      : "
    f"{visual_reduction_mean:.2f}%")
    print("\nSaved JSON:")
    print(RESULTS_JSON_PATH)
    print("\nSaved CSV:")
    print(RESULTS_CSV_PATH)
    print("=" * 118 + "\n")

if __name__ == "__main__":
    main()
