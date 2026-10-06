# ============================================================
# 7_FedLite_SplitFed_PathVQA_10seeds.py
#
# PathVQA FEDLITE-STYLE SPLITFED
#
# SAME 3-CLIENT VISUAL-CLUSTER PARTITION AS:
#   - PathVQA CausalSplit-VQA SplitFed
#   - PathVQA FedAvg baseline
#
# Dataset:
#   Official PathVQA train / validation / test splits
#   Closed YES / NO questions only
#
# Client partition:
#   1. Unique TRAIN images
#   2. Frozen ViT-S/16 patch features
#   3. Mean-pool tokens
#   4. L2-normalize image embedding
#   5. K-Means with K=3, seed=42
#   6. All QA pairs of the same image remain together
#   7. Validation/test images -> nearest TRAIN centroid
#
# Expected QA counts:
#
#              Train     Validation     Test
# Client-1      4780        1540         1587
# Client-2      3615        1151         1334
# Client-3      1356         434          441
#
# SplitFed:
#   8 global rounds
#   5 local epochs
#   Weighted FedAvg
#
# PathVQA settings:
#   Batch size        = 8
#   Learning rate     = 2e-4
#   Weight decay      = 1e-4
#   Server hidden dim = 384
#
# FedLite:
#   q = 384
#   R = 1
#   L = 4
#   K-means iterations = 10
#
# Multi-seed:
#   training seeds = 42 ... 51
#   partition stays FIXED with seed 42
#
# Architecture:
#
#   Image
#     |
#     v
#   Frozen ViT-S/16
#     |
#     v
#   Z [B,196,384]
#     |
#     v
#   FedLite-style quantization
#     |
#     | transmit codebook + indices
#     v
#   reconstructed Z_q [B,196,384]
#     |
#     v
#   Local ServerVQAModel
#     |
#     v
#   Yes / No
#
#   Question
#     |
#     v
#   Frozen DistilBERT
#     |
#     +---------------------------> server
#
# Only server-side model parameters are federated.
#
# IMPORTANT:
# Original FedLite uses gradient correction for a trainable
# client encoder. Here ViT/DistilBERT are frozen, matching the
# CausalSplit-VQA setting, so no client-side gradient correction
# is applicable.
import sys
import json
import csv
import math
import copy
import gc
import random
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (Dataset, DataLoader, )
from torchvision import transforms
from datasets import load_from_disk
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )
from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )

PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")

IMAGE_SIZE = 224
GRID_SIZE = 14
NUM_VISUAL_TOKENS = (GRID_SIZE * GRID_SIZE)
NUM_CLASSES = 2
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3", ]
NUM_CLIENTS = len(CLIENT_ORDER)
PARTITION_SEED = 42
EXPECTED_CLIENT_COUNTS = {
    "train": {"Client-1": 4780, "Client-2": 3615, "Client-3": 1356, },
    "validation": {"Client-1": 1540, "Client-2": 1151, "Client-3": 434, },
    "test": {"Client-1": 1587, "Client-2": 1334, "Client-3": 441, }, }
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
#
# Z = [196,384]
#
# flattened dimension:
#     196 * 384 = 75,264
#
# q = 384
# d/q = 196
FEDLITE_Q = 384
FEDLITE_R = 1
FEDLITE_L = 4
FEDLITE_KMEANS_ITERS = 10
BITS_PER_FLOAT = 32
BYTES_PER_FLOAT = 4
QUESTION_DIM = 768
PARTITION_KMEANS_MAX_ITER = 100
PARTITION_KMEANS_TOL = 1e-6
RUN_SEEDS = list(range(42, 52, ))
OUTPUT_DIR = (PROJECT_ROOT / "fedlite_splitfed_pathvqa_visual_3clients_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
ALL_RUNS_JSON = (OUTPUT_DIR / "fedlite_splitfed_pathvqa_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "fedlite_splitfed_pathvqa_10seed_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "fedlite_splitfed_pathvqa_10seed_summary.csv")
PARTITION_JSON = (OUTPUT_DIR / "pathvqa_visual_partition.json")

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
def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE,)),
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
        self.split = split
        self.transform = (transform)
        required_columns = {"image", "question", "answer", }
        missing_columns = (required_columns - set(self.dataset.column_names))
        if missing_columns:
            raise KeyError(f"Missing columns in split "
            f"'{split}': "
            f"{sorted(missing_columns)}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for source_index in range(len(self.dataset)):
            answer = (self.dataset[source_index]["answer"])
            answer = (self.normalize_answer(answer))
            if answer == "yes":
                self.indices.append(source_index)
                self.labels.append(1)
                yes_count += 1
            elif answer == "no":
                self.indices.append(source_index)
                self.labels.append(0)
                no_count += 1
        print(f"\nLoading PathVQA split: "
        f"{split}")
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
            f"found in '{split}'.")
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
    @staticmethod
    def stable_image_id(pil_image, ):
        filename = getattr(pil_image, "filename", None, )
        if filename:
            return (Path(filename).name)
        small = (pil_image.convert("RGB").resize((64, 64,)))
        array = np.asarray(small, dtype=np.uint8, )
        digest = hashlib.md5(array.tobytes()).hexdigest()
        return (f"pathvqa_{digest}")
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        source_index = (self.indices[index])
        sample = (self.dataset[source_index])
        pil_image = (sample["image"].convert("RGB"))
        image_id = (self.stable_image_id(pil_image))
        image = pil_image
        if self.transform is not None:
            image = (self.transform(image))
        question = (str(sample["question"]).strip())
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {
            "image": image,
            "question": question,
            "label": label,
            "image_id": image_id,
            "source_index": int(source_index),
            "dataset_index": int(index), }

class ClientAnnotatedDataset(Dataset):
    def __init__(self, base_dataset, ):
        self.base_dataset = (base_dataset)
        self.client_labels = [None for _ in range(len(base_dataset))]
        self.image_ids = [None for _ in range(len(base_dataset))]
        self.labels = torch.tensor(base_dataset.labels, dtype=torch.long, )
    def __len__(self, ):
        return len(self.base_dataset)
    def __getitem__(self, index, ):
        sample = dict(self.base_dataset[index])
        sample["client"] = self.client_labels[index]
        return sample

class DatasetSubset(Dataset):
    def __init__(self, parent_dataset, indices, ):
        self.parent_dataset = (parent_dataset)
        self.indices = list(indices)
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        return self.parent_dataset[self.indices[index]]

def collate_fn(batch, ):
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "image_id": [str(sample["image_id"]) for sample in batch],
        "dataset_index": torch.tensor([int(sample["dataset_index"]) for sample in batch], dtype=torch.long, ),
        "source_index": torch.tensor([int(sample["source_index"]) for sample in batch], dtype=torch.long, ),
        "client": [sample.get("client", None, ) for sample in batch], }

def build_pathvqa_split(dataset_dict, split, ):
    base_dataset = (PathVQADataset(dataset_dict=dataset_dict,
        split=split,
        transform=IMAGE_TRANSFORM, ))
    dataset = (ClientAnnotatedDataset(base_dataset))
    print(f"\nCollecting image IDs "
    f"for {split}...")
    for index in range(len(dataset)):
        sample = (dataset.base_dataset[index])
        dataset.image_ids[index] = str(sample["image_id"])
    return dataset

def keep_patch_tokens_only(z, ):
    if z.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], "
        f"got {tuple(z.shape)}")
    if (z.size(1) == NUM_VISUAL_TOKENS):
        return z
    if (z.size(1) == NUM_VISUAL_TOKENS + 1):
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 "
    f"ViT tokens, "
    f"got {z.size(1)}")

class FrozenClientPartitionEncoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
            pretrained=True, ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
    @torch.no_grad()
    def forward(self, images, ):
        self.vision_encoder.eval()
        z = (self.vision_encoder(images))
        z = (keep_patch_tokens_only(z))
        embedding = (z.mean(dim=1))
        embedding = F.normalize(embedding, p=2, dim=-1, )
        return embedding

@torch.no_grad()
def extract_unique_image_embeddings(dataset, encoder, device, ):
    loader = DataLoader(dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=torch.cuda.is_available(), drop_last=False, )
    sums = {}
    counts = {}
    processed = 0
    print("\nExtracting frozen ViT "
          "embeddings for client partition...")
    for batch in loader:
        images = (batch["image"].to(device, non_blocking=True, ))
        image_ids = (batch["image_id"])
        embeddings = (encoder(images).detach().cpu())
        for row_index, image_id in enumerate(image_ids):
            embedding = (embeddings[row_index].float())
            if image_id not in sums:
                sums[image_id] = (embedding.clone())
                counts[image_id] = 1
            else:
                sums[image_id] += embedding
                counts[image_id] += 1
        processed += len(image_ids)
        if (processed % 400 < len(image_ids)):
            print(f"  {processed}/"
            f"{len(dataset)} QA pairs")
    image_ids = sorted(sums.keys())
    matrix = torch.stack([
        sums[image_id] / float(counts[image_id])
        for image_id in image_ids
    ], dim=0, )
    matrix = F.normalize(matrix, p=2, dim=-1, )
    return (image_ids, matrix.numpy(),)

def squared_euclidean_distance(x, centroids, ):
    return ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
def initialize_kmeans_plus_plus(x, k, seed, ):
    rng = np.random.default_rng(seed)
    n = int(x.shape[0])
    if n < k:
        raise RuntimeError(f"Cannot create {k} clients "
        f"from {n} unique images.")
    first = int(rng.integers(0, n, ))
    centroids = [x[first].copy()]
    min_dist_sq = ((x - centroids[0]) ** 2).sum(axis=1)
    while len(centroids) < k:
        total = float(min_dist_sq.sum())
        if total <= 0:
            next_index = int(rng.integers(0, n, ))
        else:
            probability = (min_dist_sq / total)
            next_index = int(rng.choice(n, p=probability, ))
        centroids.append(x[next_index].copy())
        new_dist_sq = ((x - centroids[-1]) ** 2).sum(axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq, )
    return np.stack(centroids, axis=0, )
def fit_partition_kmeans(x, k, seed, ):
    centroids = (initialize_kmeans_plus_plus(x, k, seed, ))
    previous_labels = None
    for iteration in range(1, PARTITION_KMEANS_MAX_ITER + 1, ):
        distances = (squared_euclidean_distance(x, centroids, ))
        labels = (distances.argmin(axis=1))
        for cluster_id in range(k):
            if not np.any(labels == cluster_id):
                assigned_distance = (distances[np.arange(x.shape[0]), labels,])
                farthest_index = int(np.argmax(assigned_distance))
                labels[farthest_index] = cluster_id
        new_centroids = np.zeros_like(centroids)
        for cluster_id in range(k):
            members = x[labels == cluster_id]
            new_centroids[cluster_id] = (members.mean(axis=0))
        norms = np.linalg.norm(new_centroids, axis=1, keepdims=True, )
        new_centroids = (new_centroids / np.maximum(norms, 1e-12, ))
        shift = float(np.sqrt(((new_centroids - centroids) ** 2).sum(axis=1)).max())
        same_labels = (previous_labels is not None
                       and
                       np.array_equal(labels, previous_labels, ))
        centroids = (new_centroids)
        if (shift <= PARTITION_KMEANS_TOL
                or
                same_labels):
            print(f"K-Means converged at "
            f"iteration {iteration}.")
            break
        previous_labels = (labels.copy())
    final_distances = (squared_euclidean_distance(x, centroids, ))
    final_labels = (final_distances.argmin(axis=1))
    return (final_labels, centroids,)

# REMAP CLUSTERS BY SIZE
#
# Largest cluster -> Client-1
# second largest   -> Client-2
# smallest         -> Client-3
def remap_clusters_by_size(labels, centroids, ):
    counts = Counter(int(label) for label in labels.tolist())
    old_ids = sorted(range(NUM_CLIENTS), key=lambda cluster_id: (-counts[cluster_id], cluster_id,), )
    mapping = {
        old_id: new_id
        for new_id, old_id in enumerate(old_ids)}
    remapped_labels = np.asarray([
        mapping[int(label)]
        for label in labels
    ], dtype=np.int64, )
    remapped_centroids = np.stack([
        centroids[old_id]
        for old_id in old_ids
    ], axis=0, )
    return (remapped_labels, remapped_centroids,)

def fit_train_client_partition(train_dataset, partition_encoder, device, ):
    print("\n" + "=" * 90)
    print("FITTING PATHVQA 3-CLIENT "
          "VISUAL PARTITION")
    print("=" * 90)
    image_ids, image_matrix = (extract_unique_image_embeddings(train_dataset, partition_encoder, device, ))
    print("Unique train images:", len(image_ids), )
    print("Embedding shape:", image_matrix.shape, )
    raw_labels, raw_centroids = (fit_partition_kmeans(image_matrix, k=NUM_CLIENTS, seed=PARTITION_SEED, ))
    labels, centroids = (remap_clusters_by_size(raw_labels, raw_centroids, ))
    image_to_client = {
        image_id: CLIENT_ORDER[int(label)]
        for image_id, label in zip(image_ids, labels.tolist(), )}
    return (image_to_client, centroids,)

def assign_dataset_to_clients(dataset, partition_encoder, train_centroids, device, fixed_image_mapping=None, ):
    if fixed_image_mapping is not None:
        image_to_client = dict(fixed_image_mapping)
    else:
        image_ids, matrix = (extract_unique_image_embeddings(dataset, partition_encoder, device, ))
        distances = (squared_euclidean_distance(matrix, train_centroids, ))
        nearest = (distances.argmin(axis=1))
        image_to_client = {
            image_id: CLIENT_ORDER[int(cluster_id)]
            for image_id, cluster_id in zip(image_ids, nearest.tolist(), )}
    client_indices = {
        client: []
        for client in CLIENT_ORDER}
    for index, image_id in enumerate(dataset.image_ids):
        client = (image_to_client[image_id])
        dataset.client_labels[index] = client
        client_indices[client].append(index)
    return (client_indices, image_to_client,)

def print_partition_statistics(split_name, dataset, client_indices, ):
    print(f"\n{split_name.upper()} CLIENT PARTITION")
    print("-" * 85)
    image_sets = {}
    for client in CLIENT_ORDER:
        indices = (client_indices[client])
        unique_images = {
            dataset.image_ids[index]
            for index in indices}
        yes_count = sum(int(dataset.labels[index].item() == 1)
                        for index in indices)
        no_count = (len(indices) - yes_count)
        image_sets[client] = (unique_images)
        print(f"{client:<10} | "
        f"QA={len(indices):5d} | "
        f"Images={len(unique_images):4d} | "
        f"YES={yes_count:5d} | "
        f"NO={no_count:5d}")
        expected = (EXPECTED_CLIENT_COUNTS.get(split_name, {}, ).get(client, None, ))
        if (expected is not None and len(indices) != expected):
            print(f"  WARNING: expected "
            f"{expected} QA pairs.")

    for i in range(len(CLIENT_ORDER)):
        for j in range(i + 1, len(CLIENT_ORDER)):
            overlap = (image_sets[CLIENT_ORDER[i]] & image_sets[CLIENT_ORDER[j]])
            if overlap:
                raise RuntimeError(f"Image leakage between "
                f"{CLIENT_ORDER[i]} and "
                f"{CLIENT_ORDER[j]}.")
    print("Image-disjoint client check: PASSED")

@torch.no_grad()
def fedlite_kmeans(x, num_clusters, num_iters=10, ):
    if x.ndim != 2:
        raise ValueError("FedLite K-means expects "
                         "[N,D].")
    n = int(x.shape[0])
    if n <= 0:
        raise RuntimeError("Cannot cluster empty tensor.")
    effective_clusters = min(int(num_clusters), n, )
    if effective_clusters == 1:
        init_indices = torch.zeros(1, dtype=torch.long, device=x.device, )
    else:
        init_indices = (torch.linspace(0, n - 1, steps=effective_clusters, device=x.device, ).round().long())
    centroids = (x[init_indices].clone())
    for _ in range(num_iters):
        distances = torch.cdist(x, centroids, p=2, )
        assignments = (distances.argmin(dim=1))
        new_centroids = (centroids.clone())
        for cluster_id in range(effective_clusters):
            mask = (assignments == cluster_id)
            if mask.any():
                new_centroids[cluster_id] = (x[mask].mean(dim=0))
        if torch.allclose(centroids, new_centroids, atol=1e-5, rtol=1e-4, ):
            centroids = (new_centroids)
            break
        centroids = (new_centroids)
    distances = torch.cdist(x, centroids, p=2, )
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
            raise ValueError(f"FedLite q={self.q} "
            f"must be divisible "
            f"by R={self.r}.")
    @torch.no_grad()
    def forward(self, visual_tokens, ):
        visual_tokens = (keep_patch_tokens_only(visual_tokens))
        if visual_tokens.ndim != 3:
            raise ValueError("Expected [B,T,D].")
        (batch_size, num_tokens, feature_dim,) = (visual_tokens.shape)
        original_shape = (visual_tokens.shape)
        flat = (visual_tokens.reshape(batch_size, -1, ))
        d = int(flat.shape[1])
        if (d % self.q != 0):
            raise ValueError(f"d={d} must be "
            f"divisible by q={self.q}.")
        subvector_dim = (d // self.q)
        subvectors = (flat.reshape(batch_size, self.q, subvector_dim, ))
        quantized_subvectors = (torch.empty_like(subvectors))
        subvectors_per_group = (self.q // self.r)
        total_centroid_values = 0
        total_codewords = 0
        for group_id in range(self.r):
            start = (group_id * subvectors_per_group)
            end = (start + subvectors_per_group)
            group = (subvectors[:, start:end, :])
            group_vectors = (group.reshape(-1, subvector_dim, ))
            (centroids, assignments,) = fedlite_kmeans(group_vectors, num_clusters=self.l,
                num_iters=self.kmeans_iters, )
            reconstructed = (centroids[assignments])
            reconstructed = (reconstructed.reshape(batch_size, subvectors_per_group, subvector_dim, ))
            quantized_subvectors[:, start:end, :] = (reconstructed)
            total_centroid_values += (centroids.numel())
            total_codewords += (assignments.numel())
        quantized_flat = (quantized_subvectors.reshape(batch_size, d, ))
        quantized_tokens = (quantized_flat.reshape(original_shape))

        original_visual_bits = (batch_size * d * BITS_PER_FLOAT)
        codebook_bits = (total_centroid_values * BITS_PER_FLOAT)
        bits_per_codeword = max(1, int(math.ceil(math.log2(max(self.l, 2, )))), )
        codeword_bits = (total_codewords * bits_per_codeword)
        compressed_visual_bits = (codebook_bits + codeword_bits)
        compression_ratio = (float(original_visual_bits) / float(compressed_visual_bits))
        full_visual_kib_per_sample = (d * BYTES_PER_FLOAT / 1024.0)
        visual_kib_batch = (compressed_visual_bits / 8.0 / 1024.0)
        visual_kib_per_sample = (visual_kib_batch / batch_size)
        question_kib_per_sample = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
        total_kib_per_sample = (visual_kib_per_sample + question_kib_per_sample)
        visual_reduction_percent = (1.0 - (visual_kib_per_sample / full_visual_kib_per_sample)) * 100.0
        quantization_mse = float(torch.mean((visual_tokens - quantized_tokens) ** 2).item())
        stats = {
            "batch_size": int(batch_size),
            "num_tokens": int(num_tokens),
            "feature_dim": int(feature_dim),
            "flat_dim": int(d),
            "q": int(self.q),
            "R": int(self.r),
            "L": int(self.l),
            "subvector_dim": int(subvector_dim),
            "codebook_bits": int(codebook_bits),
            "codeword_bits": int(codeword_bits),
            "original_visual_bits": int(original_visual_bits),
            "compressed_visual_bits": int(compressed_visual_bits),
            "compression_ratio": float(compression_ratio),
            "visual_kib_per_sample": float(visual_kib_per_sample),
            "question_kib_per_sample": float(question_kib_per_sample),
            "total_kib_per_sample": float(total_kib_per_sample),
            "visual_reduction_percent": float(visual_reduction_percent),
            "quantization_mse": float(quantization_mse), }
        return (quantized_tokens, stats,)

class FrozenFedLiteClient(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
            pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        self.quantizer = (FedLiteQuantizer(q=FEDLITE_Q,
            r=FEDLITE_R,
            l=FEDLITE_L,
            kmeans_iters=FEDLITE_KMEANS_ITERS, ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False
    @torch.no_grad()
    def forward(self, images, questions, ):
        self.vision_encoder.eval()
        self.question_encoder.eval()
        device = (images.device)
        z = (self.vision_encoder(images))
        z = (keep_patch_tokens_only(z))
        q = (self.question_encoder(questions, device, ))
        (z_quantized, communication_stats,) = (self.quantizer(z))
        return (z_quantized, q, communication_stats,)
# ============================================================
# SERVER
# ============================================================
def build_server():
    return ServerVQAModel(visual_dim=384,
        question_dim=QUESTION_DIM,
        hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=NUM_CLASSES, )

class CommunicationMeter:
    def __init__(self, ):
        self.samples = 0
        self.visual_kib_sum = 0.0
        self.total_kib_sum = 0.0
        self.compression_ratio_sum = 0.0
        self.quantization_mse_sum = 0.0
    def update(self, stats, ):
        batch_size = int(stats["batch_size"])
        self.samples += (batch_size)
        self.visual_kib_sum += (stats["visual_kib_per_sample"] * batch_size)
        self.total_kib_sum += (stats["total_kib_per_sample"] * batch_size)
        self.compression_ratio_sum += (stats["compression_ratio"] * batch_size)
        self.quantization_mse_sum += (stats["quantization_mse"] * batch_size)
    def merge(self, other, ):
        self.samples += (other.samples)
        self.visual_kib_sum += (other.visual_kib_sum)
        self.total_kib_sum += (other.total_kib_sum)
        self.compression_ratio_sum += (other.compression_ratio_sum)
        self.quantization_mse_sum += (other.quantization_mse_sum)
    def averages(self, ):
        denominator = max(self.samples, 1, )
        visual_kib = (self.visual_kib_sum / denominator)
        total_kib = (self.total_kib_sum / denominator)
        compression_ratio = (self.compression_ratio_sum / denominator)
        quantization_mse = (self.quantization_mse_sum / denominator)
        visual_reduction = (1.0 - visual_kib / 294.0) * 100.0
        return {
            "visual_kib_per_sample": float(visual_kib),
            "total_kib_per_sample": float(total_kib),
            "compression_ratio": float(compression_ratio),
            "visual_reduction_percent": float(visual_reduction),
            "quantization_mse": float(quantization_mse), }

def build_client_loaders(dataset, client_indices, batch_size, shuffle, seed, ):
    loaders = {}
    for client_number, client in enumerate(CLIENT_ORDER):
        subset = (DatasetSubset(dataset, client_indices[client], ))
        generator = None
        if shuffle:
            generator = (make_generator(int(seed) + client_number * 10000))
        loaders[client] = (DataLoader(subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            generator=generator, ))
    return loaders

def train_local_client(global_server, frozen_client, dataloader, device, client_seed, ):
    torch.manual_seed(int(client_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(client_seed))
    local_server = (copy.deepcopy(global_server).to(device))
    local_server.train()
    optimizer = (torch.optim.AdamW(local_server.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
    criterion = (nn.CrossEntropyLoss())
    communication_meter = (CommunicationMeter())
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for local_epoch in range(LOCAL_EPOCHS):
        for batch in dataloader:
            images = (batch["image"].to(device, non_blocking=True, ))
            labels = (batch["label"].to(device, non_blocking=True, ))
            questions = (batch["question"])
            with torch.no_grad():
                (z_quantized, q, communication_stats,) = (frozen_client(images, questions, ))
            logits = (local_server(z_quantized, q, ))
            loss = (criterion(logits, labels, ))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = int(labels.size(0))
            total_loss += (float(loss.item()) * batch_size)
            predictions = (logits.argmax(dim=1))
            total_correct += int((predictions == labels).sum().item())
            total_samples += (batch_size)
            communication_meter.update(communication_stats)
    local_state_cpu = {
        key: value.detach().cpu().clone()
        for key, value in local_server.state_dict().items()}
    metrics = {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "communication": communication_meter.averages(), }
    del optimizer
    del local_server
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (local_state_cpu, metrics,)

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    if not local_state_dicts:
        raise RuntimeError("No local states supplied.")
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero samples.")
    averaged_state = {}
    reference_state = (local_state_dicts[0])
    for key in reference_state:
        first_tensor = (reference_state[key])
        if not torch.is_floating_point(first_tensor):
            averaged_state[key] = (first_tensor.clone())
            continue
        averaged = torch.zeros_like(first_tensor)
        for state, sample_count in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(sample_count) / total_samples)
            averaged += (state[key] * weight)
        averaged_state[key] = averaged
    return averaged_state

@torch.no_grad()
def evaluate_loader(server, frozen_client, dataloader, device, ):
    server.eval()
    criterion = (nn.CrossEntropyLoss())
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
        (z_quantized, q, communication_stats,) = (frozen_client(images, questions, ))
        logits = (server(z_quantized, q, ))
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
        communication_meter.update(communication_stats)
    yes_accuracy = (yes_correct / yes_total if yes_total > 0 else 0.0)
    no_accuracy = (no_correct / no_total if no_total > 0 else 0.0)
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "yes_accuracy": float(yes_accuracy),
        "no_accuracy": float(no_accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "num_samples": int(total_samples),
        "num_correct": int(total_correct),
        "yes_total": int(yes_total),
        "yes_correct": int(yes_correct),
        "no_total": int(no_total),
        "no_correct": int(no_correct),
        "communication": communication_meter.averages(),
        "_communication_meter": communication_meter, }
# ============================================================
# GLOBAL SPLITFED EVALUATION
#
# IMPORTANT:
# We evaluate each hospital separately because FedLite's codebook
# is batch-dependent. We then aggregate predictions/counts.
# This avoids constructing a FedLite codebook across samples from
# different hospitals.
# ============================================================
@torch.no_grad()
def evaluate_partitioned(server, frozen_client, dataset, client_indices, device, ):
    loaders = (build_client_loaders(dataset=dataset,
        client_indices=client_indices,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        seed=0, ))
    per_client = {}
    total_loss_sum = 0.0
    total_correct = 0
    total_samples = 0
    total_yes_correct = 0
    total_yes = 0
    total_no_correct = 0
    total_no = 0
    global_comm = (CommunicationMeter())
    for client in CLIENT_ORDER:
        metrics = (evaluate_loader(server=server,
            frozen_client=frozen_client,
            dataloader=loaders[client],
            device=device, ))
        per_client[client] = {
            key: value
            for key, value in metrics.items()
            if key != "_communication_meter"}
        n = int(metrics["num_samples"])
        total_loss_sum += (metrics["loss"] * n)
        total_correct += int(metrics["num_correct"])
        total_samples += n
        total_yes_correct += int(metrics["yes_correct"])
        total_yes += int(metrics["yes_total"])
        total_no_correct += int(metrics["no_correct"])
        total_no += int(metrics["no_total"])
        global_comm.merge(metrics["_communication_meter"])
    global_accuracy = (total_correct / max(total_samples, 1, ))
    yes_accuracy = (total_yes_correct / total_yes if total_yes > 0 else 0.0)
    no_accuracy = (total_no_correct / total_no if total_no > 0 else 0.0)
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {
        "loss": total_loss_sum / max(total_samples, 1, ),
        "accuracy": float(global_accuracy),
        "yes_accuracy": float(yes_accuracy),
        "no_accuracy": float(no_accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "num_samples": int(total_samples),
        "communication": global_comm.averages(),
        "per_client": per_client, }

def run_one_seed(seed, train_dataset, train_indices, val_dataset, val_indices, test_dataset, test_indices, device, ):
    print("\n\n" + "#" * 95)
    print(f"PATHVQA FEDLITE SPLITFED "
    f"| TRAINING SEED {seed}")
    print("#" * 95)
    set_seed(seed)
    frozen_client = (FrozenFedLiteClient().to(device))
    frozen_client.eval()
    global_server = (build_server().to(device))

    train_loaders = (build_client_loaders(dataset=train_dataset,
        client_indices=train_indices,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed, ))
    client_train_sizes = {
        client: len(train_indices[client])
        for client in CLIENT_ORDER}

    checkpoint_path = (OUTPUT_DIR / (f"fedlite_splitfed_pathvqa_"
                                     f"q{FEDLITE_Q}_"
                                     f"R{FEDLITE_R}_"
                                     f"L{FEDLITE_L}_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    history = []

    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 90)
        print(f"SEED {seed} | "
        f"GLOBAL ROUND "
        f"{round_idx}/"
        f"{NUM_ROUNDS}")
        print("=" * 90)
        local_states = []
        local_counts = []
        local_metrics = {}

        for client_number, client in enumerate(CLIENT_ORDER):
            print(f"\nTraining "
            f"{client}")
            client_seed = (int(seed) + round_idx * 100 + client_number)
            (local_state, metrics,) = (train_local_client(global_server=global_server,
                frozen_client=frozen_client,
                dataloader=train_loaders[client],
                device=device,
                client_seed=client_seed, ))
            local_states.append(local_state)
            local_counts.append(client_train_sizes[client])
            local_metrics[client] = metrics
            print(f"  Samples           : "
            f"{client_train_sizes[client]}")
            print(f"  Local loss        : "
            f"{metrics['loss']:.4f}")
            print(f"  Local accuracy    : "
            f"{metrics['accuracy']:.4f}")
            print(f"  Visual KiB/sample : "
            f"{metrics['communication']['visual_kib_per_sample']:.4f}")
            print(f"  Total KiB/sample  : "
            f"{metrics['communication']['total_kib_per_sample']:.4f}")

        averaged_state_cpu = (weighted_fedavg(local_state_dicts=local_states,
            local_sample_counts=local_counts, ))
        averaged_state_device = {
            key: value.to(device)
            for key, value in averaged_state_cpu.items()}
        global_server.load_state_dict(averaged_state_device, strict=True, )

        val_metrics = (evaluate_partitioned(server=global_server,
            frozen_client=frozen_client,
            dataset=val_dataset,
            client_indices=val_indices,
            device=device, ))
        print("\nGlobal validation:")
        print(f"  Loss              : "
        f"{val_metrics['loss']:.4f}")
        print(f"  Accuracy          : "
        f"{val_metrics['accuracy']:.4f}")
        print(f"  YES Accuracy      : "
        f"{val_metrics['yes_accuracy']:.4f}")
        print(f"  NO Accuracy       : "
        f"{val_metrics['no_accuracy']:.4f}")
        print(f"  Balanced Accuracy : "
        f"{val_metrics['balanced_accuracy']:.4f}")
        print(f"  Visual KiB/sample : "
        f"{val_metrics['communication']['visual_kib_per_sample']:.4f}")
        history.append({
            "round": int(round_idx),
            "validation": {
                key: value
                for key, value in val_metrics.items()
                if key != "per_client"},
            "client_training": local_metrics, })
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
            best_round = int(round_idx)
            torch.save({
                "dataset": "PathVQA",
                "method": "FedLite-style SplitFed",
                "training_seed": int(seed),
                "partition_seed": int(PARTITION_SEED),
                "best_round": int(best_round),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "global_server_state_dict": global_server.state_dict(),
                "num_rounds": int(NUM_ROUNDS),
                "local_epochs": int(LOCAL_EPOCHS),
                "batch_size": int(BATCH_SIZE),
                "learning_rate": float(LEARNING_RATE),
                "weight_decay": float(WEIGHT_DECAY),
                "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                "fedlite_q": int(FEDLITE_Q),
                "fedlite_R": int(FEDLITE_R),
                "fedlite_L": int(FEDLITE_L),
                "client_train_sizes": client_train_sizes, },
                str(checkpoint_path), )
            print(f"\n>>> New best global "
            f"round: {best_round}")
        del local_states
        del averaged_state_cpu
        del averaged_state_device
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    checkpoint = torch.load(str(checkpoint_path), map_location=device, )
    global_server.load_state_dict(checkpoint["global_server_state_dict"], strict=True, )
    final_val_metrics = (evaluate_partitioned(server=global_server,
        frozen_client=frozen_client,
        dataset=val_dataset,
        client_indices=val_indices,
        device=device, ))
    test_metrics = (evaluate_partitioned(server=global_server,
        frozen_client=frozen_client,
        dataset=test_dataset,
        client_indices=test_indices,
        device=device, ))
    result = {
        "seed": int(seed),
        "best_round": int(best_round),
        "val_loss": float(final_val_metrics["loss"]),
        "val_accuracy": float(final_val_metrics["accuracy"]),
        "val_balanced_accuracy": float(final_val_metrics["balanced_accuracy"]),
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "Client-1_test_accuracy": float(test_metrics["per_client"]["Client-1"]["accuracy"]),
        "Client-2_test_accuracy": float(test_metrics["per_client"]["Client-2"]["accuracy"]),
        "Client-3_test_accuracy": float(test_metrics["per_client"]["Client-3"]["accuracy"]),
        "visual_kib_per_sample": float(test_metrics["communication"]["visual_kib_per_sample"]),
        "total_kib_per_sample": float(test_metrics["communication"]["total_kib_per_sample"]),
        "compression_ratio": float(test_metrics["communication"]["compression_ratio"]),
        "visual_reduction_percent": float(test_metrics["communication"]["visual_reduction_percent"]),
        "quantization_mse": float(test_metrics["communication"]["quantization_mse"]),
        "checkpoint": str(checkpoint_path),
        "history": history, }
    print("\n" + "=" * 85)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 85)
    print(f"Best round            : "
    f"{best_round}")
    print(f"Validation Accuracy   : "
    f"{result['val_accuracy']:.4f}")
    print(f"Test Accuracy         : "
    f"{result['test_accuracy']:.4f}")
    print(f"Test Balanced Acc.    : "
    f"{result['test_balanced_accuracy']:.4f}")
    print(f"Client-1 Test Acc.    : "
    f"{result['Client-1_test_accuracy']:.4f}")
    print(f"Client-2 Test Acc.    : "
    f"{result['Client-2_test_accuracy']:.4f}")
    print(f"Client-3 Test Acc.    : "
    f"{result['Client-3_test_accuracy']:.4f}")
    print(f"Visual KiB/sample     : "
    f"{result['visual_kib_per_sample']:.4f}")
    print(f"Total KiB/sample      : "
    f"{result['total_kib_per_sample']:.4f}")
    print(f"Visual reduction      : "
    f"{result['visual_reduction_percent']:.2f}%")
    print("=" * 85)
    del global_server
    del frozen_client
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

def save_summary_csv(summary, ):
    rows = [
        ("Validation Accuracy", summary["val_accuracy_mean"], summary["val_accuracy_std"],),
        ("Test Accuracy", summary["test_accuracy_mean"], summary["test_accuracy_std"],),
        ("Test Balanced Accuracy", summary["test_balanced_accuracy_mean"], summary["test_balanced_accuracy_std"],),
        ("Client-1 Test Accuracy", summary["client1_mean"], summary["client1_std"],),
        ("Client-2 Test Accuracy", summary["client2_mean"], summary["client2_std"],),
        ("Client-3 Test Accuracy", summary["client3_mean"], summary["client3_std"],),
        ("Visual KiB/sample", summary["visual_kib_mean"], summary["visual_kib_std"],),
        ("Total KiB/sample", summary["total_kib_mean"], summary["total_kib_std"],),
        ("Visual Reduction %", summary["visual_reduction_mean"], summary["visual_reduction_std"],), ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean", "Sample Std", ])
        writer.writerows(rows)

def main():
    print("\n" + "=" * 100)
    print("PATHVQA FEDLITE-STYLE SPLITFED")
    print("=" * 100)
    print(f"PathVQA root         : "
    f"{PATHVQA_ROOT}")
    print(f"Partition seed       : "
    f"{PARTITION_SEED}")
    print(f"Clients              : "
    f"{CLIENT_ORDER}")
    print(f"Global rounds        : "
    f"{NUM_ROUNDS}")
    print(f"Local epochs         : "
    f"{LOCAL_EPOCHS}")
    print(f"Batch size           : "
    f"{BATCH_SIZE}")
    print(f"Learning rate        : "
    f"{LEARNING_RATE}")
    print(f"Weight decay         : "
    f"{WEIGHT_DECAY}")
    print(f"Server hidden dim    : "
    f"{SERVER_HIDDEN_DIM}")
    print(f"FedLite q/R/L        : "
    f"{FEDLITE_Q}/"
    f"{FEDLITE_R}/"
    f"{FEDLITE_L}")
    print(f"Training seeds       : "
    f"{RUN_SEEDS}")
    print("=" * 100)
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
    train_dataset = (build_pathvqa_split(dataset_dict, "train", ))
    val_dataset = (build_pathvqa_split(dataset_dict, "validation", ))
    test_dataset = (build_pathvqa_split(dataset_dict, "test", ))
    print("\n" + "=" * 70)
    print("YES/NO DATASET SIZES")
    print("=" * 70)
    print("Train      :", len(train_dataset), )
    print("Validation :", len(val_dataset), )
    print("Test       :", len(test_dataset), )
    expected_sizes = {
        "train": 9751,
        "validation": 3125,
        "test": 3362, }
    actual_sizes = {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset), }
    for split_name in expected_sizes:
        if (actual_sizes[split_name] != expected_sizes[split_name]):
            print(f"WARNING: {split_name} "
            f"expected "
            f"{expected_sizes[split_name]}, "
            f"found "
            f"{actual_sizes[split_name]}")
    print("\nBuilding fixed visual "
          "3-client partition...")
    set_seed(PARTITION_SEED)
    partition_encoder = (FrozenClientPartitionEncoder().to(device))
    partition_encoder.eval()
    (train_image_to_client, train_centroids,) = (fit_train_client_partition(train_dataset=train_dataset,
        partition_encoder=partition_encoder,
        device=device, ))
    (train_indices, train_mapping,) = (assign_dataset_to_clients(dataset=train_dataset,
        partition_encoder=partition_encoder,
        train_centroids=train_centroids,
        device=device,
        fixed_image_mapping=train_image_to_client, ))
    (val_indices, val_mapping,) = (assign_dataset_to_clients(dataset=val_dataset,
        partition_encoder=partition_encoder,
        train_centroids=train_centroids,
        device=device, ))
    (test_indices, test_mapping,) = (assign_dataset_to_clients(dataset=test_dataset,
        partition_encoder=partition_encoder,
        train_centroids=train_centroids,
        device=device, ))
    print_partition_statistics("train", train_dataset, train_indices, )
    print_partition_statistics("validation", val_dataset, val_indices, )
    print_partition_statistics("test", test_dataset, test_indices, )

    partition_output = {
        "method": ("Frozen ViT mean-pooled "
                   "visual embeddings + "
                   "L2 normalization + "
                   "K-means"),
        "partition_seed": int(PARTITION_SEED),
        "clients": CLIENT_ORDER,
        "counts": {
            "train": {
                client: len(train_indices[client])
                for client in CLIENT_ORDER},
            "validation": {
                client: len(val_indices[client])
                for client in CLIENT_ORDER},
            "test": {
                client: len(test_indices[client])
                for client in CLIENT_ORDER}, },
        "train_image_assignments": train_mapping,
        "validation_image_assignments": val_mapping,
        "test_image_assignments": test_mapping,
        "train_centroids": train_centroids.tolist(), }
    with open(PARTITION_JSON, "w", encoding="utf-8", ) as f:
        json.dump(partition_output, f, indent=2, )
    print("\nPartition saved to:")
    print(PARTITION_JSON)
    del partition_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_results = []
    for run_number, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 100)
        print(f"RUN "
        f"{run_number}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 100)
        result = (run_one_seed(seed=seed,
            train_dataset=train_dataset,
            train_indices=train_indices,
            val_dataset=val_dataset,
            val_indices=val_indices,
            test_dataset=test_dataset,
            test_indices=test_indices,
            device=device, ))
        all_results.append(result)
        # Save progress after every seed.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results}, f, indent=2, )

    (val_accuracy_mean, val_accuracy_std,) = mean_std([result["val_accuracy"] for result in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([result["test_accuracy"] for result in all_results])
    (test_balanced_accuracy_mean, test_balanced_accuracy_std,) = mean_std(
        [result["test_balanced_accuracy"] for result in all_results])
    (client1_mean, client1_std,) = mean_std([result["Client-1_test_accuracy"] for result in all_results])
    (client2_mean, client2_std,) = mean_std([result["Client-2_test_accuracy"] for result in all_results])
    (client3_mean, client3_std,) = mean_std([result["Client-3_test_accuracy"] for result in all_results])
    (visual_kib_mean, visual_kib_std,) = mean_std([result["visual_kib_per_sample"] for result in all_results])
    (total_kib_mean, total_kib_std,) = mean_std([result["total_kib_per_sample"] for result in all_results])
    (compression_ratio_mean, compression_ratio_std,) = mean_std([result["compression_ratio"] for result in all_results])
    (visual_reduction_mean, visual_reduction_std,) = mean_std(
        [result["visual_reduction_percent"] for result in all_results])
    (quantization_mse_mean, quantization_mse_std,) = mean_std([result["quantization_mse"] for result in all_results])
    (best_round_mean, best_round_std,) = mean_std([result["best_round"] for result in all_results])
    summary = {
        "num_seeds": len(RUN_SEEDS),
        "seeds": [int(seed) for seed in RUN_SEEDS],
        "partition_seed": int(PARTITION_SEED),
        "best_round_mean": best_round_mean,
        "best_round_std": best_round_std,
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "test_balanced_accuracy_mean": test_balanced_accuracy_mean,
        "test_balanced_accuracy_std": test_balanced_accuracy_std,
        "client1_mean": client1_mean,
        "client1_std": client1_std,
        "client2_mean": client2_mean,
        "client2_std": client2_std,
        "client3_mean": client3_mean,
        "client3_std": client3_std,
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
        "experiment": ("PathVQA FedLite-style "
                       "SplitFed visual-cluster "
                       "3-client 10-seed experiment"),
        "partition": partition_output,
        "configuration": {
            "num_rounds": int(NUM_ROUNDS),
            "local_epochs": int(LOCAL_EPOCHS),
            "batch_size": int(BATCH_SIZE),
            "learning_rate": float(LEARNING_RATE),
            "weight_decay": float(WEIGHT_DECAY),
            "server_hidden_dim": int(SERVER_HIDDEN_DIM),
            "fedlite_q": int(FEDLITE_Q),
            "fedlite_R": int(FEDLITE_R),
            "fedlite_L": int(FEDLITE_L),
            "fedlite_kmeans_iters": int(FEDLITE_KMEANS_ITERS), },
        "runs": all_results,
        "summary": summary, }
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_summary_csv(summary)

    print("\n\n" + "=" * 100)
    print("FINAL PATHVQA FEDLITE-STYLE SPLITFED RESULTS")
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
    print("\nClient Test Accuracy:")
    print(f"Client-1 : "
    f"{100.0 * client1_mean:.2f} "
    f"+/- "
    f"{100.0 * client1_std:.2f}%")
    print(f"Client-2 : "
    f"{100.0 * client2_mean:.2f} "
    f"+/- "
    f"{100.0 * client2_std:.2f}%")
    print(f"Client-3 : "
    f"{100.0 * client3_mean:.2f} "
    f"+/- "
    f"{100.0 * client3_std:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
    f"{visual_kib_mean:.4f} "
    f"+/- "
    f"{visual_kib_std:.4f}")
    print(f"Total KiB/sample  : "
    f"{total_kib_mean:.4f} "
    f"+/- "
    f"{total_kib_std:.4f}")
    print(f"Visual reduction  : "
    f"{visual_reduction_mean:.2f}% "
    f"+/- "
    f"{visual_reduction_std:.2f}")
    print(f"Compression ratio : "
    f"{compression_ratio_mean:.2f}x "
    f"+/- "
    f"{compression_ratio_std:.2f}")
    print(f"Quantization MSE  : "
    f"{quantization_mse_mean:.6f} "
    f"+/- "
    f"{quantization_mse_std:.6f}")
    print("\n" + "=" * 76)
    print("PAPER-READY RESULTS")
    print("=" * 76)
    print("FedLite-style SplitFed Val Acc.  : "
    f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("FedLite-style SplitFed Test Acc. : "
    f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("Visual communication              : "
    f"{visual_kib_mean:.4f} KiB/sample")
    print("Total communication               : "
    f"{total_kib_mean:.4f} KiB/sample")
    print("Visual reduction                  : "
    f"{visual_reduction_mean:.2f}%")
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print(PARTITION_JSON)
    print("=" * 100 + "\n")

if __name__ == "__main__":
    main()
