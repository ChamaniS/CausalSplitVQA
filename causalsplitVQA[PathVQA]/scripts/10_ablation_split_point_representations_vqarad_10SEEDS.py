# ============================================================
# 10-SEED VERSION | MEAN +/- SAMPLE STD
# Seeds: 42..51
# Old-PyTorch compatible: no batch_first argument is used.
# ============================================================
# ============================================================
# VERIFIED OLD-PYTORCH COMPATIBLE VERSION
# IMPORTANT: THIS FILE CONTAINS NO "batch_first" ARGUMENT.
# Generated for PathVQA split-point ablation.
# ============================================================
# ============================================================
# 10_ablation_split_point_representations_PathVQA.py
#
# CausalSplit-VQA
# PathVQA 10-SEED ABLATION: WHAT SHOULD BE TRANSMITTED AT THE SPLIT POINT?
#
# Compares:
#   1) Full features          : Z_full [196, 384]
#   2) Random features        : K random ViT tokens [K, 384]
#   3) Grounding features     : top-K grounded ViT tokens [K, 384]
#   4) Compression bottleneck : learned NON-CAUSAL autoencoding bottleneck [K, 384]
#   5) Proposed CausalSplit-VQA: learned MCSR Z_min [K, 384]
#
# IMPORTANT FAIRNESS RULE:
#   Random, Grounding, Compression, and Proposed all transmit exactly
#   K x 384 visual values, where K is read from the trained MCSR checkpoint.
#
# For every method, the SAME:
#   - PathVQA train / validation / test split
#   - 3-client image-level visual-cluster partition
#   - question embedding q
#   - server architecture
#   - SplitFed training schedule
#   - weighted FedAvg
#   - CE loss
# are used.
#
# Outputs:
#   - test/validation VQA accuracy
#   - per-client test accuracy
#   - visual payload per sample
#   - total split payload per sample = visual representation + q
#   - visual-payload reduction vs full Z
#   - total-payload reduction vs full Z
#   - estimated activation uplink per local epoch / global round / full run
#   - CSV + JSON summary
#
# Compression baseline:
#   A small NON-CAUSAL token autoencoder is trained ONLY to reconstruct Z_full.
#   It does NOT use labels, grounding, counterfactuals, or VQA loss.
#   Its K latent tokens are then frozen and transmitted to the server.
#
# NOTE:
#   This script imports your existing PathVQA SplitFed script for dataset, visual-client partition, Stage-4 paths, and server utilities.
# ============================================================
import sys
import json
import csv
import math
import copy
import random
import importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_SPLITFED_CANDIDATES = [SCRIPT_DIR / "7_SplitFed_3client_CE.py", ]
BASE_SPLITFED_SCRIPT = None
for p in BASE_SPLITFED_CANDIDATES:
    if p.exists():
        BASE_SPLITFED_SCRIPT = p
        break
if BASE_SPLITFED_SCRIPT is None:
    BASE_SPLITFED_SCRIPT = BASE_SPLITFED_CANDIDATES[0]

SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(SEED, SEED + NUM_SEEDS))
RETRAIN_COMPRESSOR_PER_SEED = True
ACTIVE_SEED = SEED
FEATURE_BATCH_SIZE = 4
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
NUM_WORKERS = 0
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 7
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 256
DROPOUT = 0.10

INITIALIZE_SERVER_FROM_PROXY = True
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3"]
METHOD_ORDER = ["Full features", "Random features", "Grounding features", "Compression bottleneck",
                "Proposed CausalSplit-VQA", ]

COMPRESSOR_EPOCHS = 40
COMPRESSOR_PATIENCE = 6
COMPRESSOR_LR = 2e-4
COMPRESSOR_WEIGHT_DECAY = 1e-5
COMPRESSOR_HIDDEN_DIM = 256
COMPRESSOR_HEADS = 4
COMPRESSOR_DROPOUT = 0.10
BYTES_PER_FLOAT = 4

REUSE_EXISTING_METHOD_CHECKPOINTS = False
REUSE_EXISTING_COMPRESSOR = False
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def set_global_seed(seed):
    """Set all RNGs used by this experiment."""
    global ACTIVE_SEED
    ACTIVE_SEED = int(seed)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_load(path, device="cpu"):
    return torch.load(str(path), map_location=device)

def format_bytes(num_bytes):
    x = float(num_bytes)
    if x < 1024:
        return f"{x:.1f} B"
    if x < 1024 ** 2:
        return f"{x / 1024:.2f} KiB"
    if x < 1024 ** 3:
        return f"{x / (1024 ** 2):.2f} MiB"
    return f"{x / (1024 ** 3):.2f} GiB"

def sanitize_name(name):
    return (name.lower().replace(" ", "_").replace("-", "_").replace("/", "_"))

class RawFeatureDataset(Dataset):
    """
    Stores all frozen features needed to construct every ablation
    representation.
    Client labels are assigned AFTER all frozen features are cached:
      - train images: K-Means fit on unique train-image ViT features
      - validation/test images: nearest TRAIN centroid
    All QA pairs associated with one image therefore stay in one client.
    """
    def __init__(self, z_full, q, grounding, z_min, labels, image_ids, questions, dataset_indices, ):
        self.z_full = z_full
        self.q = q
        self.grounding = grounding
        self.z_min = z_min
        self.labels = labels
        self.image_ids = list(image_ids)
        self.questions = list(questions)
        self.dataset_indices = list(dataset_indices)
        self.clients = [None for _ in range(len(self.image_ids))]
    def __len__(self):
        return int(self.labels.size(0))
    def __getitem__(self, idx, ):
        return {"z_full": self.z_full[idx],
            "q": self.q[idx],
            "grounding": self.grounding[idx],
            "z_min": self.z_min[idx],
            "label": self.labels[idx],
            "client": self.clients[idx],
            "image_id": self.image_ids[idx],
            "question": self.questions[idx],
            "dataset_index": int(self.dataset_indices[idx]), }
def raw_collate(batch, ):
    return {"z_full": torch.stack([x["z_full"] for x in batch]),
        "q": torch.stack([x["q"] for x in batch]),
        "grounding": torch.stack([x["grounding"] for x in batch]),
        "z_min": torch.stack([x["z_min"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(),
        "client": [x["client"] for x in batch],
        "image_id": [x["image_id"] for x in batch],
        "question": [x["question"] for x in batch],
        "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }

@torch.no_grad()
def precompute_all_features(split, base, s4, feature_model, mcsr, device, ):
    """
    Precompute Z_full, q, grounding scores, and proposed Z_min.
    PathVQA client labels are NOT inferred from client metadata.
    They are assigned later using train-image visual clustering.
    """
    dataset, loader = base.build_original_loader(s4, split, )
    z_full_all = []
    q_all = []
    grounding_all = []
    z_min_all = []
    labels_all = []
    image_ids_all = []
    questions_all = []
    dataset_indices_all = []
    print("\n" + "=" * 100)
    print(f"PRECOMPUTING ALL FROZEN FEATURES | {split.upper()}")
    print("=" * 100)
    feature_model.eval()
    mcsr.eval()
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1)
        questions = batch["question"]
        image_ids = batch["image_id"]
        dataset_indices = batch["dataset_index"]
        z_full, q, grounding = feature_model.extract(images, questions, )
        z_min, _ = mcsr(z_full, q, )
        # Normalize grounding shape to [B, N].
        if (grounding.dim() == 3 and grounding.size(-1) == 1):
            grounding = grounding.squeeze(-1)
        if grounding.dim() != 2:
            grounding = grounding.view(grounding.size(0), -1, )
        if grounding.size(1) != z_full.size(1):
            raise RuntimeError(f"Grounding/token mismatch: "
            f"grounding={tuple(grounding.shape)}, "
            f"Z={tuple(z_full.shape)}")
        z_full_all.append(z_full.detach().cpu())
        q_all.append(q.detach().cpu())
        grounding_all.append(grounding.detach().cpu())
        z_min_all.append(z_min.detach().cpu())
        labels_all.append(labels.detach().cpu())
        for b in range(len(questions)):
            image_ids_all.append(str(image_ids[b]))
            questions_all.append(str(questions[b]))
            dataset_indices_all.append(int(dataset_indices[b]))
        if (batch_idx + 1) % 25 == 0:
            done = sum(x.size(0) for x in z_full_all)
            print(f"  {done}/{len(dataset)}")
    cached = RawFeatureDataset(z_full=torch.cat(z_full_all, dim=0, ),
        q=torch.cat(q_all, dim=0, ),
        grounding=torch.cat(grounding_all, dim=0, ),
        z_min=torch.cat(z_min_all, dim=0, ),
        labels=torch.cat(labels_all, dim=0, ),
        image_ids=image_ids_all, questions=questions_all, dataset_indices=dataset_indices_all, )
    print(f"{split.upper()} cached QA pairs : "
    f"{len(cached)}")
    print(f"{split.upper()} unique images   : "
    f"{len(set(image_ids_all))}")
    return cached


def unique_image_matrix(raw_dataset, ):
    """
    Build one 384-D frozen-ViT descriptor per unique image.
    Z_full is question-independent. For every QA pair:
      image descriptor = mean over the 196 ViT patch tokens.
    Repeated descriptors from the same image are averaged.
    """
    sums = {}
    counts = {}
    for idx in range(len(raw_dataset)):
        image_id = raw_dataset.image_ids[idx]
        embedding = raw_dataset.z_full[idx].float().mean(dim=0)
        embedding = F.normalize(embedding, p=2, dim=0, )
        if image_id not in sums:
            sums[image_id] = embedding.clone()
            counts[image_id] = 1
        else:
            sums[image_id] += embedding
            counts[image_id] += 1
    image_ids = sorted(sums.keys())
    matrix = torch.stack([sums[image_id] / float(counts[image_id]) for image_id in image_ids], dim=0, )
    matrix = F.normalize(matrix, p=2, dim=-1, )
    return (image_ids, matrix.numpy(),)

def squared_euclidean_distance(x, centroids, ):
    return ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)

def initialize_kmeans_plus_plus(x, k, seed, ):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    if n < k:
        raise RuntimeError(f"Cannot create {k} clients from only "
        f"{n} unique train images.")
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

def fit_kmeans(x, k, seed, max_iter=100, tol=1e-6, ):
    centroids = initialize_kmeans_plus_plus(x, k, seed, )
    previous_labels = None
    for iteration in range(1, max_iter + 1, ):
        distance = squared_euclidean_distance(x, centroids, )
        labels = distance.argmin(axis=1)
        # Empty-cluster repair.
        for cluster_id in range(k):
            if not np.any(labels == cluster_id):
                assigned_distance = distance[np.arange(x.shape[0]), labels,]
                farthest_index = int(np.argmax(assigned_distance))
                labels[farthest_index] = cluster_id
        new_centroids = np.zeros_like(centroids)
        for cluster_id in range(k):
            members = x[labels == cluster_id]
            new_centroids[cluster_id] = members.mean(axis=0)
        norms = np.linalg.norm(new_centroids, axis=1, keepdims=True, )
        new_centroids = (new_centroids / np.maximum(norms, 1e-12, ))
        shift = float(np.sqrt(((new_centroids - centroids) ** 2).sum(axis=1)).max())
        same_labels = (previous_labels is not None and np.array_equal(labels, previous_labels, ))
        centroids = new_centroids
        if (shift <= tol or same_labels):
            print(f"K-Means converged at iteration "
            f"{iteration}.")
            break
        previous_labels = labels.copy()
    distance = squared_euclidean_distance(x, centroids, )
    labels = distance.argmin(axis=1)
    return (labels, centroids,)

def remap_clusters_by_size(labels, centroids, ):
    """
    Stable readable naming:
      Client-1 = largest train-image cluster
      Client-2 = second largest
      Client-3 = smallest
    """
    counts = Counter(int(value) for value in labels.tolist())
    old_ids = sorted(range(len(CLIENT_ORDER)), key=lambda cluster_id: (-counts[cluster_id], cluster_id,), )
    mapping = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    remapped_labels = np.asarray([mapping[int(label)] for label in labels], dtype=np.int64, )
    remapped_centroids = np.stack([centroids[old_id] for old_id in old_ids], axis=0, )
    return (remapped_labels, remapped_centroids,)

def fit_train_client_partition(train_raw, ):
    print("\n" + "=" * 100)
    print("FITTING PATHVQA 3-CLIENT VISUAL PARTITION")
    print("=" * 100)
    (image_ids, image_matrix,) = unique_image_matrix(train_raw)
    print("Unique train images:", len(image_ids), )
    print("Visual embedding shape:", image_matrix.shape, )
    (raw_labels, raw_centroids,) = fit_kmeans(image_matrix, k=len(CLIENT_ORDER), seed=42, )
    (labels, centroids,) = remap_clusters_by_size(raw_labels, raw_centroids, )
    image_to_client = {image_id: CLIENT_ORDER[int(label)] for image_id, label in zip(image_ids, labels.tolist(), )}
    return (image_to_client, centroids,)

def assign_raw_dataset_to_clients(raw_dataset, train_centroids, fixed_train_mapping=None, ):
    if fixed_train_mapping is not None:
        image_to_client = dict(fixed_train_mapping)
    else:
        (image_ids, matrix,) = unique_image_matrix(raw_dataset)
        distance = squared_euclidean_distance(matrix, train_centroids, )
        nearest = distance.argmin(axis=1)
        image_to_client = {image_id: CLIENT_ORDER[int(cluster_id)] for image_id, cluster_id in
        zip(image_ids, nearest.tolist(), )}
    client_indices = {client: [] for client in CLIENT_ORDER}
    for idx, image_id in enumerate(raw_dataset.image_ids):
        if image_id not in image_to_client:
            raise RuntimeError(f"No client assignment for image "
            f"'{image_id}'.")
        client = image_to_client[image_id]
        raw_dataset.clients[idx] = client
        client_indices[client].append(idx)
    return (client_indices, image_to_client,)

def print_client_partition(split_name, raw_dataset, client_indices, ):
    print(f"\n{split_name.upper()} VISUAL CLIENT PARTITION")
    print("-" * 90)
    image_sets = {}
    for client in CLIENT_ORDER:
        indices = client_indices[client]
        unique_images = {raw_dataset.image_ids[idx] for idx in indices}
        yes_count = sum(int(raw_dataset.labels[idx].item() == 1) for idx in indices)
        no_count = (len(indices) - yes_count)
        image_sets[client] = unique_images
        print(f"  {client:<9} | "
        f"QA={len(indices):5d} | "
        f"Images={len(unique_images):4d} | "
        f"YES={yes_count:5d} | "
        f"NO={no_count:5d}")
    for i in range(len(CLIENT_ORDER)):
        for j in range(i + 1, len(CLIENT_ORDER)):
            overlap = (image_sets[CLIENT_ORDER[i]] & image_sets[CLIENT_ORDER[j]])
            if overlap:
                raise RuntimeError(f"Image leakage between "
                f"{CLIENT_ORDER[i]} and "
                f"{CLIENT_ORDER[j]}.")
    print("  Image-disjoint check: PASSED")

class NonCausalCompressionAutoencoder(nn.Module):
    """
    Generic learned compression baseline.
    Encoder:
        K learned latent queries cross-attend to the 196 full ViT tokens.
    Decoder:
        196 learned reconstruction queries cross-attend to the K latents.
    Training objective:
        reconstruct Z_full only.
    It never sees:
        - VQA labels
        - grounding
        - counterfactual evidence
        - MCSR attention
        - causal losses
    Therefore this is a strong NON-CAUSAL learned bottleneck baseline
    with exactly the same transmitted tensor shape [K, 384] as MCSR.
    """
    def __init__(self, visual_dim, num_latents, hidden_dim=256, heads=4, dropout=0.10, num_source_tokens=196, ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("COMPRESSOR_HIDDEN_DIM must be divisible by COMPRESSOR_HEADS")
        self.visual_dim = int(visual_dim)
        self.num_latents = int(num_latents)
        self.hidden_dim = int(hidden_dim)
        self.num_source_tokens = int(num_source_tokens)
        self.in_proj = nn.Linear(visual_dim, hidden_dim, )
        self.latent_queries = nn.Parameter(torch.randn(num_latents, hidden_dim, ) * 0.02)
        # Use standard [sequence, batch, embedding] layout explicitly.
        # This is compatible with the older PyTorch version in grounded_gpu
        # and supports different query/key sequence lengths safely.
        self.encoder_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=heads, dropout=dropout, )
        self.encoder_norm1 = nn.LayerNorm(hidden_dim)
        self.encoder_ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), )
        self.encoder_norm2 = nn.LayerNorm(hidden_dim)
        # Return transmitted latents to the same 384-D feature space
        # used by all other methods.
        self.latent_out = nn.Linear(hidden_dim, visual_dim, )
        # Decoder is used ONLY to train the bottleneck.
        self.decoder_in = nn.Linear(visual_dim, hidden_dim, )
        self.reconstruction_queries = nn.Parameter(torch.randn(num_source_tokens, hidden_dim, ) * 0.02)
        # Same compatibility rule for the decoder.
        # Simple decoder (avoids MultiheadAttention compatibility issues)
        self.decoder_expand = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), )
        self.decoder_norm1 = nn.LayerNorm(hidden_dim)
        self.decoder_ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), )
        self.decoder_norm2 = nn.LayerNorm(hidden_dim)
        self.reconstruction_out = nn.Linear(hidden_dim, visual_dim, )
    def encode(self, z_full):
        b = z_full.size(0)
        source = self.in_proj(z_full)
        queries = self.latent_queries.unsqueeze(0).expand(b, -1, -1, )
        # [B,K,H] -> [K,B,H], [B,N,H] -> [N,B,H]
        q_seq = queries.transpose(0, 1).contiguous()
        s_seq = source.transpose(0, 1).contiguous()
        encoded_seq, _ = self.encoder_attn(query=q_seq, key=s_seq, value=s_seq, need_weights=False, )
        encoded = encoded_seq.transpose(0, 1).contiguous()
        encoded = self.encoder_norm1(encoded + queries)
        encoded = self.encoder_norm2(encoded + self.encoder_ffn(encoded))
        return self.latent_out(encoded)
    def decode(self, latents):
        b = latents.size(0)
        memory = self.decoder_in(latents)  # [B,K,H]
        pooled = memory.mean(dim=1, keepdim=True)  # [B,1,H]
        expanded = pooled.expand(b, self.num_source_tokens, self.hidden_dim)
        decoded = self.decoder_expand(expanded)
        decoded = self.decoder_norm1(decoded + expanded)
        decoded = self.decoder_norm2(decoded + self.decoder_ffn(decoded))
        return self.reconstruction_out(decoded)
    def forward(self, z_full):
        latents = self.encode(z_full)
        reconstruction = self.decode(latents)
        return latents, reconstruction

class FullZOnlyDataset(Dataset):
    def __init__(self, raw_dataset):
        self.raw = raw_dataset
    def __len__(self):
        return len(self.raw)
    def __getitem__(self, idx):
        return self.raw.z_full[idx]
def _collate_z(batch):
    return torch.stack(batch)

@torch.no_grad()
def validate_compressor(compressor, raw_dataset, device, ):
    loader = DataLoader(FullZOnlyDataset(raw_dataset), batch_size=TRAIN_BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=_collate_z, )
    compressor.eval()
    total_mse = 0.0
    total_samples = 0
    for z in loader:
        z = z.to(device)
        _, recon = compressor(z)
        loss = F.mse_loss(recon, z, reduction="mean", )
        bs = z.size(0)
        total_mse += float(loss.item()) * bs
        total_samples += bs
    return total_mse / max(total_samples, 1, )

def train_or_load_compressor(train_raw, val_raw, visual_dim, num_tokens, num_latents, checkpoint_path, device, ):
    compressor = NonCausalCompressionAutoencoder(visual_dim=visual_dim, num_latents=num_latents,
        hidden_dim=COMPRESSOR_HIDDEN_DIM, heads=COMPRESSOR_HEADS, dropout=COMPRESSOR_DROPOUT,
        num_source_tokens=num_tokens, ).to(device)
    if REUSE_EXISTING_COMPRESSOR and checkpoint_path.exists():
        print("\nLoading existing non-causal compression bottleneck:")
        print(checkpoint_path)
        ckpt = safe_load(checkpoint_path, device, )
        compressor.load_state_dict(ckpt["model_state_dict"], strict=True, )
        compressor.eval()
        return compressor
    print("\n" + "=" * 100)
    print("TRAINING NON-CAUSAL COMPRESSION BOTTLENECK")
    print("Objective: reconstruct full Z only; NO VQA / grounding / causal supervision")
    print("=" * 100)
    loader = DataLoader(FullZOnlyDataset(train_raw), batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=_collate_z, )
    optimizer = torch.optim.AdamW(compressor.parameters(), lr=COMPRESSOR_LR, weight_decay=COMPRESSOR_WEIGHT_DECAY, )
    best_val = float("inf")
    best_epoch = -1
    stale = 0
    for epoch in range(1, COMPRESSOR_EPOCHS + 1, ):
        compressor.train()
        train_sum = 0.0
        train_n = 0
        for z in loader:
            z = z.to(device)
            _, recon = compressor(z)
            loss = F.mse_loss(recon, z, )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(compressor.parameters(), 5.0, )
            optimizer.step()
            bs = z.size(0)
            train_sum += float(loss.item()) * bs
            train_n += bs
        train_loss = train_sum / max(train_n, 1, )
        val_loss = validate_compressor(compressor, val_raw, device, )
        print(f"Epoch {epoch:03d} | "
        f"train MSE={train_loss:.6f} | "
        f"val MSE={val_loss:.6f}")
        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_epoch = epoch
            stale = 0
            torch.save({"model_state_dict": compressor.state_dict(),
                "best_val_mse": best_val,
                "best_epoch": best_epoch,
                "num_latents": num_latents,
                "visual_dim": visual_dim,
                "num_source_tokens": num_tokens,
                "baseline": "non_causal_Z_autoencoder", }, str(checkpoint_path), )
        else:
            stale += 1
        if stale >= COMPRESSOR_PATIENCE:
            print("Compression bottleneck early stopping.")
            break
    best = safe_load(checkpoint_path, device, )
    compressor.load_state_dict(best["model_state_dict"], strict=True, )
    compressor.eval()
    print(f"Best compression epoch={best['best_epoch']} | "
    f"val MSE={best['best_val_mse']:.6f}")
    return compressor


def deterministic_random_indices(dataset_indices, num_source_tokens, k, device, ):
    """
    Generate deterministic sample-specific random token indices.
    This avoids accidentally favoring the same anatomical positions
    for every sample while remaining exactly reproducible.
    """
    rows = []
    for dataset_index in dataset_indices.detach().cpu().tolist():
        g = torch.Generator()
        g.manual_seed(ACTIVE_SEED * 1000003 + int(dataset_index))
        perm = torch.randperm(num_source_tokens, generator=g, )[:k]
        rows.append(perm)
    return torch.stack(rows, dim=0, ).to(device)
def gather_tokens(z_full, token_indices, ):
    """
    z_full       : [B,N,D]
    token_indices: [B,K]
    """
    gather_idx = token_indices.unsqueeze(-1).expand(-1, -1, z_full.size(-1), )
    return torch.gather(z_full, dim=1, index=gather_idx, )

@torch.no_grad()
def construct_representation(method, batch, compressor, k, device, ):
    z_full = batch["z_full"].to(device)
    grounding = batch["grounding"].to(device)
    z_min = batch["z_min"].to(device)
    dataset_indices = batch["dataset_index"].to(device)
    if method == "Full features":
        return z_full
    if method == "Random features":
        indices = deterministic_random_indices(dataset_indices=dataset_indices, num_source_tokens=z_full.size(1), k=k,
            device=device, )
        return gather_tokens(z_full, indices, )
    if method == "Grounding features":
        topk_idx = torch.topk(grounding, k=k, dim=1, largest=True, sorted=True, ).indices
        return gather_tokens(z_full, topk_idx, )
    if method == "Compression bottleneck":
        if compressor is None:
            raise RuntimeError("Compression method requested but compressor is None.")
        return compressor.encode(z_full)
    if method == "Proposed CausalSplit-VQA":
        return z_min
    raise ValueError(f"Unknown ablation method: {method}")


class MethodDataset(Dataset):
    def __init__(self, representation, q, labels, clients, dataset_indices, ):
        self.representation = representation
        self.q = q
        self.labels = labels
        self.clients = list(clients)
        self.dataset_indices = list(dataset_indices)
    def __len__(self):
        return int(self.labels.size(0))
    def __getitem__(self, idx):
        return {"representation": self.representation[idx],
            "q": self.q[idx],
            "label": self.labels[idx],
            "client": self.clients[idx],
            "dataset_index": int(self.dataset_indices[idx]), }
class MethodSubset(Dataset):
    def __init__(self, parent, indices):
        self.parent = parent
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        return self.parent[self.indices[idx]]
def method_collate(batch):
    return {"representation": torch.stack([x["representation"] for x in batch]),
        "q": torch.stack([x["q"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(),
        "client": [x["client"] for x in batch],
        "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }
@torch.no_grad()
def build_method_dataset(method, raw_dataset, compressor, k, device, ):
    loader = DataLoader(raw_dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=raw_collate, )
    rep_all = []
    if compressor is not None:
        compressor.eval()
    for batch in loader:
        rep = construct_representation(method=method, batch=batch, compressor=compressor, k=k, device=device, )
        rep_all.append(rep.detach().cpu())
    representation = torch.cat(rep_all, dim=0, )
    return MethodDataset(representation=representation, q=raw_dataset.q, labels=raw_dataset.labels,
        clients=raw_dataset.clients, dataset_indices=raw_dataset.dataset_indices, )

def build_server(base, s4, visual_dim, question_dim, dropout, device, ):
    """
    Build the PathVQA server with the same architecture used
    by the PathVQA proxy and CE SplitFed experiments.
    The imported base SplitFed module does not define
    SplitFedMinimalServerVQA, so we directly use
    s4.QuestionConditionedProxy here.
    """
    server = s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES, ).to(device)
    if INITIALIZE_SERVER_FROM_PROXY:
        s4.load_proxy_checkpoint(server, s4.PROXY_CHECKPOINT, device, )
    return server

def train_local_server(global_server, client_dataset, base, s4, visual_dim, question_dim, dropout, device,
        client_seed, ):
    torch.manual_seed(client_seed)
    local_server = s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim,
        hidden_dim=SERVER_HIDDEN_DIM, num_classes=s4.NUM_CLASSES, ).to(device)
    local_server.load_state_dict(copy.deepcopy(global_server.state_dict()), strict=True, )
    optimizer = torch.optim.AdamW(local_server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(client_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=method_collate, )
    local_server.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    for _ in range(LOCAL_EPOCHS):
        for batch in loader:
            rep = batch["representation"].to(device)
            q = batch["q"].to(device)
            labels = batch["label"].to(device)
            logits = local_server(rep, q, )
            loss = criterion(logits, labels, )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_server.parameters(), 5.0, )
            optimizer.step()
            pred = logits.argmax(dim=-1)
            bs = labels.size(0)
            loss_sum += float(loss.item()) * bs
            correct += int((pred == labels).sum().item())
            count += bs
    state_cpu = {k: v.detach().cpu().clone()
        for k, v in local_server.state_dict().items()}
    metrics = {"loss": loss_sum / max(count, 1, ),
        "accuracy": correct / max(count, 1, ),
        "num_examples": len(client_dataset), }
    del local_server
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state_cpu, metrics

@torch.no_grad()
def evaluate_server(server, dataset, device, ):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=method_collate, )
    criterion = nn.CrossEntropyLoss()
    server.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    per_client = {c: {"correct": 0, "count": 0, } for c in CLIENT_ORDER}
    for batch in loader:
        rep = batch["representation"].to(device)
        q = batch["q"].to(device)
        labels = batch["label"].to(device)
        clients = batch["client"]
        logits = server(rep, q, )
        loss = criterion(logits, labels, )
        pred = logits.argmax(dim=-1)
        bs = labels.size(0)
        loss_sum += float(loss.item()) * bs
        correct += int((pred == labels).sum().item())
        count += bs
        for b in range(bs):
            client = clients[b]
            per_client[client]["count"] += 1
            if int(pred[b].item()) == int(labels[b].item()):
                per_client[client]["correct"] += 1
    client_metrics = {}
    for client in CLIENT_ORDER:
        n = per_client[client]["count"]
        c = per_client[client]["correct"]
        client_metrics[client] = {"num_samples": int(n),
            "accuracy": float(c / n if n > 0 else 0.0), }
    return {"loss": loss_sum / max(count, 1, ),
        "accuracy": correct / max(count, 1, ),
        "num_samples": int(count),
        "per_client": client_metrics, }

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    """Sample-weighted FedAvg implemented locally."""
    if len(local_state_dicts) == 0:
        raise RuntimeError("No local states supplied to FedAvg.")
    if len(local_state_dicts) != len(local_sample_counts):
        raise RuntimeError("State/count length mismatch in FedAvg.")
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero samples.")
    reference = local_state_dicts[0]
    averaged = {}
    for key, tensor in reference.items():
        if not torch.is_floating_point(tensor):
            averaged[key] = tensor.clone()
            continue
        value = torch.zeros_like(tensor)
        for state_dict, sample_count in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(sample_count) / total_samples)
            value += (state_dict[key] * weight)
        averaged[key] = value
    return averaged

def run_splitfed_for_method(method, train_dataset, val_dataset, test_dataset, train_client_indices, base, s4,
        visual_dim, question_dim, dropout, output_dir, device, run_seed, ):
    print("\n" + "#" * 112)
    print(f"ABLATION METHOD: {method}")
    print("#" * 112)
    print(f"Run seed: {run_seed}")
    # Re-seed immediately before server construction. This prevents RNG
    # consumption by representation/compressor code from changing the
    # SplitFed initialization for a given seed.
    set_global_seed(run_seed)
    method_dir = (output_dir / sanitize_name(method))
    method_dir.mkdir(parents=True, exist_ok=True, )
    best_path = (method_dir / "best_global_server.pth")
    global_server = build_server(base=base, s4=s4, visual_dim=visual_dim, question_dim=question_dim, dropout=dropout,
        device=device, )
    if REUSE_EXISTING_METHOD_CHECKPOINTS and best_path.exists():
        print("Loading existing method server:", best_path, )
        ckpt = safe_load(best_path, device, )
        global_server.load_state_dict(ckpt["model_state_dict"], strict=True, )
        best_round = int(ckpt.get("best_round", -1, ))
        best_val_acc = float(ckpt.get("best_val_accuracy", 0.0, ))
        val_metrics = evaluate_server(global_server, val_dataset, device, )
        test_metrics = evaluate_server(global_server, test_dataset, device, )
        return {"best_round": best_round,
            "best_validation_accuracy": best_val_acc,
            "validation": val_metrics,
            "test": test_metrics,
            "checkpoint": str(best_path), }
    client_train_datasets = {}
    for client in CLIENT_ORDER:
        indices = train_client_indices[client]
        client_train_datasets[client] = MethodSubset(train_dataset, indices, )
    initial_val = evaluate_server(global_server, val_dataset, device, )
    print(f"Initial validation accuracy: "
    f"{initial_val['accuracy']:.4f}")
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_round = -1
    stale = 0
    history = []
    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "-" * 112)
        print(f"{method} | GLOBAL ROUND "
        f"{round_idx}/{NUM_ROUNDS}")
        print("-" * 112)
        local_states = []
        local_counts = []
        local_metrics = {}
        for client_idx, client in enumerate(CLIENT_ORDER):
            state, metrics = train_local_server(global_server=global_server,
                client_dataset=client_train_datasets[client], base=base, s4=s4, visual_dim=visual_dim,
                question_dim=question_dim, dropout=dropout, device=device,
                client_seed=(int(run_seed) + round_idx * 100 + client_idx), )
            local_states.append(state)
            local_counts.append(len(client_train_datasets[client]))
            local_metrics[client] = metrics
            print(f"  {client:<8} "
            f"local acc={metrics['accuracy']:.4f} "
            f"loss={metrics['loss']:.5f} "
            f"N={metrics['num_examples']}")
        aggregated = weighted_fedavg(local_states, local_counts, )
        global_server.load_state_dict(aggregated, strict=True, )
        val_metrics = evaluate_server(global_server, val_dataset, device, )
        print(f"  Validation acc="
        f"{val_metrics['accuracy']:.4f} "
        f"loss={val_metrics['loss']:.5f}")
        history.append({"round": int(round_idx),
            "validation": val_metrics,
            "local": local_metrics, })
        improved = (val_metrics["accuracy"] > best_val_acc + 1e-8)
        tied_better_loss = (abs(val_metrics["accuracy"] - best_val_acc) <= 1e-8 and val_metrics["loss"] < best_val_loss)
        if improved or tied_better_loss:
            best_val_acc = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_idx)
            stale = 0
            torch.save({"method": method,
                "best_round": best_round,
                "best_val_accuracy": best_val_acc,
                "best_val_loss": best_val_loss,
                "model_state_dict": global_server.state_dict(), }, str(best_path), )
        else:
            stale += 1
        if stale >= EARLY_STOPPING_PATIENCE:
            print("Early stopping SplitFed rounds.")
            break
    best = safe_load(best_path, device, )
    global_server.load_state_dict(best["model_state_dict"], strict=True, )
    val_metrics = evaluate_server(global_server, val_dataset, device, )
    test_metrics = evaluate_server(global_server, test_dataset, device, )
    print("\n" + "=" * 90)
    print(f"FINAL | {method}")
    print("=" * 90)
    print(f"Best round      : "
    f"{best['best_round']}")
    print(f"Validation acc  : "
    f"{val_metrics['accuracy']:.4f}")
    print(f"Test acc        : "
    f"{test_metrics['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  Test {client:<8}: "
        f"{test_metrics['per_client'][client]['accuracy']:.4f} "
        f"(N={test_metrics['per_client'][client]['num_samples']})")
    history_path = (method_dir / "training_history.json")
    with open(history_path, "w", encoding="utf-8", ) as f:
        json.dump(history, f, indent=2, )
    return {"best_round": int(best["best_round"]),
        "best_validation_accuracy": float(val_metrics["accuracy"]),
        "validation": val_metrics,
        "test": test_metrics,
        "checkpoint": str(best_path),
        "history": str(history_path), }


def communication_profile(num_visual_tokens, visual_dim, question_dim, num_train_samples, full_visual_tokens, ):
    visual_values = (int(num_visual_tokens) * int(visual_dim))
    q_values = int(question_dim)
    visual_bytes = (visual_values * BYTES_PER_FLOAT)
    q_bytes = (q_values * BYTES_PER_FLOAT)
    total_bytes = (visual_bytes + q_bytes)
    full_visual_bytes = (int(full_visual_tokens) * int(visual_dim) * BYTES_PER_FLOAT)
    full_total_bytes = (full_visual_bytes + q_bytes)
    visual_reduction = (1.0 - visual_bytes / full_visual_bytes)
    total_reduction = (1.0 - total_bytes / full_total_bytes)
    compression_ratio_visual = (full_visual_bytes / visual_bytes)
    # Because LOCAL_EPOCHS repeats local batches, nominal activation
    # traffic repeats once per local epoch.
    per_local_epoch = (total_bytes * int(num_train_samples))
    per_global_round = (per_local_epoch * LOCAL_EPOCHS)
    full_training_run = (per_global_round * NUM_ROUNDS)
    return {"num_visual_tokens": int(num_visual_tokens),
        "visual_dim": int(visual_dim),
        "question_dim": int(question_dim),
        "float_bytes": int(BYTES_PER_FLOAT),
        "visual_values_per_sample": int(visual_values),
        "visual_payload_bytes_per_sample": int(visual_bytes),
        "visual_payload_kib_per_sample": float(visual_bytes / 1024),
        "question_payload_bytes_per_sample": int(q_bytes),
        "question_payload_kib_per_sample": float(q_bytes / 1024),
        "total_split_payload_bytes_per_sample": int(total_bytes),
        "total_split_payload_kib_per_sample": float(total_bytes / 1024),
        "visual_payload_reduction_vs_full_percent": float(visual_reduction * 100.0),
        "total_payload_reduction_vs_full_percent": float(total_reduction * 100.0),
        "visual_compression_ratio_vs_full": float(compression_ratio_visual),
        "nominal_activation_uplink_bytes_per_local_epoch": int(per_local_epoch),
        "nominal_activation_uplink_mib_per_local_epoch": float(per_local_epoch / (1024 ** 2)),
        "nominal_activation_uplink_bytes_per_global_round": int(per_global_round),
        "nominal_activation_uplink_mib_per_global_round": float(per_global_round / (1024 ** 2)),
        "nominal_activation_uplink_bytes_full_training": int(full_training_run),
        "nominal_activation_uplink_gib_full_training": float(full_training_run / (1024 ** 3)), }


def save_summary_csv(results, path, ):
    fields = ["Method", "Num visual tokens", "Representation shape", "Validation accuracy", "Test accuracy",
        "Client-1 test accuracy", "Client-2 test accuracy", "Client-3 test accuracy", "Visual payload KiB/sample",
        "Question payload KiB/sample", "Total split payload KiB/sample", "Visual payload reduction vs full (%)",
        "Total payload reduction vs full (%)", "Visual compression ratio vs full", "Activation uplink MiB/local epoch",
        "Activation uplink MiB/global round", "Activation uplink GiB/full run", "Best round", ]
    with open(path, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for method in METHOD_ORDER:
            r = results["methods"][method]
            c = r["communication"]
            t = r["splitfed"]["test"]
            writer.writerow({"Method": method,
                "Num visual tokens": c["num_visual_tokens"],
                "Representation shape": str(r["representation_shape"]),
                "Validation accuracy": r["splitfed"]["validation"]["accuracy"],
                "Test accuracy": t["accuracy"],
                "Client-1 test accuracy": t["per_client"]["Client-1"]["accuracy"],
                "Client-2 test accuracy": t["per_client"]["Client-2"]["accuracy"],
                "Client-3 test accuracy": t["per_client"]["Client-3"]["accuracy"],
                "Visual payload KiB/sample": c["visual_payload_kib_per_sample"],
                "Question payload KiB/sample": c["question_payload_kib_per_sample"],
                "Total split payload KiB/sample": c["total_split_payload_kib_per_sample"],
                "Visual payload reduction vs full (%)": c["visual_payload_reduction_vs_full_percent"],
                "Total payload reduction vs full (%)": c["total_payload_reduction_vs_full_percent"],
                "Visual compression ratio vs full": c["visual_compression_ratio_vs_full"],
                "Activation uplink MiB/local epoch": c["nominal_activation_uplink_mib_per_local_epoch"],
                "Activation uplink MiB/global round": c["nominal_activation_uplink_mib_per_global_round"],
                "Activation uplink GiB/full run": c["nominal_activation_uplink_gib_full_training"],
                "Best round": r["splitfed"]["best_round"], })

def print_final_table(results, ):
    print("\n" + "=" * 160)
    print("FINAL PATHVQA SPLIT-POINT ABLATION")
    print("=" * 160)
    header = (f"{'Method':<28}"
              f"{'Tokens':>8}"
              f"{'Test Acc':>12}"
              f"{'Visual KiB':>13}"
              f"{'Total KiB':>12}"
              f"{'Visual Red.':>13}"
              f"{'Total Red.':>12}"
              f"{'Client-1':>10}"
              f"{'Client-2':>10}"
              f"{'Client-3':>10}")
    print(header)
    print("-" * len(header))
    for method in METHOD_ORDER:
        r = results["methods"][method]
        c = r["communication"]
        t = r["splitfed"]["test"]
        print(f"{method:<28}"
        f"{c['num_visual_tokens']:>8d}"
        f"{100 * t['accuracy']:>11.2f}%"
        f"{c['visual_payload_kib_per_sample']:>13.2f}"
        f"{c['total_split_payload_kib_per_sample']:>12.2f}"
        f"{c['visual_payload_reduction_vs_full_percent']:>12.2f}%"
        f"{c['total_payload_reduction_vs_full_percent']:>11.2f}%"
        f"{100 * t['per_client']['Client-1']['accuracy']:>8.2f}%"
        f"{100 * t['per_client']['Client-2']['accuracy']:>8.2f}%"
        f"{100 * t['per_client']['Client-3']['accuracy']:>8.2f}%")
    print("=" * 160)


def mean_std(values):
    """Return arithmetic mean and sample standard deviation (ddof=1)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))
def aggregate_multiseed_results(all_runs):
    """
    Aggregate validation/test accuracy and per-client test accuracy
    across independent seeds. Communication is deterministic and is
    copied from the first run.
    """
    aggregate = {"num_seeds": len(all_runs), "seeds": [int(r["seed"]) for r in all_runs], "methods": {}, }
    for method in METHOD_ORDER:
        val_acc = [r["methods"][method]["splitfed"]["validation"]["accuracy"] for r in all_runs]
        test_acc = [r["methods"][method]["splitfed"]["test"]["accuracy"] for r in all_runs]
        best_rounds = [r["methods"][method]["splitfed"]["best_round"] for r in all_runs]
        val_mean, val_std = mean_std(val_acc)
        test_mean, test_std = mean_std(test_acc)
        round_mean, round_std = mean_std(best_rounds)
        per_client = {}
        for client in CLIENT_ORDER:
            vals = [r["methods"][method]["splitfed"]["test"]["per_client"][client]["accuracy"] for r in all_runs]
            m, s = mean_std(vals)
            per_client[client] = {"mean": m, "std": s, "values": [float(x) for x in vals], }
        first_method = all_runs[0]["methods"][method]
        aggregate["methods"][method] = {"representation_shape": first_method["representation_shape"],
            "communication": first_method["communication"],
            "validation_accuracy": {"mean": val_mean, "std": val_std, "values": [float(x) for x in val_acc], },
            "test_accuracy": {"mean": test_mean, "std": test_std, "values": [float(x) for x in test_acc], },
            "best_round": {"mean": round_mean, "std": round_std, "values": [int(x) for x in best_rounds], },
            "per_client_test_accuracy": per_client, }
    return aggregate
def save_multiseed_summary_csv(aggregate, path):
    fields = ["Method", "Seeds", "Num visual tokens", "Representation shape", "Validation accuracy mean",
        "Validation accuracy std", "Test accuracy mean", "Test accuracy std", "Client-1 test accuracy mean",
        "Client-1 test accuracy std", "Client-2 test accuracy mean", "Client-2 test accuracy std",
        "Client-3 test accuracy mean", "Client-3 test accuracy std", "Visual payload KiB/sample",
        "Question payload KiB/sample", "Total split payload KiB/sample", "Visual payload reduction vs full (%)",
        "Total payload reduction vs full (%)", "Visual compression ratio vs full", "Best round mean",
        "Best round std", ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for method in METHOD_ORDER:
            r = aggregate["methods"][method]
            c = r["communication"]
            writer.writerow({"Method": method, "Seeds": ",".join(str(x) for x in aggregate["seeds"]),
                "Num visual tokens": c["num_visual_tokens"], "Representation shape": str(r["representation_shape"]),
                "Validation accuracy mean": r["validation_accuracy"]["mean"],
                "Validation accuracy std": r["validation_accuracy"]["std"],
                "Test accuracy mean": r["test_accuracy"]["mean"], "Test accuracy std": r["test_accuracy"]["std"],
                "Client-1 test accuracy mean": r["per_client_test_accuracy"]["Client-1"]["mean"],
                "Client-1 test accuracy std": r["per_client_test_accuracy"]["Client-1"]["std"],
                "Client-2 test accuracy mean": r["per_client_test_accuracy"]["Client-2"]["mean"],
                "Client-2 test accuracy std": r["per_client_test_accuracy"]["Client-2"]["std"],
                "Client-3 test accuracy mean": r["per_client_test_accuracy"]["Client-3"]["mean"],
                "Client-3 test accuracy std": r["per_client_test_accuracy"]["Client-3"]["std"],
                "Visual payload KiB/sample": c["visual_payload_kib_per_sample"],
                "Question payload KiB/sample": c["question_payload_kib_per_sample"],
                "Total split payload KiB/sample": c["total_split_payload_kib_per_sample"],
                "Visual payload reduction vs full (%)": c["visual_payload_reduction_vs_full_percent"],
                "Total payload reduction vs full (%)": c["total_payload_reduction_vs_full_percent"],
                "Visual compression ratio vs full": c["visual_compression_ratio_vs_full"],
                "Best round mean": r["best_round"]["mean"], "Best round std": r["best_round"]["std"], })

def print_multiseed_table(aggregate):
    print("\n" + "=" * 190)
    print(f"FINAL PATHVQA SPLIT-POINT ABLATION | "
    f"{aggregate['num_seeds']} SEEDS | MEAN +/- SAMPLE STD")
    print("=" * 190)
    header = (f"{'Method':<28}"
              f"{'Tokens':>8}"
              f"{'Val Acc mean+/-std':>24}"
              f"{'Test Acc mean+/-std':>24}"
              f"{'Visual KiB':>13}"
              f"{'Total KiB':>12}"
              f"{'Visual Red.':>13}"
              f"{'Client-1 mean+/-std':>20}"
              f"{'Client-2 mean+/-std':>20}"
              f"{'Client-3 mean+/-std':>20}")
    print(header)
    print("-" * len(header))
    for method in METHOD_ORDER:
        r = aggregate["methods"][method]
        c = r["communication"]
        vm = 100.0 * r["validation_accuracy"]["mean"]
        vs = 100.0 * r["validation_accuracy"]["std"]
        tm = 100.0 * r["test_accuracy"]["mean"]
        ts = 100.0 * r["test_accuracy"]["std"]
        mm = 100.0 * r["per_client_test_accuracy"]["Client-1"]["mean"]
        ms = 100.0 * r["per_client_test_accuracy"]["Client-1"]["std"]
        xm = 100.0 * r["per_client_test_accuracy"]["Client-2"]["mean"]
        xs = 100.0 * r["per_client_test_accuracy"]["Client-2"]["std"]
        om = 100.0 * r["per_client_test_accuracy"]["Client-3"]["mean"]
        os = 100.0 * r["per_client_test_accuracy"]["Client-3"]["std"]
        print(f"{method:<28}"
        f"{c['num_visual_tokens']:>8d}"
        f"{vm:>10.2f}+/-{vs:<8.2f}"
        f"{tm:>10.2f}+/-{ts:<8.2f}"
        f"{c['visual_payload_kib_per_sample']:>13.2f}"
        f"{c['total_split_payload_kib_per_sample']:>12.2f}"
        f"{c['visual_payload_reduction_vs_full_percent']:>12.2f}%"
        f"{mm:>8.2f}+/-{ms:<7.2f}"
        f"{xm:>8.2f}+/-{xs:<7.2f}"
        f"{om:>8.2f}+/-{os:<7.2f}")
    print("=" * 190)
    print("NOTE: std is the sample standard deviation across seeds (ddof=1).")


def main():
    print("\n" + "=" * 120)
    print("CAUSALSPLIT-VQA | PATHVQA SPLIT-POINT ABLATION")
    print("Full Z vs Random-K vs Grounding-K vs Non-Causal Bottleneck-K vs Proposed MCSR-K")
    print("=" * 120)
    if not BASE_SPLITFED_SCRIPT.exists():
        raise FileNotFoundError("Could not find your PathVQA SplitFed script.\nTried:\n" + "\n".join(
            str(p) for p in BASE_SPLITFED_CANDIDATES))
    base = load_module("causalsplit_pathvqa_splitfed_base", BASE_SPLITFED_SCRIPT, )
    project_root = base.PROJECT_ROOT
    output_dir = (project_root / "step10_pathvqa_split_point_ablation")
    output_dir.mkdir(parents=True, exist_ok=True, )
    compressor_path = (output_dir / "noncausal_compression_bottleneck_best.pth")
    results_path = (output_dir / "pathvqa_split_point_ablation_results.json")
    csv_path = (output_dir / "pathvqa_split_point_ablation_summary.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, )
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), )
    print("Base SplitFed script:", BASE_SPLITFED_SCRIPT, )
    print("Stage-4 script:", base.STAGE4_SCRIPT, )
    print("MCSR checkpoint:", base.MCSR_CHECKPOINT, )


    s4 = base.load_python_module("causalsplit_stage4_ablation", base.STAGE4_SCRIPT, )
    mcsr_ckpt = base.safe_torch_load(base.MCSR_CHECKPOINT, device, )
    if mcsr_ckpt.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("Expected architecture='latent_mcsr' in the MCSR checkpoint.")
    k = int(mcsr_ckpt["num_latents"])
    config = mcsr_ckpt.get("model_config", {}, )
    visual_dim_ckpt = int(config.get("visual_dim", 384, ))
    question_dim_ckpt = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    mcsr_dropout = float(config.get("dropout", DROPOUT, ))
    print(f"\nMatched compressed-token budget K={k}")

    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: {visual_dim} vs {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: {question_dim} vs {question_dim_ckpt}")

    mcsr = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=k,
        num_heads=num_heads, dropout=mcsr_dropout, ).to(device)
    mcsr.load_state_dict(mcsr_ckpt["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    train_raw = precompute_all_features("train", base, s4, feature_model, mcsr, device, )
    val_raw = precompute_all_features("validation", base, s4, feature_model, mcsr, device, )
    test_raw = precompute_all_features("test", base, s4, feature_model, mcsr, device, )

    (train_image_to_client, train_centroids,) = fit_train_client_partition(train_raw)
    (train_client_indices, train_image_to_client,) = assign_raw_dataset_to_clients(train_raw, train_centroids,
        fixed_train_mapping=train_image_to_client, )
    (val_client_indices, val_image_to_client,) = assign_raw_dataset_to_clients(val_raw, train_centroids,
        fixed_train_mapping=None, )
    (test_client_indices, test_image_to_client,) = assign_raw_dataset_to_clients(test_raw, train_centroids,
        fixed_train_mapping=None, )
    print_client_partition("train", train_raw, train_client_indices, )
    print_client_partition("validation", val_raw, val_client_indices, )
    print_client_partition("test", test_raw, test_client_indices, )
    partition_path = (
            project_root / "step10_pathvqa_split_point_ablation_10seeds" / "pathvqa_3client_visual_partition.json")
    partition_path.parent.mkdir(parents=True, exist_ok=True, )
    with open(partition_path, "w", encoding="utf-8", ) as f:
        json.dump({"dataset": "PathVQA",
            "partition_method": "image_level_frozen_vit_kmeans",
            "fit_on": "unique_train_images_only",
            "validation_test_assignment": "nearest_train_centroid",
            "clients": CLIENT_ORDER,
            "train_image_to_client": train_image_to_client,
            "validation_image_to_client": val_image_to_client,
            "test_image_to_client": test_image_to_client, }, f, indent=2, )
    num_source_tokens = int(train_raw.z_full.size(1))
    print(f"\nFull Z shape      : [{num_source_tokens}, {visual_dim}]")
    print(f"Matched K methods : [{k}, {visual_dim}]")
    if k > num_source_tokens:
        raise RuntimeError(f"K={k} cannot exceed N={num_source_tokens}.")
    # --------------------------------------------------------
    # We no longer need image/question encoders during SplitFed.
    # The frozen features Z_full, q, grounding, and proposed Z_min
    # were computed once above and are identical for every seed.
    # --------------------------------------------------------
    del feature_model, mcsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("\n" + "=" * 120)
    print("MULTI-SEED EXPERIMENT")
    print(f"Number of runs : {NUM_SEEDS}")
    print(f"Seeds          : {RUN_SEEDS}")
    print("Reporting      : mean +/- sample standard deviation (ddof=1)")
    print("=" * 120)
    multiseed_output_dir = (project_root / "step10_pathvqa_split_point_ablation_10seeds")
    multiseed_output_dir.mkdir(parents=True, exist_ok=True)
    all_runs_path = (multiseed_output_dir / "pathvqa_ablation_all_seed_results.json")
    aggregate_path = (multiseed_output_dir / "pathvqa_ablation_10seed_mean_std.json")
    aggregate_csv_path = (multiseed_output_dir / "pathvqa_ablation_10seed_mean_std.csv")
    all_runs = []

    for run_number, run_seed in enumerate(RUN_SEEDS, start=1):
        print("\n" + "#" * 120)
        print(f"SEED RUN {run_number}/{NUM_SEEDS} | "
        f"SEED={run_seed}")
        print("#" * 120)
        set_global_seed(run_seed)
        seed_dir = (multiseed_output_dir / f"seed_{run_seed}")
        seed_dir.mkdir(parents=True, exist_ok=True)

        compressor_path = (seed_dir / "noncausal_compression_bottleneck_best.pth")
        if RETRAIN_COMPRESSOR_PER_SEED:
            # Force a fresh initialization/training for each seed.
            if compressor_path.exists():
                compressor_path.unlink()
        # Use a deterministic but separate RNG stream for compressor
        # initialization/training, while keeping it tied to run_seed.
        set_global_seed(run_seed + 100000)
        compressor = train_or_load_compressor(train_raw=train_raw, val_raw=val_raw, visual_dim=visual_dim,
            num_tokens=num_source_tokens, num_latents=k, checkpoint_path=compressor_path, device=device, )
        compressor.eval()
        for p in compressor.parameters():
            p.requires_grad = False
        # Reset ACTIVE_SEED to the actual run seed before Random-K
        # representations are constructed.
        set_global_seed(run_seed)
        run_result = {"seed": int(run_seed), "run_number": int(run_number), "dataset": "PathVQA",
            "client_partition": "image_level_frozen_vit_kmeans_3client_nonIID", "matched_compressed_budget_K": int(k),
            "full_visual_tokens": int(num_source_tokens), "visual_dim": int(visual_dim),
            "question_dim": int(question_dim), "methods": {}, "compression_checkpoint": str(compressor_path), }

        for method_idx, method in enumerate(METHOD_ORDER):
            print("\n" + "=" * 120)
            print(f"SEED {run_seed} | "
            f"BUILDING REPRESENTATION: {method}")
            print("=" * 120)
            # For Random-K this makes token sampling depend on run_seed.
            # For other representations this has no effect on frozen reps.
            set_global_seed(run_seed)
            train_method = build_method_dataset(method=method, raw_dataset=train_raw, compressor=compressor, k=k,
                device=device, )
            val_method = build_method_dataset(method=method, raw_dataset=val_raw, compressor=compressor, k=k,
                device=device, )
            test_method = build_method_dataset(method=method, raw_dataset=test_raw, compressor=compressor, k=k,
                device=device, )
            rep_shape = list(train_method.representation.shape[1:])
            num_visual_tokens = int(rep_shape[0])
            comm = communication_profile(num_visual_tokens=num_visual_tokens, visual_dim=visual_dim,
                question_dim=question_dim, num_train_samples=len(train_method), full_visual_tokens=num_source_tokens, )
            print(f"Representation shape : {rep_shape}")
            print("Visual payload/sample: "
            f"{format_bytes(comm['visual_payload_bytes_per_sample'])}")
            print("Total split/sample   : "
            f"{format_bytes(comm['total_split_payload_bytes_per_sample'])}")
            print("Visual reduction     : "
            f"{comm['visual_payload_reduction_vs_full_percent']:.2f}%")
            print("Total reduction      : "
            f"{comm['total_payload_reduction_vs_full_percent']:.2f}%")

            splitfed_result = run_splitfed_for_method(method=method, train_dataset=train_method, val_dataset=val_method,
                test_dataset=test_method, train_client_indices=train_client_indices, base=base, s4=s4,
                visual_dim=visual_dim, question_dim=question_dim, dropout=mcsr_dropout, output_dir=seed_dir,
                device=device, run_seed=run_seed, )
            run_result["methods"][method] = {"representation_shape": rep_shape, "communication": comm,
                "splitfed": splitfed_result, }
            del train_method, val_method, test_method
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        all_runs.append(run_result)

        with open(all_runs_path, "w", encoding="utf-8", ) as f:
            json.dump({"experiment": "PathVQA_split_point_ablation_10seeds", "seeds": [int(x) for x in RUN_SEEDS],
                "completed_runs": len(all_runs), "runs": all_runs, }, f, indent=2, )
        del compressor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregate = aggregate_multiseed_results(all_runs)
    aggregate["experiment"] = ("PathVQA_split_point_ablation_10seeds_mean_std")
    aggregate["dataset"] = "PathVQA"
    aggregate["client_partition"] = ("image_level_frozen_vit_kmeans_3client_nonIID")
    aggregate["matched_compressed_budget_K"] = int(k)
    aggregate["std_definition"] = ("sample standard deviation across seeds, ddof=1")
    aggregate["fairness"] = {"same_dataset_split": True, "same_client_partition": True,
        "same_server_architecture": True, "same_splitfed_schedule": True, "same_weighted_fedavg": True,
        "same_ce_loss": True, "same_question_embedding": True, "same_K_for_all_compressed_methods": True,
        "compression_retrained_per_seed": bool(RETRAIN_COMPRESSOR_PER_SEED), "random_K_resampled_per_seed": True, }
    with open(aggregate_path, "w", encoding="utf-8", ) as f:
        json.dump(aggregate, f, indent=2, )
    save_multiseed_summary_csv(aggregate, aggregate_csv_path, )
    print_multiseed_table(aggregate)
    print("\nSaved outputs:")
    print("  All individual runs :", all_runs_path)
    print("  Mean/std JSON       :", aggregate_path)
    print("  Mean/std CSV        :", aggregate_csv_path)
    print("\nRecommended paper reporting: "
          "Test accuracy = mean +/- std over 10 seeds.")
    print("For Random-K, both token sampling and SplitFed training vary "
          "with the seed. For Full/Grounding/MCSR, the frozen "
          "representation is fixed and SplitFed training varies. "
          "For the learned compression baseline, both compressor "
          "training and SplitFed training vary with the seed.")

if __name__ == "__main__":
    main()
