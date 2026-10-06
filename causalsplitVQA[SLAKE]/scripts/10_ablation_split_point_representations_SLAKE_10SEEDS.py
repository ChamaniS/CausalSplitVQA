# ============================================================
# 10-SEED VERSION | MEAN +/- SAMPLE STD
# Seeds: 42..51
# Old-PyTorch compatible: no batch_first argument is used.
# ============================================================
# ============================================================
# VERIFIED OLD-PYTORCH COMPATIBLE VERSION
# IMPORTANT: THIS FILE CONTAINS NO "batch_first" ARGUMENT.
# Generated for SLAKE split-point ablation.
# ============================================================
# ============================================================
# 10_ablation_split_point_representations_SLAKE.py
#
# CausalSplit-VQA
# SLAKE 10-SEED ABLATION: WHAT SHOULD BE TRANSMITTED AT THE SPLIT POINT?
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
#   - SLAKE train / validate / test split
#   - MRI / X-Ray / Other client partition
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
#   This script imports  existing SLAKE SplitFed script for dataset,
#   modality-partition, Stage-4 paths, and server utilities.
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
BASE_SPLITFED_CANDIDATES = [SCRIPT_DIR / "9_splitfed_3client_modality_ce.py",
                            SCRIPT_DIR / "7_SplitFed_3client_modality_CE.py",
                            SCRIPT_DIR / "7_splitfed_3client_modality_ce.py",
                            SCRIPT_DIR / "7_SplitFed_3client_modality_CE_correct_only_visualization.py", ]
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
NUM_ROUNDS = 10
LOCAL_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 7
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 256
DROPOUT = 0.10

INITIALIZE_SERVER_FROM_PROXY = True
CLIENT_ORDER = ["MRI", "X-Ray", "Other"]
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
    Stores all frozen features needed to construct every ablation representation.
    """
    def __init__(self, z_full, q, grounding, z_min, labels, modalities, img_names, questions, dataset_indices, ):
        self.z_full = z_full
        self.q = q
        self.grounding = grounding
        self.z_min = z_min
        self.labels = labels
        self.modalities = list(modalities)
        self.img_names = list(img_names)
        self.questions = list(questions)
        self.dataset_indices = list(dataset_indices)
    def __len__(self):
        return int(self.labels.size(0))
    def __getitem__(self, idx):
        return {"z_full": self.z_full[idx], "q": self.q[idx], "grounding": self.grounding[idx],
            "z_min": self.z_min[idx], "label": self.labels[idx], "modality": self.modalities[idx],
            "img_name": self.img_names[idx], "question": self.questions[idx],
            "dataset_index": int(self.dataset_indices[idx]), }

def raw_collate(batch):
    return {"z_full": torch.stack([x["z_full"] for x in batch]), "q": torch.stack([x["q"] for x in batch]),
        "grounding": torch.stack([x["grounding"] for x in batch]), "z_min": torch.stack([x["z_min"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(), "modality": [x["modality"] for x in batch],
        "img_name": [x["img_name"] for x in batch], "question": [x["question"] for x in batch],
        "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }

@torch.no_grad()
def precompute_all_features(split, base, s4, feature_model, mcsr, device, ):
    """
    Precompute Z_full, q, grounding scores, and the proposed Z_min once.
    """
    dataset, loader = base.build_original_loader(s4, split)
    raw_rows = base.load_raw_slake_metadata(s4.SLAKE_ROOT, split, )
    resolver = base.ModalityResolver(raw_rows)
    z_full_all = []
    q_all = []
    grounding_all = []
    z_min_all = []
    labels_all = []
    modalities_all = []
    img_names_all = []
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
        img_names = batch["img_name"]
        dataset_indices = batch["dataset_index"]
        z_full, q, grounding = feature_model.extract(images, questions, )
        z_min, latent_attention = mcsr(z_full, q, )
        # Normalize grounding shape to [B, N].
        if grounding.dim() == 3 and grounding.size(-1) == 1:
            grounding = grounding.squeeze(-1)
        if grounding.dim() != 2:
            grounding = grounding.view(grounding.size(0), -1, )
        if grounding.size(1) != z_full.size(1):
            raise RuntimeError(f"Grounding/token mismatch: grounding={tuple(grounding.shape)}, "
            f"Z={tuple(z_full.shape)}")
        z_full_all.append(z_full.detach().cpu())
        q_all.append(q.detach().cpu())
        grounding_all.append(grounding.detach().cpu())
        z_min_all.append(z_min.detach().cpu())
        labels_all.append(labels.detach().cpu())
        for b in range(len(questions)):
            raw_modality = resolver.resolve(img_names[b], questions[b], )
            modality = base.canonical_client_modality(raw_modality)
            modalities_all.append(modality)
            img_names_all.append(str(img_names[b]))
            questions_all.append(str(questions[b]))
            dataset_indices_all.append(int(dataset_indices[b]))
        if (batch_idx + 1) % 25 == 0:
            done = sum(x.size(0) for x in z_full_all)
            print(f"  {done}/{len(dataset)}")
    cached = RawFeatureDataset(z_full=torch.cat(z_full_all, dim=0), q=torch.cat(q_all, dim=0),
        grounding=torch.cat(grounding_all, dim=0), z_min=torch.cat(z_min_all, dim=0),
        labels=torch.cat(labels_all, dim=0), modalities=modalities_all, img_names=img_names_all,
        questions=questions_all, dataset_indices=dataset_indices_all, )
    client_indices = {c: [] for c in CLIENT_ORDER}
    for idx, modality in enumerate(modalities_all):
        client_indices[modality].append(idx)
    print(f"\n{split.upper()} modality partition:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: {len(client_indices[client])}")
    print(f"  Total   : {len(cached)}")
    return cached, client_indices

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
        self.encoder_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=heads, dropout=dropout, )
        self.encoder_norm1 = nn.LayerNorm(hidden_dim)
        self.encoder_ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), )
        self.encoder_norm2 = nn.LayerNorm(hidden_dim)
        self.latent_out = nn.Linear(hidden_dim, visual_dim, )
        self.decoder_in = nn.Linear(visual_dim, hidden_dim, )
        self.reconstruction_queries = nn.Parameter(torch.randn(num_source_tokens, hidden_dim, ) * 0.02)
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
    def __init__(self, representation, q, labels, modalities, dataset_indices, ):
        self.representation = representation
        self.q = q
        self.labels = labels
        self.modalities = list(modalities)
        self.dataset_indices = list(dataset_indices)
    def __len__(self):
        return int(self.labels.size(0))
    def __getitem__(self, idx):
        return {"representation": self.representation[idx],
            "q": self.q[idx],
            "label": self.labels[idx],
            "modality": self.modalities[idx],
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
        "modality": [x["modality"] for x in batch],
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
        modalities=raw_dataset.modalities, dataset_indices=raw_dataset.dataset_indices, )

def build_server(base, s4, visual_dim, question_dim, dropout, device, ):
    server = base.SplitFedMinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim,
        hidden_dim=SERVER_HIDDEN_DIM, num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(device)
    if INITIALIZE_SERVER_FROM_PROXY:
        proxy = s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim,
            hidden_dim=SERVER_HIDDEN_DIM, num_classes=s4.NUM_CLASSES, ).to(device)
        s4.load_proxy_checkpoint(proxy, s4.PROXY_CHECKPOINT, device, )
        server.load_state_dict(proxy.state_dict(), strict=True, )
        del proxy
    return server

def train_local_server(global_server, client_dataset, base, s4, visual_dim, question_dim, dropout, device,
        client_seed, ):
    torch.manual_seed(client_seed)
    local_server = base.SplitFedMinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim,
        hidden_dim=SERVER_HIDDEN_DIM, num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(device)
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
        modalities = batch["modality"]
        logits = server(rep, q, )
        loss = criterion(logits, labels, )
        pred = logits.argmax(dim=-1)
        bs = labels.size(0)
        loss_sum += float(loss.item()) * bs
        correct += int((pred == labels).sum().item())
        count += bs
        for b in range(bs):
            client = modalities[b]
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

def run_splitfed_for_method(method, train_dataset, val_dataset, test_dataset, train_client_indices, base, s4,
        visual_dim, question_dim, dropout, output_dir, device, run_seed, ):
    print("\n" + "#" * 112)
    print(f"ABLATION METHOD: {method}")
    print("#" * 112)
    print(f"Run seed: {run_seed}")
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
        aggregated = base.weighted_fedavg(local_states, local_counts, )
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
    print(f"Best round      : "f"{best['best_round']}")
    print(f"Validation acc  : "f"{val_metrics['accuracy']:.4f}")
    print(f"Test acc        : "f"{test_metrics['accuracy']:.4f}")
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
        "MRI test accuracy", "X-Ray test accuracy", "Other test accuracy", "Visual payload KiB/sample",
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
                "MRI test accuracy": t["per_client"]["MRI"]["accuracy"],
                "X-Ray test accuracy": t["per_client"]["X-Ray"]["accuracy"],
                "Other test accuracy": t["per_client"]["Other"]["accuracy"],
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
    print("FINAL SLAKE SPLIT-POINT ABLATION")
    print("=" * 160)
    header = (f"{'Method':<28}"
              f"{'Tokens':>8}"
              f"{'Test Acc':>12}"
              f"{'Visual KiB':>13}"
              f"{'Total KiB':>12}"
              f"{'Visual Red.':>13}"
              f"{'Total Red.':>12}"
              f"{'MRI':>9}"
              f"{'X-Ray':>9}"
              f"{'Other':>9}")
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
        f"{100 * t['per_client']['MRI']['accuracy']:>8.2f}%"
        f"{100 * t['per_client']['X-Ray']['accuracy']:>8.2f}%"
        f"{100 * t['per_client']['Other']['accuracy']:>8.2f}%")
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
        "Validation accuracy std", "Test accuracy mean", "Test accuracy std", "MRI test accuracy mean",
        "MRI test accuracy std", "X-Ray test accuracy mean", "X-Ray test accuracy std", "Other test accuracy mean",
        "Other test accuracy std", "Visual payload KiB/sample", "Question payload KiB/sample",
        "Total split payload KiB/sample", "Visual payload reduction vs full (%)", "Total payload reduction vs full (%)",
        "Visual compression ratio vs full", "Best round mean", "Best round std", ]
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
                "MRI test accuracy mean": r["per_client_test_accuracy"]["MRI"]["mean"],
                "MRI test accuracy std": r["per_client_test_accuracy"]["MRI"]["std"],
                "X-Ray test accuracy mean": r["per_client_test_accuracy"]["X-Ray"]["mean"],
                "X-Ray test accuracy std": r["per_client_test_accuracy"]["X-Ray"]["std"],
                "Other test accuracy mean": r["per_client_test_accuracy"]["Other"]["mean"],
                "Other test accuracy std": r["per_client_test_accuracy"]["Other"]["std"],
                "Visual payload KiB/sample": c["visual_payload_kib_per_sample"],
                "Question payload KiB/sample": c["question_payload_kib_per_sample"],
                "Total split payload KiB/sample": c["total_split_payload_kib_per_sample"],
                "Visual payload reduction vs full (%)": c["visual_payload_reduction_vs_full_percent"],
                "Total payload reduction vs full (%)": c["total_payload_reduction_vs_full_percent"],
                "Visual compression ratio vs full": c["visual_compression_ratio_vs_full"],
                "Best round mean": r["best_round"]["mean"], "Best round std": r["best_round"]["std"], })

def print_multiseed_table(aggregate):
    print("\n" + "=" * 190)
    print(f"FINAL SLAKE SPLIT-POINT ABLATION | "
    f"{aggregate['num_seeds']} SEEDS | MEAN +/- SAMPLE STD")
    print("=" * 190)
    header = (f"{'Method':<28}"
              f"{'Tokens':>8}"
              f"{'Val Acc mean+/-std':>24}"
              f"{'Test Acc mean+/-std':>24}"
              f"{'Visual KiB':>13}"
              f"{'Total KiB':>12}"
              f"{'Visual Red.':>13}"
              f"{'MRI mean+/-std':>20}"
              f"{'X-Ray mean+/-std':>20}"
              f"{'Other mean+/-std':>20}")
    print(header)
    print("-" * len(header))
    for method in METHOD_ORDER:
        r = aggregate["methods"][method]
        c = r["communication"]
        vm = 100.0 * r["validation_accuracy"]["mean"]
        vs = 100.0 * r["validation_accuracy"]["std"]
        tm = 100.0 * r["test_accuracy"]["mean"]
        ts = 100.0 * r["test_accuracy"]["std"]
        mm = 100.0 * r["per_client_test_accuracy"]["MRI"]["mean"]
        ms = 100.0 * r["per_client_test_accuracy"]["MRI"]["std"]
        xm = 100.0 * r["per_client_test_accuracy"]["X-Ray"]["mean"]
        xs = 100.0 * r["per_client_test_accuracy"]["X-Ray"]["std"]
        om = 100.0 * r["per_client_test_accuracy"]["Other"]["mean"]
        os = 100.0 * r["per_client_test_accuracy"]["Other"]["std"]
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
    print("CAUSALSPLIT-VQA | SLAKE SPLIT-POINT ABLATION")
    print("Full Z vs Random-K vs Grounding-K vs Non-Causal Bottleneck-K vs Proposed MCSR-K")
    print("=" * 120)
    if not BASE_SPLITFED_SCRIPT.exists():
        raise FileNotFoundError("Could not find  SLAKE SplitFed script.\nTried:\n" + "\n".join(
            str(p) for p in BASE_SPLITFED_CANDIDATES))
    base = load_module("causalsplit_slake_splitfed_base", BASE_SPLITFED_SCRIPT, )
    project_root = base.PROJECT_ROOT
    output_dir = (project_root / "step10_slake_split_point_ablation")
    output_dir.mkdir(parents=True, exist_ok=True, )
    compressor_path = (output_dir / "noncausal_compression_bottleneck_best.pth")
    results_path = (output_dir / "slake_split_point_ablation_results.json")
    csv_path = (output_dir / "slake_split_point_ablation_summary.csv")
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

    train_raw, train_client_indices = precompute_all_features("train", base, s4, feature_model, mcsr, device, )
    val_raw, val_client_indices = precompute_all_features("validate", base, s4, feature_model, mcsr, device, )
    test_raw, test_client_indices = precompute_all_features("test", base, s4, feature_model, mcsr, device, )
    num_source_tokens = int(train_raw.z_full.size(1))
    print(f"\nFull Z shape      : [{num_source_tokens}, {visual_dim}]")
    print(f"Matched K methods : [{k}, {visual_dim}]")
    if k > num_source_tokens:
        raise RuntimeError(f"K={k} cannot exceed N={num_source_tokens}.")

    del feature_model, mcsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("\n" + "=" * 120)
    print("MULTI-SEED EXPERIMENT")
    print(f"Number of runs : {NUM_SEEDS}")
    print(f"Seeds          : {RUN_SEEDS}")
    print("Reporting      : mean +/- sample standard deviation (ddof=1)")
    print("=" * 120)
    multiseed_output_dir = (project_root / "step10_slake_split_point_ablation_10seeds")
    multiseed_output_dir.mkdir(parents=True, exist_ok=True)
    all_runs_path = (multiseed_output_dir / "slake_ablation_all_seed_results.json")
    aggregate_path = (multiseed_output_dir / "slake_ablation_10seed_mean_std.json")
    aggregate_csv_path = (multiseed_output_dir / "slake_ablation_10seed_mean_std.csv")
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
            if compressor_path.exists():
                compressor_path.unlink()

        set_global_seed(run_seed + 100000)
        compressor = train_or_load_compressor(train_raw=train_raw, val_raw=val_raw, visual_dim=visual_dim,
            num_tokens=num_source_tokens, num_latents=k, checkpoint_path=compressor_path, device=device, )
        compressor.eval()
        for p in compressor.parameters():
            p.requires_grad = False

        set_global_seed(run_seed)
        run_result = {"seed": int(run_seed), "run_number": int(run_number), "dataset": "SLAKE",
            "client_partition": "MRI_X-Ray_Other_modality_nonIID", "matched_compressed_budget_K": int(k),
            "full_visual_tokens": int(num_source_tokens), "visual_dim": int(visual_dim),
            "question_dim": int(question_dim), "methods": {}, "compression_checkpoint": str(compressor_path), }

        for method_idx, method in enumerate(METHOD_ORDER):
            print("\n" + "=" * 120)
            print(f"SEED {run_seed} | "
            f"BUILDING REPRESENTATION: {method}")
            print("=" * 120)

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
            # IMPORTANT:
            # run_splitfed_for_method() re-seeds immediately before
            # server construction. Thus, for a given run_seed, all
            # methods start from the same reproducible RNG seed.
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
        # Save after every seed so a long 10-seed job is recoverable.
        with open(all_runs_path, "w", encoding="utf-8", ) as f:
            json.dump({"experiment": "SLAKE_split_point_ablation_10seeds", "seeds": [int(x) for x in RUN_SEEDS],
                "completed_runs": len(all_runs), "runs": all_runs, }, f, indent=2, )
        del compressor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregate = aggregate_multiseed_results(all_runs)
    aggregate["experiment"] = ("SLAKE_split_point_ablation_10seeds_mean_std")
    aggregate["dataset"] = "SLAKE"
    aggregate["client_partition"] = ("MRI_X-Ray_Other_modality_nonIID")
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
