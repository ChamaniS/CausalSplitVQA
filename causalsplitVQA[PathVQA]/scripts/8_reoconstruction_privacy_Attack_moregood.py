# ============================================================
# 8_reconstruction_privacy_attack.py
# CausalSplit-VQA - PathVQA: reconstruction privacy attack on Z vs Z_min
# ============================================================
#
# Uses the SAME MRI / X-Ray / Other partition as  CE SplitFed code.
# For each modality, trains two separate attackers with the SAME architecture:
#   Z     -> reconstructed image
#   Z_min -> reconstructed image
#
# Reports: MSE, MAE, NMSE, PSNR, SSIM, optional FID, optional LPIPS.
#
# Privacy interpretation:
#   lower PSNR / lower SSIM / higher FID / higher LPIPS / higher MSE
#   => harder reconstruction => less image leakage.
#
# Optional packages for FID/LPIPS:
#   pip install torchmetrics torch-fidelity lpips
# ============================================================
import sys
import json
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
import matplotlib.pyplot as plt
SCRIPT_DIR = Path(__file__).resolve().parent
SPLITFED_SCRIPT_CANDIDATES = [SCRIPT_DIR / "7_SplitFed_3client_CE.py",
                              SCRIPT_DIR / "7_splitfed_3client_pathvqa_ce_clean.py",
                              SCRIPT_DIR / "7_splitfed_3client_pathvqa_ce.py", ]
SPLITFED_SCRIPT = None
for p in SPLITFED_SCRIPT_CANDIDATES:
    if p.exists():
        SPLITFED_SCRIPT = p
        break
if SPLITFED_SCRIPT is None:
    SPLITFED_SCRIPT = SPLITFED_SCRIPT_CANDIDATES[0]
SEED = 42

FEATURE_BATCH_SIZE = 8
ATTACK_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 0
ATTACKER_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 6
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
ATTACKER_DIM = 256
ATTACKER_HEADS = 4
ATTACKER_DROPOUT = 0.10
SPATIAL_GRID = 14
# loss = L1 + MSE + structural term
LAMBDA_L1 = 1.0
LAMBDA_MSE = 0.25
LAMBDA_SSIM = 0.20
USE_CACHE = True
CACHE_ACTIVATIONS_FP16 = True
COMPUTE_FID = True
COMPUTE_LPIPS = True
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3"]
REPRESENTATIONS = ["Z", "Z_min"]
random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_load(path, device="cpu"):
    return torch.load(str(path), map_location=device)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def image_to_01(images):
    """Convert model input tensors to [0,1]."""
    x = images.detach().float()
    if float(x.min()) >= -1e-4 and float(x.max()) <= 1.0001:
        return x.clamp(0, 1)
    mean = IMAGENET_MEAN.to(x.device)
    std = IMAGENET_STD.to(x.device)
    return (x * std + mean).clamp(0, 1)

def gaussian_window(channels, device, dtype, size=11, sigma=1.5):
    c = torch.arange(size, device=device, dtype=dtype)
    c = c - (size - 1) / 2.0
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).view(1, 1, size, size)
    return w.expand(channels, 1, size, size).contiguous()

def ssim_per_sample(x, y, size=11):
    channels = x.size(1)
    w = gaussian_window(channels, x.device, x.dtype, size=size)
    pad = size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=channels)
    mu_y = F.conv2d(y, w, padding=pad, groups=channels)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = F.conv2d(x * x, w, padding=pad, groups=channels) - mu_x2
    sig_y2 = F.conv2d(y * y, w, padding=pad, groups=channels) - mu_y2
    sig_xy = F.conv2d(x * y, w, padding=pad, groups=channels) - mu_xy
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2 * mu_xy + c1) * (2 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return (num / (den + 1e-8)).mean(dim=(1, 2, 3))

def reconstruction_loss(pred, target):
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)
    ssim = ssim_per_sample(pred, target).mean()
    loss = LAMBDA_L1 * l1 + LAMBDA_MSE * mse + LAMBDA_SSIM * (1.0 - ssim)
    return loss

class TokenReconstructionAttacker(nn.Module):
    """
    Variable-token attacker.
    Input: [B, N, 384], where N=196 for Z or N=K for Z_min.
    Learned 14x14 spatial queries cross-attend to the observed tokens,
    then a convolutional decoder reconstructs a 224x224 RGB image.
    Same architecture and hyperparameters are used for both representations.
    """
    def __init__(self, input_dim=384, hidden_dim=256, heads=4, grid=14, dropout=0.1):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.grid = grid
        self.n_queries = grid * grid
        self.token_proj = nn.Linear(input_dim, hidden_dim)
        self.spatial_queries = nn.Parameter(torch.randn(self.n_queries, hidden_dim) * 0.02)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.decoder = nn.Sequential(nn.Conv2d(hidden_dim, 256, 3, padding=1), nn.GroupNorm(16, 256), nn.GELU(),
                                     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 28
                                     nn.Conv2d(256, 192, 3, padding=1), nn.GroupNorm(16, 192), nn.GELU(),
                                     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 56
                                     nn.Conv2d(192, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.GELU(),
                                     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 112
                                     nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 224
                                     nn.Conv2d(64, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 3, padding=1),
                                     nn.Sigmoid(), )
    def split_heads(self, x):
        b, n, h = x.shape
        return x.view(b, n, self.heads, self.head_dim).permute(0, 2, 1, 3)
    def merge_heads(self, x):
        b, heads, n, d = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(b, n, heads * d)
    def forward(self, tokens):
        b = tokens.size(0)
        tokens = self.token_proj(tokens)
        queries = self.spatial_queries.unsqueeze(0).expand(b, -1, -1)
        q = self.split_heads(self.q_proj(queries))
        k = self.split_heads(self.k_proj(tokens))
        v = self.split_heads(self.v_proj(tokens))
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        context = torch.matmul(attn, v)
        context = self.merge_heads(context)
        context = self.out_proj(context)
        context = self.norm(context + queries)
        context = self.drop(context)
        fmap = context.transpose(1, 2).contiguous().view(b, self.hidden_dim, self.grid, self.grid)
        return self.decoder(fmap)

def cache_path(cache_dir, split):
    return cache_dir / f"{split}_activations.pt"

@torch.no_grad()
def build_cache(split, sf, s4, feature_model, mcsr, device, cache_dir):
    """
    Cache PathVQA images, full ViT features Z, and learned Z_min.
    Client labels are assigned AFTER all three splits are cached using
    the same image-level frozen-ViT K-Means partition as PathVQA SplitFed.
    """
    path = cache_path(cache_dir, split)
    if USE_CACHE and path.exists():
        print(f"\nLoading cache: {path}")
        cache = safe_load(path, "cpu")
        required = {"images_uint8", "z_full", "z_min", "image_ids", "questions", "dataset_indices", }
        if required.issubset(set(cache.keys())):
            return cache
        print("Existing cache is incompatible with PathVQA. Rebuilding.")
    _, loader = sf.build_original_loader(s4, split)
    images_all = []
    z_all = []
    zmin_all = []
    image_ids = []
    questions = []
    indices = []
    print("\n" + "=" * 100)
    print(f"PRECOMPUTING PATHVQA {split.upper()} SPLIT ACTIVATIONS")
    print("=" * 100)
    feature_model.eval()
    mcsr.eval()
    for bi, batch in enumerate(loader):
        images = batch["image"].to(device)
        qs = batch["question"]
        batch_image_ids = batch["image_id"]
        dataset_indices = batch["dataset_index"]
        z, q, _ = feature_model.extract(images, qs)
        zmin, _ = mcsr(z, q)
        target = (image_to_01(images) * 255.0).round().clamp(0, 255).to(torch.uint8)
        images_all.append(target.cpu())
        if CACHE_ACTIVATIONS_FP16:
            z_all.append(z.detach().cpu().half())
            zmin_all.append(zmin.detach().cpu().half())
        else:
            z_all.append(z.detach().cpu())
            zmin_all.append(zmin.detach().cpu())
        image_ids.extend(str(x) for x in batch_image_ids)
        questions.extend(str(x) for x in qs)
        if torch.is_tensor(dataset_indices):
            indices.extend(int(x) for x in dataset_indices.detach().cpu().tolist())
        else:
            indices.extend(int(x) for x in dataset_indices)
        if (bi + 1) % 25 == 0:
            done = sum(x.size(0) for x in images_all)
            print(f"  {done}")
    cache = {"dataset": "PathVQA", "split": split, "images_uint8": torch.cat(images_all, dim=0),
        "z_full": torch.cat(z_all, dim=0), "z_min": torch.cat(zmin_all, dim=0), "image_ids": image_ids,
        "img_names": image_ids,  # compatibility alias
        "questions": questions, "dataset_indices": indices, }
    print(f"\n{split.upper()} cached QA pairs : {len(image_ids)}")
    print(f"{split.upper()} unique images   : {len(set(image_ids))}")
    if USE_CACHE:
        torch.save(cache, str(path))
        print(f"Saved: {path}")
    return cache

def unique_image_matrix(cache):
    """
    One 384-D image descriptor per unique image:
        mean over Z_full tokens -> average duplicate QA copies -> L2 norm.
    """
    sums = {}
    counts = {}
    for idx, image_id in enumerate(cache["image_ids"]):
        embedding = cache["z_full"][idx].float().mean(dim=0)
        embedding = F.normalize(embedding, p=2, dim=0)
        if image_id not in sums:
            sums[image_id] = embedding.clone()
            counts[image_id] = 1
        else:
            sums[image_id] += embedding
            counts[image_id] += 1
    image_ids = sorted(sums.keys())
    matrix = torch.stack([sums[image_id] / float(counts[image_id]) for image_id in image_ids], dim=0, )
    matrix = F.normalize(matrix, p=2, dim=-1)
    return image_ids, matrix.numpy()

def squared_euclidean_distance(x, centroids):
    return ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)

def initialize_kmeans_plus_plus(x, k, seed):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    if n < k:
        raise RuntimeError(f"Cannot create {k} clients from only {n} unique train images.")
    first = int(rng.integers(0, n))
    centroids = [x[first].copy()]
    min_dist_sq = ((x - centroids[0]) ** 2).sum(axis=1)
    while len(centroids) < k:
        total = float(min_dist_sq.sum())
        if total <= 0:
            next_index = int(rng.integers(0, n))
        else:
            probability = min_dist_sq / total
            next_index = int(rng.choice(n, p=probability))
        centroids.append(x[next_index].copy())
        new_dist_sq = ((x - centroids[-1]) ** 2).sum(axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)
    return np.stack(centroids, axis=0)

def fit_kmeans(x, k, seed, max_iter=100, tol=1e-6):
    centroids = initialize_kmeans_plus_plus(x, k, seed)
    previous_labels = None
    for iteration in range(1, max_iter + 1):
        distance = squared_euclidean_distance(x, centroids)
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
        new_centroids = (new_centroids / np.maximum(norms, 1e-12))
        shift = float(np.sqrt(((new_centroids - centroids) ** 2).sum(axis=1)).max())
        same_labels = (previous_labels is not None and np.array_equal(labels, previous_labels))
        centroids = new_centroids
        if shift <= tol or same_labels:
            print(f"K-Means converged at iteration {iteration}.")
            break
        previous_labels = labels.copy()
    distance = squared_euclidean_distance(x, centroids)
    labels = distance.argmin(axis=1)
    return labels, centroids

def remap_clusters_by_size(labels, centroids):
    counts = Counter(int(x) for x in labels.tolist())
    old_ids = sorted(range(len(CLIENT_ORDER)), key=lambda cluster_id: (-counts[cluster_id], cluster_id,), )
    mapping = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    remapped_labels = np.asarray([mapping[int(label)] for label in labels], dtype=np.int64, )
    remapped_centroids = np.stack([centroids[old_id] for old_id in old_ids], axis=0, )
    return remapped_labels, remapped_centroids

def fit_train_client_partition(train_cache):
    print("\n" + "=" * 100)
    print("FITTING PATHVQA 3-CLIENT VISUAL PARTITION")
    print("=" * 100)
    image_ids, matrix = unique_image_matrix(train_cache)
    print("Unique train images:", len(image_ids))
    print("Visual embedding shape:", matrix.shape)
    labels, centroids = fit_kmeans(matrix, k=len(CLIENT_ORDER), seed=SEED, )
    labels, centroids = remap_clusters_by_size(labels, centroids, )
    image_to_client = {image_id: CLIENT_ORDER[int(label)] for image_id, label in zip(image_ids, labels.tolist(), )}
    return image_to_client, centroids

def assign_cache_to_clients(cache, train_centroids, fixed_train_mapping=None, ):
    if fixed_train_mapping is not None:
        image_to_client = dict(fixed_train_mapping)
    else:
        image_ids, matrix = unique_image_matrix(cache)
        distance = squared_euclidean_distance(matrix, train_centroids, )
        nearest = distance.argmin(axis=1)
        image_to_client = {image_id: CLIENT_ORDER[int(cluster_id)] for image_id, cluster_id in
        zip(image_ids, nearest.tolist(), )}
    clients = []
    for image_id in cache["image_ids"]:
        if image_id not in image_to_client:
            raise RuntimeError(f"No client assignment for image '{image_id}'.")
        clients.append(image_to_client[image_id])
    # Keep "modalities" as a compatibility alias because the original
    # reconstruction code uses that key in AttackDataset/visualization.
    cache["clients"] = clients
    cache["modalities"] = clients
    return image_to_client

def print_client_partition(split_name, cache):
    print(f"\n{split_name.upper()} VISUAL CLIENT PARTITION")
    print("-" * 90)
    counts = Counter(cache["clients"])
    image_sets = {client: set() for client in CLIENT_ORDER}
    for image_id, client in zip(cache["image_ids"], cache["clients"], ):
        image_sets[client].add(image_id)
    for client in CLIENT_ORDER:
        print(f"  {client:<9} | "
        f"QA={counts[client]:5d} | "
        f"Images={len(image_sets[client]):4d}")
    for i in range(len(CLIENT_ORDER)):
        for j in range(i + 1, len(CLIENT_ORDER)):
            overlap = (image_sets[CLIENT_ORDER[i]] & image_sets[CLIENT_ORDER[j]])
            if overlap:
                raise RuntimeError(f"Image leakage between "
                f"{CLIENT_ORDER[i]} and {CLIENT_ORDER[j]}.")
    print("  Image-disjoint check: PASSED")

class AttackDataset(Dataset):
    def __init__(self, cache, modality, representation):
        self.cache = cache
        self.modality = modality
        self.representation = representation
        self.indices = [i for i, m in enumerate(cache["modalities"]) if m == modality]
        if len(self.indices) == 0:
            raise RuntimeError(f"No samples for {modality}")
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        source = self.indices[idx]
        tokens = self.cache["z_full"][source] if self.representation == "Z" else self.cache["z_min"][source]
        return {"tokens": tokens.float(), "image": self.cache["images_uint8"][source].float() / 255.0,
                "source_index": source, }
def collate_attack(batch):
    return {"tokens": torch.stack([x["tokens"] for x in batch]), "image": torch.stack([x["image"] for x in batch]),
            "source_index": torch.tensor([x["source_index"] for x in batch], dtype=torch.long), }
def build_lpips(device):
    if not COMPUTE_LPIPS:
        return None
    try:
        import lpips
        model = lpips.LPIPS(net="alex").to(device).eval()
        for p in model.parameters():
            p.requires_grad = False
        print("LPIPS: available")
        return model
    except Exception as exc:
        print(f"LPIPS unavailable: {exc}")
        print("Install with: pip install lpips")
        return None
def build_fid(device):
    if not COMPUTE_FID:
        return None
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        try:
            return FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        except TypeError:
            return FrechetInceptionDistance(feature=2048).to(device)
    except Exception as exc:
        print(f"FID unavailable: {exc}")
        print("Install with: pip install torchmetrics torch-fidelity")
        return None
def update_fid(metric, real, fake):
    if metric is None:
        return
    try:
        metric.update(real.float().clamp(0, 1), real=True)
        metric.update(fake.float().clamp(0, 1), real=False)
    except Exception:
        real8 = (real * 255).round().clamp(0, 255).to(torch.uint8)
        fake8 = (fake * 255).round().clamp(0, 255).to(torch.uint8)
        metric.update(real8, real=True)
        metric.update(fake8, real=False)
def checkpoint_path(checkpoint_dir, modality, representation):
    m = modality.replace("-", "").replace(" ", "_")
    r = representation.replace("_", "")
    return checkpoint_dir / f"attacker_{m}_{r}.pth"
@torch.no_grad()
def validate(model, dataset, device):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                        collate_fn=collate_attack)
    model.eval()
    loss_sum = 0.0
    n = 0
    for batch in loader:
        tokens = batch["tokens"].to(device)
        target = batch["image"].to(device)
        pred = model(tokens)
        loss = reconstruction_loss(pred, target)
        bs = target.size(0)
        loss_sum += float(loss.item()) * bs
        n += bs
    return loss_sum / max(n, 1)
def train_attacker(train_ds, val_ds, input_dim, modality, representation, device, checkpoint_dir):
    print("\n" + "=" * 110)
    print(f"TRAIN ATTACKER | {modality} | {representation}")
    print("=" * 110)
    print(f"Train={len(train_ds)}  Val={len(val_ds)}")
    model = TokenReconstructionAttacker(input_dim=input_dim, hidden_dim=ATTACKER_DIM, heads=ATTACKER_HEADS,
                                        grid=SPATIAL_GRID, dropout=ATTACKER_DROPOUT, ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(train_ds, batch_size=ATTACK_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                        collate_fn=collate_attack)
    best_loss = float("inf")
    best_epoch = -1
    stale = 0
    path = checkpoint_path(checkpoint_dir, modality, representation)
    for epoch in range(1, ATTACKER_EPOCHS + 1):
        model.train()
        running, count = 0.0, 0
        for batch in loader:
            tokens = batch["tokens"].to(device)
            target = batch["image"].to(device)
            pred = model(tokens)
            loss = reconstruction_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            bs = target.size(0)
            running += float(loss.item()) * bs
            count += bs
        train_loss = running / max(count, 1)
        val_loss = validate(model, val_ds, device)
        print(f"Epoch {epoch:03d} | train={train_loss:.5f} | val={val_loss:.5f}")
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_epoch = epoch
            stale = 0
            torch.save({"modality": modality, "representation": representation, "best_epoch": best_epoch,
                        "best_val_loss": best_loss, "model_state_dict": model.state_dict(), }, str(path))
        else:
            stale += 1
        if stale >= EARLY_STOPPING_PATIENCE:
            print("Early stopping.")
            break
    best = safe_load(path, device)
    model.load_state_dict(best["model_state_dict"], strict=True)
    model.eval()
    print(f"Best epoch={best_epoch}, best val={best_loss:.6f}")
    return model, path

@torch.no_grad()
def evaluate(model, dataset, device, lpips_model=None):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                        collate_fn=collate_attack)
    model.eval()
    fid = build_fid(device)
    sums = {"mse": 0.0, "mae": 0.0, "nmse": 0.0, "psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    lpips_n = 0
    n = 0
    real_all, fake_all = [], []
    for batch in loader:
        tokens = batch["tokens"].to(device)
        target = batch["image"].to(device)
        pred = model(tokens).clamp(0, 1)
        diff = pred - target
        mse = (diff ** 2).mean(dim=(1, 2, 3))
        mae = diff.abs().mean(dim=(1, 2, 3))
        nmse = (diff ** 2).sum(dim=(1, 2, 3)) / (target ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-8)
        psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))
        ssim = ssim_per_sample(pred, target)
        if lpips_model is not None:
            lp = lpips_model(pred * 2 - 1, target * 2 - 1).view(-1)
            sums["lpips"] += float(lp.sum().item())
            lpips_n += int(lp.numel())
        update_fid(fid, target, pred)
        sums["mse"] += float(mse.sum().item())
        sums["mae"] += float(mae.sum().item())
        sums["nmse"] += float(nmse.sum().item())
        sums["psnr"] += float(psnr.sum().item())
        sums["ssim"] += float(ssim.sum().item())
        bs = target.size(0)
        n += bs
        real_all.append((target * 255).round().clamp(0, 255).to(torch.uint8).cpu())
        fake_all.append((pred * 255).round().clamp(0, 255).to(torch.uint8).cpu())
    fid_value = None
    if fid is not None:
        try:
            fid_value = float(fid.compute().item())
        except Exception as exc:
            print(f"FID compute failed: {exc}")
    metrics = {"num_samples": n, "mse": sums["mse"] / n, "mae": sums["mae"] / n, "nmse": sums["nmse"] / n,
               "psnr_db": sums["psnr"] / n, "ssim": sums["ssim"] / n, "fid": fid_value,
               "lpips": sums["lpips"] / lpips_n if lpips_n > 0 else None, }
    return metrics, torch.cat(real_all), torch.cat(fake_all)

@torch.no_grad()
def pooled_fid(real_uint8, fake_uint8, device):
    metric = build_fid(device)
    if metric is None:
        return None
    bs = 16
    for start in range(0, real_uint8.size(0), bs):
        r = real_uint8[start:start + bs].float().to(device) / 255.0
        f = fake_uint8[start:start + bs].float().to(device) / 255.0
        update_fid(metric, r, f)
    try:
        return float(metric.compute().item())
    except Exception:
        return None

@torch.no_grad()
def _single_reconstruction_metrics(reconstruction, target, ):
    """
    reconstruction, target: [1,3,H,W] in [0,1]
    """
    diff = (reconstruction - target)
    mse = (diff ** 2).mean(dim=(1, 2, 3,))
    psnr = (10.0 * torch.log10(1.0 / mse.clamp_min(1e-10)))
    ssim = ssim_per_sample(reconstruction, target, )
    return (float(mse[0].item()), float(psnr[0].item()), float(ssim[0].item()),)

@torch.no_grad()
def select_largest_privacy_gap_samples(models, test_cache, device, ):
    """
    Select ONE test example per modality where the naturally observed
    reconstruction gap between Z and Z_min is largest.
    IMPORTANT:
        This does NOT modify, blur, corrupt, or manipulate either
        reconstruction. It only selects a real test example for which:
            reconstruction from Z     is relatively better
            reconstruction from Z_min is relatively worse
    Selection score:
        gap_score =
            (SSIM_Z - SSIM_Zmin)
            +
            0.05 * (PSNR_Z - PSNR_Zmin)
    A positive score favors:
        higher SSIM from Z,
        lower SSIM from Z_min,
        higher PSNR from Z,
        lower PSNR from Z_min.
    The selected figure should be described as:
        "examples with the largest observed reconstruction-quality gap"
    It should NOT be described as a representative/random sample.
    """
    selected = []
    print("\n" + "=" * 110)
    print("SEARCHING TEST SET FOR LARGEST NATURAL Z vs Z_min RECONSTRUCTION GAPS")
    print("=" * 110)
    for modality in CLIENT_ORDER:
        candidates = [i for i, m in enumerate(test_cache["modalities"]) if m == modality]
        if len(candidates) == 0:
            raise RuntimeError(f"No TEST sample found for modality {modality}")
        best_row = None
        for idx in candidates:
            target = (test_cache["images_uint8"][idx].float().unsqueeze(0) / 255.0).to(device)
            z = (test_cache["z_full"][idx].float().unsqueeze(0).to(device))
            zmin = (test_cache["z_min"][idx].float().unsqueeze(0).to(device))
            reconstruction_z = (models[(modality, "Z",)](z).clamp(0, 1, ))
            reconstruction_zmin = (models[(modality, "Z_min",)](zmin).clamp(0, 1, ))
            (mse_z, psnr_z, ssim_z,) = _single_reconstruction_metrics(reconstruction_z, target, )
            (mse_zmin, psnr_zmin, ssim_zmin,) = _single_reconstruction_metrics(reconstruction_zmin, target, )
            delta_psnr = (psnr_z - psnr_zmin)
            delta_ssim = (ssim_z - ssim_zmin)
            delta_mse = (mse_zmin - mse_z)
            # ------------------------------------------------
            # Composite selection score.
            #
            # SSIM difference is the main term.
            # PSNR difference is added on a smaller scale.
            # Positive values indicate Z reconstructs better.
            # ------------------------------------------------
            gap_score = (delta_ssim + 0.05 * delta_psnr)
            candidate_row = {"modality": modality, "cache_index": int(idx),
                             "dataset_index": int(test_cache["dataset_indices"][idx]),
                             "img_name": str(test_cache["img_names"][idx]),
                             "question": str(test_cache["questions"][idx]), "mse_Z": float(mse_z),
                             "mse_Z_min": float(mse_zmin), "psnr_Z": float(psnr_z), "psnr_Z_min": float(psnr_zmin),
                             "ssim_Z": float(ssim_z), "ssim_Z_min": float(ssim_zmin),
                             "delta_psnr_Z_minus_Zmin": float(delta_psnr), "delta_ssim_Z_minus_Zmin": float(delta_ssim),
                             "delta_mse_Zmin_minus_Z": float(delta_mse), "gap_score": float(gap_score), }
            if (best_row is None or candidate_row["gap_score"] > best_row["gap_score"]):
                best_row = candidate_row
        selected.append(best_row)
        print(f"\n{modality}:")
        print(f"  selected cache index : {best_row['cache_index']}")
        print(f"  PSNR Z               : {best_row['psnr_Z']:.3f} dB")
        print(f"  PSNR Z_min           : {best_row['psnr_Z_min']:.3f} dB")
        print(f"  ΔPSNR                : {best_row['delta_psnr_Z_minus_Zmin']:+.3f} dB")
        print(f"  SSIM Z               : {best_row['ssim_Z']:.4f}")
        print(f"  SSIM Z_min           : {best_row['ssim_Z_min']:.4f}")
        print(f"  ΔSSIM                : {best_row['delta_ssim_Z_minus_Zmin']:+.4f}")
        print(f"  MSE Z                : {best_row['mse_Z']:.6f}")
        print(f"  MSE Z_min            : {best_row['mse_Z_min']:.6f}")
    return selected

@torch.no_grad()
def save_qualitative(models, test_cache, output_path, device, ):
    """
    Privacy-gap qualitative figure.
    For each modality, the code searches the TEST set and selects
    the real sample with the largest naturally observed difference
    between reconstruction from full Z and reconstruction from Z_min.
    Columns:
        1) Original image
        2) Full Z activation
        3) Reconstruction from Z
        4) Z_min activation
        5) Reconstruction from Z_min
    NOTE:
        These are deliberately selected "largest-gap examples".
        The main quantitative test-set metrics remain the primary
        evidence and are NOT changed by this visualization.
    """
    selected_rows = select_largest_privacy_gap_samples(models=models, test_cache=test_cache, device=device, )
    selection_path = output_path.with_name(output_path.stem + "_selected_examples.json")
    with open(selection_path, "w", encoding="utf-8", ) as f:
        json.dump(selected_rows, f, indent=2, )
    fig = plt.figure(figsize=(22, 12,))
    outer = fig.add_gridspec(nrows=3, ncols=5, width_ratios=[1.10, 1.45, 1.10, 1.45, 1.10, ], hspace=0.34,
                             wspace=0.24, )
    for row_index, selected in enumerate(selected_rows):
        modality = selected["modality"]
        idx = selected["cache_index"]
        original = (test_cache["images_uint8"][idx].float() / 255.0)
        z = (test_cache["z_full"][idx].float().unsqueeze(0).to(device))
        zmin = (test_cache["z_min"][idx].float().unsqueeze(0).to(device))
        reconstruction_z = (models[(modality, "Z",)](z)[0].detach().cpu().clamp(0, 1, ))
        reconstruction_zmin = (models[(modality, "Z_min",)](zmin)[0].detach().cpu().clamp(0, 1, ))
        z_np = (z[0].detach().cpu().numpy())
        zmin_np = (zmin[0].detach().cpu().numpy())
        original_np = (original.permute(1, 2, 0, ).numpy())
        reconstruction_z_np = (reconstruction_z.permute(1, 2, 0, ).numpy())
        reconstruction_zmin_np = (reconstruction_zmin.permute(1, 2, 0, ).numpy())
        ax_original = fig.add_subplot(outer[row_index, 0,])
        ax_original.imshow(np.clip(original_np, 0, 1, ))
        ax_original.set_title(f"{modality}\nOriginal image", fontsize=12, fontweight="bold", pad=8, )
        ax_original.axis("off")
        ax_z = fig.add_subplot(outer[row_index, 1,])
        ax_z.imshow(z_np, aspect="auto", interpolation="nearest", )
        ax_z.set_title(f"Full activation Z\n{tuple(z_np.shape)}", fontsize=12, fontweight="bold", pad=8, )
        ax_z.set_xlabel("Feature dimension", fontsize=9, )
        ax_z.set_ylabel("Visual token", fontsize=9, )
        ax_z.tick_params(labelsize=8, )
        ax_recon_z = fig.add_subplot(outer[row_index, 2,])
        ax_recon_z.imshow(np.clip(reconstruction_z_np, 0, 1, ))
        ax_recon_z.set_title(
            "Reconstruction from Z\n" + f"PSNR={selected['psnr_Z']:.2f} dB, " + f"SSIM={selected['ssim_Z']:.3f}",
            fontsize=11, fontweight="bold", pad=8, )
        ax_recon_z.axis("off")
        zmin_cell = outer[row_index, 3,].subgridspec(nrows=3, ncols=1, height_ratios=[1.0, 0.25, 1.0, ], hspace=0.0, )
        ax_zmin_title = fig.add_subplot(zmin_cell[0, 0,])
        ax_zmin_title.axis("off")
        ax_zmin_title.text(0.5, 0.18, f"Minimal activation $Z_{{min}}$\n{tuple(zmin_np.shape)}", ha="center",
                           va="bottom", fontsize=12, fontweight="bold", transform=ax_zmin_title.transAxes, )
        ax_zmin = fig.add_subplot(zmin_cell[1, 0,])
        ax_zmin.imshow(zmin_np, aspect="auto", interpolation="nearest", )
        ax_zmin.set_xlabel("Feature dimension", fontsize=9, )
        ax_zmin.set_ylabel("Latent", fontsize=9, )
        ax_zmin.tick_params(labelsize=8, )
        ax_zmin_bottom = fig.add_subplot(zmin_cell[2, 0,])
        ax_zmin_bottom.axis("off")
        ax_recon_zmin = fig.add_subplot(outer[row_index, 4,])
        ax_recon_zmin.imshow(np.clip(reconstruction_zmin_np, 0, 1, ))
        ax_recon_zmin.set_title("Reconstruction from $Z_{min}$\n" + f"PSNR={selected['psnr_Z_min']:.2f} dB, " + f"SSIM={selected['ssim_Z_min']:.3f}", fontsize=11, pad=8 )
        ax_recon_zmin.axis("off")
    fig.suptitle("PathVQA: Largest Observed Reconstruction-Privacy Gaps on the Test Set", fontsize=15,fontweight="bold", y=0.995, )
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.20, )
    plt.close(fig)
    print("\nLargest-gap activation + reconstruction figure saved:")
    print(output_path)
    print("\nSelected-example metadata saved:")
    print(selection_path)

def main():
    print("\n" + "=" * 118)
    print("CAUSALSPLIT-VQA - PATHVQA RECONSTRUCTION PRIVACY ATTACK")
    print("Z vs Z_min | Client-1 / Client-2 / Client-3")
    print("=" * 118)
    if not SPLITFED_SCRIPT.exists():
        raise FileNotFoundError(
            f"Could not find  CE SplitFed script. Tried:\n" + "\n".join(str(p) for p in SPLITFED_SCRIPT_CANDIDATES))
    sf = load_module("causalsplit_splitfed_ce", SPLITFED_SCRIPT)
    project_root = sf.PROJECT_ROOT
    output_dir = project_root / "step8_reconstruction_privacy_attack_pathvqa"
    cache_dir = output_dir / "activation_cache"
    checkpoint_dir = output_dir / "attacker_checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "reconstruction_privacy_results_pathvqa.json"
    figure_path = output_dir / "reconstruction_largest_gap_examples_Z_vs_Zmin_pathvqa.png"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("SplitFed script:", SPLITFED_SCRIPT)
    print("Stage-4 script:", sf.STAGE4_SCRIPT)
    print("MCSR checkpoint:", sf.MCSR_CHECKPOINT)
    s4 = sf.load_python_module("causalsplit_stage4_attack", sf.STAGE4_SCRIPT)
    mcsr_ckpt = sf.safe_torch_load(sf.MCSR_CHECKPOINT, device)
    if mcsr_ckpt.get("architecture", None) != "latent_mcsr":
        raise RuntimeError("Expected latent_mcsr checkpoint")
    num_latents = int(mcsr_ckpt["num_latents"])
    cfg = mcsr_ckpt.get("model_config", {})
    visual_dim_ckpt = int(cfg.get("visual_dim", 384))
    question_dim_ckpt = int(cfg.get("question_dim", 768))
    num_heads = int(cfg.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(cfg.get("dropout", 0.10))
    print(f"Latent K={num_latents}")
    print(f"Z     = [B, 196, {visual_dim_ckpt}]")
    print(f"Z_min = [B, {num_latents}, {visual_dim_ckpt}]")
    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device)
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt or question_dim != question_dim_ckpt:
        raise RuntimeError("Feature dimension mismatch with MCSR checkpoint")
    mcsr = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
                                                 num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(
        device)
    mcsr.load_state_dict(mcsr_ckpt["learner_state_dict"], strict=True)
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False
    # --------------------------------------------------------
    # cache split activations
    # --------------------------------------------------------
    train_cache = build_cache("train", sf, s4, feature_model, mcsr, device, cache_dir)
    val_cache = build_cache("validation", sf, s4, feature_model, mcsr, device, cache_dir)
    test_cache = build_cache("test", sf, s4, feature_model, mcsr, device, cache_dir)

    train_image_to_client, train_centroids = fit_train_client_partition(train_cache)
    assign_cache_to_clients(train_cache, train_centroids, fixed_train_mapping=train_image_to_client, )
    val_image_to_client = assign_cache_to_clients(val_cache, train_centroids, fixed_train_mapping=None, )
    test_image_to_client = assign_cache_to_clients(test_cache, train_centroids, fixed_train_mapping=None, )
    print_client_partition("train", train_cache)
    print_client_partition("validation", val_cache)
    print_client_partition("test", test_cache)
    partition_path = output_dir / "pathvqa_3client_visual_partition.json"
    with open(partition_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": "PathVQA", "partition_method": "image_level_frozen_vit_kmeans",
            "fit_on": "unique_train_images_only", "validation_test_assignment": "nearest_train_centroid",
            "clients": CLIENT_ORDER, "train_image_to_client": train_image_to_client,
            "validation_image_to_client": val_image_to_client, "test_image_to_client": test_image_to_client, }, f,
            indent=2, )
    print("\nPathVQA client partition saved:")
    print(partition_path)
    del feature_model, mcsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lpips_model = build_lpips(device)
    results = {"experiment": "PathVQA_reconstruction_attack_Z_vs_Zmin", "dataset": "PathVQA", "task": "binary_yes_no",
               "client_partition": "image_level_frozen_vit_kmeans", "num_latents": num_latents,
               "Z_shape": [196, visual_dim], "Z_min_shape": [num_latents, visual_dim],
               "same_attacker_architecture": True, "clients": {}, }
    # keep CPU copies for qualitative figure
    trained_models = {}
    pooled_real = {"Z": [], "Z_min": []}
    pooled_fake = {"Z": [], "Z_min": []}
    for modality in CLIENT_ORDER:
        results["clients"][modality] = {}
        for representation in REPRESENTATIONS:
            train_ds = AttackDataset(train_cache, modality, representation)
            val_ds = AttackDataset(val_cache, modality, representation)
            test_ds = AttackDataset(test_cache, modality, representation)
            model, ckpt_path = train_attacker(train_ds, val_ds, visual_dim, modality, representation, device,
                                              checkpoint_dir)
            metrics, real8, fake8 = evaluate(model, test_ds, device, lpips_model)
            results["clients"][modality][representation] = {"checkpoint": str(ckpt_path), "metrics": metrics, }
            pooled_real[representation].append(real8)
            pooled_fake[representation].append(fake8)
            trained_models[(modality, representation)] = copy.deepcopy(model).cpu()
            print("\n" + "-" * 95)
            print(f"TEST | {modality} | {representation}")
            print("-" * 95)
            print(f"MSE   : {metrics['mse']:.6f}")
            print(f"MAE   : {metrics['mae']:.6f}")
            print(f"NMSE  : {metrics['nmse']:.6f}")
            print(f"PSNR  : {metrics['psnr_db']:.4f} dB")
            print(f"SSIM  : {metrics['ssim']:.4f}")
            print("FID   :", f"{metrics['fid']:.4f}" if metrics['fid'] is not None else "N/A")
            print("LPIPS :", f"{metrics['lpips']:.4f}" if metrics['lpips'] is not None else "N/A")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    pooled = {}
    for representation in REPRESENTATIONS:
        weighted = {}
        for key in ["mse", "mae", "nmse", "psnr_db", "ssim", "lpips"]:
            num, den = 0.0, 0
            for modality in CLIENT_ORDER:
                m = results["clients"][modality][representation]["metrics"]
                value = m[key]
                n = m["num_samples"]
                if value is not None:
                    num += float(value) * n
                    den += n
            weighted[key] = num / den if den else None
        real8 = torch.cat(pooled_real[representation], dim=0)
        fake8 = torch.cat(pooled_fake[representation], dim=0)
        weighted["fid"] = pooled_fid(real8, fake8, device)
        weighted["num_samples"] = int(real8.size(0))
        pooled[representation] = weighted
    results["pooled_overall"] = pooled
    z = pooled["Z"]
    zm = pooled["Z_min"]
    results["Zmin_minus_Z"] = {"mse": zm["mse"] - z["mse"], "mae": zm["mae"] - z["mae"], "nmse": zm["nmse"] - z["nmse"],
                               "psnr_db": zm["psnr_db"] - z["psnr_db"], "ssim": zm["ssim"] - z["ssim"],
                               "fid": (zm["fid"] - z["fid"]) if zm["fid"] is not None and z[
                                   "fid"] is not None else None,
                               "lpips": (zm["lpips"] - z["lpips"]) if zm["lpips"] is not None and z[
                                   "lpips"] is not None else None, }
    for key in trained_models:
        trained_models[key] = trained_models[key].to(device).eval()
    save_qualitative(trained_models, test_cache, figure_path, device)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n" + "=" * 118)
    print("FINAL POOLED PRIVACY COMPARISON")
    print("=" * 118)
    print(f"Z     PSNR={z['psnr_db']:.4f} dB | SSIM={z['ssim']:.4f} | MSE={z['mse']:.6f}")
    print(f"Z_min PSNR={zm['psnr_db']:.4f} dB | SSIM={zm['ssim']:.4f} | MSE={zm['mse']:.6f}")
    if z["fid"] is not None and zm["fid"] is not None:
        print(f"Z     FID={z['fid']:.4f}")
        print(f"Z_min FID={zm['fid']:.4f}")
    if z["lpips"] is not None and zm["lpips"] is not None:
        print(f"Z     LPIPS={z['lpips']:.4f}")
        print(f"Z_min LPIPS={zm['lpips']:.4f}")
    print("\nDesired privacy trend:")
    print("  Z_min: lower PSNR, lower SSIM, higher FID, higher LPIPS, higher MSE/NMSE than Z")
    print("\nResults:", results_path)
    print("Figure :", figure_path)
    print("=" * 118 + "\n")

if __name__ == "__main__":
    main()
