# ============================================================
# 8_reconstruction_privacy_attack_vqarad_random3client.py
# CausalSplit-VQA: VQA-RAD reconstruction privacy attack on Z vs Z_min
# ============================================================
#
# Uses the SAME deterministic uniform-random C1/C2/C3 partition as  VQA-RAD SplitFed code.
# For each client, trains two separate attackers with the SAME architecture:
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
SPLITFED_SCRIPT_CANDIDATES = [SCRIPT_DIR / "7_SplitFed_3client_uniform_random_CE_VQARAD_fixed_v2.py",
                              SCRIPT_DIR / "7_splitfed_3client_uniform_random_CE_VQARAD_fixed_v2.py",
                              SCRIPT_DIR / "7_SplitFed_3client_modality_CE_with_tensor_visualization.py",
                              SCRIPT_DIR / "7_splitfed_3client_modality_CE_with_tensor_visualization.py",
                              SCRIPT_DIR / "7_SplitFed_3client_uniform_random_CE_KD_VQARAD.py",
                              SCRIPT_DIR / "7_splitfed_3client_uniform_random_CE_KD_VQARAD.py", ]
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
ATTACKER_DIM = 256
ATTACKER_HEADS = 4
ATTACKER_DROPOUT = 0.10
SPATIAL_GRID = 14
LAMBDA_L1 = 1.0
LAMBDA_MSE = 0.25
LAMBDA_SSIM = 0.20
USE_CACHE = True
REUSE_EXISTING_ATTACKER_CHECKPOINTS = True
CACHE_ACTIVATIONS_FP16 = True
COMPUTE_FID = True
COMPUTE_LPIPS = True
CLIENT_ORDER = ["C1", "C2", "C3"]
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
            nn.Conv2d(64, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid(), )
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
    path = cache_path(cache_dir, split)
    if USE_CACHE and path.exists():
        cache = safe_load(path, "cpu")
        cached_clients = set(cache.get("client_ids", cache.get("modalities", [])))
        if not cached_clients or cached_clients.issubset(set(CLIENT_ORDER)):
            print(f"\nLoading cache: {path}")
            return cache
        print("Old modality cache detected; rebuilding with C1/C2/C3 random partition.")
    _, loader = sf.build_original_loader(s4, split)
    images_all, z_all, zmin_all = [], [], []
    names, questions, indices = [], [], []
    print("\n" + "=" * 100)
    print(f"PRECOMPUTING {split.upper()} SPLIT ACTIVATIONS")
    print("=" * 100)
    feature_model.eval();
    mcsr.eval()
    for bi, batch in enumerate(loader):
        images = batch["image"].to(device)
        qs = batch["question"]
        img_names = batch["img_name"]
        dataset_indices = batch["dataset_index"]
        z, q, grounding = feature_model.extract(images, qs)
        zmin, latent_attention = mcsr(z, q)
        target = (image_to_01(images) * 255.0).round().clamp(0, 255).to(torch.uint8)
        images_all.append(target.cpu())
        z_all.append(z.detach().cpu().half() if CACHE_ACTIVATIONS_FP16 else z.detach().cpu())
        zmin_all.append(zmin.detach().cpu().half() if CACHE_ACTIVATIONS_FP16 else zmin.detach().cpu())
        for b in range(len(qs)):
            names.append(str(img_names[b]));
            questions.append(str(qs[b]));
            indices.append(int(dataset_indices[b]))
        if (bi + 1) % 25 == 0:
            print(f"  {sum(x.size(0) for x in images_all)}")
    images_tensor = torch.cat(images_all, dim=0)
    z_tensor = torch.cat(z_all, dim=0)
    zmin_tensor = torch.cat(zmin_all, dim=0)
    n = int(images_tensor.size(0))
    client_assignments, client_indices = sf.build_uniform_random_client_partition(num_samples=n, split=split)
    cache = {"images_uint8": images_tensor, "z_full": z_tensor, "z_min": zmin_tensor,
        "client_ids": list(client_assignments), "modalities": list(client_assignments),
        "client_indices": {c: [int(i) for i in client_indices[c]] for c in CLIENT_ORDER}, "img_names": names,
        "questions": questions, "dataset_indices": indices, "partition_strategy": "deterministic_uniform_random",
        "partition_seed": int(getattr(sf, "CLIENT_PARTITION_SEED", 42)), }
    print(f"\n{split.upper()} random client partition:")
    counts = Counter(client_assignments)
    for c in CLIENT_ORDER: print(f"  {c:<8}: {counts[c]}")
    print(f"  Total   : {n}")
    if USE_CACHE:
        torch.save(cache, str(path));
        print(f"Saved: {path}")
    return cache

class AttackDataset(Dataset):
    def __init__(self, cache, client_id, representation):
        self.cache = cache;
        self.client_id = client_id;
        self.representation = representation
        assignments = cache.get("client_ids", cache.get("modalities", []))
        self.indices = [i for i, c in enumerate(assignments) if c == client_id]
        if len(self.indices) == 0: raise RuntimeError(f"No samples for {client_id}")
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        source = self.indices[idx]
        tokens = self.cache["z_full"][source] if self.representation == "Z" else self.cache["z_min"][source]
        return {"tokens": tokens.float(), "image": self.cache["images_uint8"][source].float() / 255.0,
                "source_index": source, "client_id": self.client_id}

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

def checkpoint_path(checkpoint_dir, client_id, representation):
    c = client_id.replace("-", "").replace(" ", "_")
    r = representation.replace("_", "")
    return checkpoint_dir / f"attacker_{c}_{r}.pth"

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

def load_existing_attacker(input_dim, client_id, representation, device, checkpoint_dir):
    """Load an already-trained attacker checkpoint if it exists."""
    path = checkpoint_path(checkpoint_dir, client_id, representation)
    if not path.exists():
        return None, path
    checkpoint = safe_load(path, device)
    model = TokenReconstructionAttacker(input_dim=input_dim, hidden_dim=ATTACKER_DIM, heads=ATTACKER_HEADS,
        grid=SPATIAL_GRID, dropout=ATTACKER_DROPOUT, ).to(device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval()
    print("\n" + "=" * 110)
    print(f"REUSING TRAINED ATTACKER | {client_id} | {representation}")
    print("=" * 110)
    print(f"Checkpoint: {path}")
    if isinstance(checkpoint, dict):
        if "best_epoch" in checkpoint:
            print(f"Best epoch: {checkpoint['best_epoch']}")
        if "best_val_loss" in checkpoint:
            print(f"Best val loss: {checkpoint['best_val_loss']:.6f}")
    return model, path

def train_attacker(train_ds, val_ds, input_dim, client_id, representation, device, checkpoint_dir):
    print("\n" + "=" * 110)
    print(f"TRAIN ATTACKER | {client_id} | {representation}")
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
    path = checkpoint_path(checkpoint_dir, client_id, representation)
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
            torch.save({"client_id": client_id, "representation": representation, "best_epoch": best_epoch,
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
    Select ONE test example per client where the naturally observed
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
    for client_id in CLIENT_ORDER:
        candidates = [i for i, m in enumerate(test_cache["client_ids"]) if m == client_id]
        if len(candidates) == 0:
            raise RuntimeError(f"No TEST sample found for client {client_id}")
        best_row = None
        for idx in candidates:
            target = (test_cache["images_uint8"][idx].float().unsqueeze(0) / 255.0).to(device)
            z = (test_cache["z_full"][idx].float().unsqueeze(0).to(device))
            zmin = (test_cache["z_min"][idx].float().unsqueeze(0).to(device))
            reconstruction_z = (models[(client_id, "Z",)](z).clamp(0, 1, ))
            reconstruction_zmin = (models[(client_id, "Z_min",)](zmin).clamp(0, 1, ))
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
            candidate_row = {"client_id": client_id,
                "cache_index": int(idx),
                "dataset_index": int(test_cache["dataset_indices"][idx]),
                "img_name": str(test_cache["img_names"][idx]),
                "question": str(test_cache["questions"][idx]),
                "mse_Z": float(mse_z),
                "mse_Z_min": float(mse_zmin),
                "psnr_Z": float(psnr_z),
                "psnr_Z_min": float(psnr_zmin),
                "ssim_Z": float(ssim_z),
                "ssim_Z_min": float(ssim_zmin),
                "delta_psnr_Z_minus_Zmin": float(delta_psnr),
                "delta_ssim_Z_minus_Zmin": float(delta_ssim),
                "delta_mse_Zmin_minus_Z": float(delta_mse),
                "gap_score": float(gap_score), }
            if (best_row is None or candidate_row["gap_score"] > best_row["gap_score"]):
                best_row = candidate_row
        selected.append(best_row)
        print(f"\n{client_id}:")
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
    outer = fig.add_gridspec(nrows=3, ncols=5,
        width_ratios=[1.10, 1.45, 1.10, 1.45, 1.10, ],
        hspace=0.34, wspace=0.24, )
    for row_index, selected in enumerate(selected_rows):
        client_id = selected["client_id"]
        idx = selected["cache_index"]
        original = (test_cache["images_uint8"][idx].float() / 255.0)
        z = (test_cache["z_full"][idx].float().unsqueeze(0).to(device))
        zmin = (test_cache["z_min"][idx].float().unsqueeze(0).to(device))
        reconstruction_z = (models[(client_id, "Z",)](z)[0].detach().cpu().clamp(0, 1, ))
        reconstruction_zmin = (models[(client_id, "Z_min",)](zmin)[0].detach().cpu().clamp(0, 1, ))
        z_np = (z[0].detach().cpu().numpy())
        zmin_np = (zmin[0].detach().cpu().numpy())
        original_np = (original.permute(1, 2, 0, ).numpy())
        reconstruction_z_np = (reconstruction_z.permute(1, 2, 0, ).numpy())
        reconstruction_zmin_np = (reconstruction_zmin.permute(1, 2, 0, ).numpy())
        ax_original = fig.add_subplot(outer[row_index, 0,])
        ax_original.imshow(np.clip(original_np, 0, 1, ))
        ax_original.set_title(f"{client_id}\nOriginal image", fontsize=12, fontweight="bold", pad=8, )
        ax_original.axis("off")
        ax_z = fig.add_subplot(outer[row_index, 1,])
        ax_z.imshow(z_np, aspect="auto", interpolation="nearest", )
        ax_z.set_title(f"Full activation Z\n{tuple(z_np.shape)}", fontsize=12, fontweight="bold", pad=8, )
        ax_z.set_xlabel("Feature dimension", fontsize=9, )
        ax_z.set_ylabel("Visual token", fontsize=9, )
        ax_z.tick_params(labelsize=8, )

        # RECONSTRUCTION FROM Z
        ax_recon_z = fig.add_subplot(outer[row_index, 2,])
        ax_recon_z.imshow(np.clip(reconstruction_z_np, 0, 1, ))
        ax_recon_z.set_title(
            "Reconstruction from Z\n" + f"PSNR={selected['psnr_Z']:.2f} dB, " + f"SSIM={selected['ssim_Z']:.3f}",
            fontsize=11, fontweight="bold", pad=8, )
        ax_recon_z.axis("off")
        zmin_cell = outer[row_index, 3,].subgridspec(nrows=3, ncols=1,
            height_ratios=[1.0, 0.25, 1.0, ],
            hspace=0.0, )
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
        ax_recon_zmin.set_title(
            "Reconstruction from $Z_{min}$\n" + f"PSNR={selected['psnr_Z_min']:.2f} dB, " + f"SSIM={selected['ssim_Z_min']:.3f}", fontsize=11, fontweight="bold", pad=8, )
        ax_recon_zmin.axis("off")
    fig.suptitle("Largest Observed Reconstruction-Privacy Gaps on the Test Set", fontsize=15, fontweight="bold",
        y=0.995, )
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.20, )
    plt.close(fig)
    print("\nLargest-gap activation + reconstruction figure saved:")
    print(output_path)
    print("\nSelected-example metadata saved:")
    print(selection_path)

def main():
    print("\n" + "=" * 118)
    print("CAUSALSPLIT-VQA - RECONSTRUCTION PRIVACY ATTACK")
    print("Z vs Z_min | VQA-RAD | C1 / C2 / C3 uniform random clients")
    print("=" * 118)
    if not SPLITFED_SCRIPT.exists():
        raise FileNotFoundError(
            f"Could not find  CE SplitFed script. Tried:\n" + "\n".join(str(p) for p in SPLITFED_SCRIPT_CANDIDATES))
    sf = load_module("causalsplit_splitfed_vqarad", SPLITFED_SCRIPT)
    project_root = sf.PROJECT_ROOT
    output_dir = project_root / "step8_reconstruction_privacy_attack_vqarad_random3client"
    cache_dir = output_dir / "activation_cache"
    checkpoint_dir = output_dir / "attacker_checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "reconstruction_privacy_results_vqarad.json"
    figure_path = output_dir / "reconstruction_vqarad_largest_gap_examples_Z_vs_Zmin.png"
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
        num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(device)
    mcsr.load_state_dict(mcsr_ckpt["learner_state_dict"], strict=True)
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False
    train_cache = build_cache("train", sf, s4, feature_model, mcsr, device, cache_dir)
    val_cache = build_cache("validation", sf, s4, feature_model, mcsr, device, cache_dir)
    test_cache = build_cache("test", sf, s4, feature_model, mcsr, device, cache_dir)
    del feature_model, mcsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lpips_model = build_lpips(device)
    results = {"experiment": "reconstruction_attack_Z_vs_Zmin_vqarad_random3client", "dataset": "VQA-RAD",
        "client_partition": "deterministic_uniform_random",
        "partition_seed": int(getattr(sf, "CLIENT_PARTITION_SEED", 42)), "client_ids": CLIENT_ORDER,
        "num_latents": num_latents, "Z_shape": [196, visual_dim], "Z_min_shape": [num_latents, visual_dim],
        "same_attacker_architecture": True, "clients": {}, }
    trained_models = {}
    pooled_real = {"Z": [], "Z_min": []}
    pooled_fake = {"Z": [], "Z_min": []}
    for client_id in CLIENT_ORDER:
        results["clients"][client_id] = {}
        for representation in REPRESENTATIONS:
            train_ds = AttackDataset(train_cache, client_id, representation)
            val_ds = AttackDataset(val_cache, client_id, representation)
            test_ds = AttackDataset(test_cache, client_id, representation)
            model = None
            ckpt_path = checkpoint_path(checkpoint_dir, client_id, representation)
            if REUSE_EXISTING_ATTACKER_CHECKPOINTS:
                model, ckpt_path = load_existing_attacker(visual_dim, client_id, representation, device, checkpoint_dir)
            if model is None:
                model, ckpt_path = train_attacker(train_ds, val_ds, visual_dim, client_id, representation, device,
                    checkpoint_dir)
            metrics, real8, fake8 = evaluate(model, test_ds, device, lpips_model)
            results["clients"][client_id][representation] = {"checkpoint": str(ckpt_path), "metrics": metrics}
            pooled_real[representation].append(real8);
            pooled_fake[representation].append(fake8)
            trained_models[(client_id, representation)] = copy.deepcopy(model).cpu()
            print("\n" + "-" * 95);
            print(f"TEST | {client_id} | {representation}");
            print("-" * 95)
            print(f"MSE   : {metrics['mse']:.6f}");
            print(f"MAE   : {metrics['mae']:.6f}");
            print(f"NMSE  : {metrics['nmse']:.6f}")
            print(f"PSNR  : {metrics['psnr_db']:.4f} dB");
            print(f"SSIM  : {metrics['ssim']:.4f}")
            print("FID   :", f"{metrics['fid']:.4f}" if metrics['fid'] is not None else "N/A")
            print("LPIPS :", f"{metrics['lpips']:.4f}" if metrics['lpips'] is not None else "N/A")
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    # pooled overall metrics
    pooled = {}
    for representation in REPRESENTATIONS:
        weighted = {}
        for key in ["mse", "mae", "nmse", "psnr_db", "ssim", "lpips"]:
            num, den = 0.0, 0
            for client_id in CLIENT_ORDER:
                m = results["clients"][client_id][representation]["metrics"]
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
        "fid": (zm["fid"] - z["fid"]) if zm["fid"] is not None and z["fid"] is not None else None,
        "lpips": (zm["lpips"] - z["lpips"]) if zm["lpips"] is not None and z["lpips"] is not None else None, }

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
