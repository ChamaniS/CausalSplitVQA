# ============================================================
# 11_membership_inference_SLAKE.py
# CausalSplit-VQA — SLAKE Representation-Level Membership Inference
# ============================================================
#
# This version follows the SAME data-loading path as the working
# SLAKE reconstruction-attack code:
#   SplitFed script -> build_original_loader(...) -> Stage-4 model.
#
# It compares membership leakage from:
#   1) Q-only baseline
#   2) Full-Z + q
#   3) Z_min + q
#
# Membership definition:
#   member     = original SLAKE TRAIN sample
#   non-member = original SLAKE TEST sample
#
# IMPORTANT:
#   - SAME image-grouped attack splits are used for all representations.
#   - The same attacker architecture/hyperparameters are used.
#   - Full-Z is mean pooled over 196 tokens.
#   - Z_min is mean pooled over K tokens (K=1 for final SLAKE setting).
#   - q is the transmitted 768-D question embedding.
#   - The MCSR and encoders are frozen.
#
# Optional per-modality results are also reported using the SAME
# MRI / X-Ray / Other resolver as the SLAKE SplitFed/reconstruction code.
#
# Lower attack ROC-AUC / balanced accuracy (closer to 0.5) means
# lower empirical membership leakage under this attack.
# ============================================================

import sys
import csv
import json
import random
import importlib.util
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, )

import matplotlib.pyplot as plt

# ============================================================
# PATHS: FOLLOW THE WORKING RECONSTRUCTION SCRIPT
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

SPLITFED_SCRIPT_CANDIDATES = [SCRIPT_DIR / "9_splitfed_3client_modality_ce.py",
                              SCRIPT_DIR / "7_SplitFed_3client_modality_CE.py",
                              SCRIPT_DIR / "7_splitfed_3client_modality_ce.py",
                              SCRIPT_DIR / "7_SplitFed_3client_modality_CE_correct_only_visualization.py", ]

SPLITFED_SCRIPT = None
for p in SPLITFED_SCRIPT_CANDIDATES:
    if p.exists():
        SPLITFED_SCRIPT = p
        break

if SPLITFED_SCRIPT is None:
    SPLITFED_SCRIPT = SPLITFED_SCRIPT_CANDIDATES[0]

# ============================================================
# SETTINGS
# ============================================================

SEED = 42

# Final SLAKE operating point.
TARGET_K = 1

FEATURE_BATCH_SIZE = 16
NUM_WORKERS = 0

USE_CACHE = True
CACHE_FP16 = True

# Attack split is image-grouped to avoid QA pairs for the same image
# appearing in both attacker-train and attacker-test.
ATTACK_TRAIN_FRACTION = 0.60
ATTACK_VAL_FRACTION = 0.20
ATTACK_TEST_FRACTION = 0.20

# Attacker
ATTACK_BATCH_SIZE = 64
ATTACK_HIDDEN_DIM = 256
ATTACK_DROPOUT = 0.30
ATTACK_LR = 1e-3
ATTACK_WEIGHT_DECAY = 1e-4
ATTACK_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 12

# Repeated attacker splits
ATTACK_SEEDS = [42, 43, 44, 45, 46]

# Evaluate pooled overall and the same three SLAKE SplitFed clients.
CLIENT_ORDER = ["MRI", "X-Ray", "Other"]

# Realistic attacker sees transmitted q plus transmitted visual representation.
REPRESENTATIONS = {"Q-only": "q_only", "Full-Z + q": "full_q", "Z_min + q": "zmin_q", }

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# BASIC HELPERS
# ============================================================

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_load(path, device="cpu"):
    return torch.load(str(path), map_location=device)


def normalize_image_name(x):
    return str(x).strip().lower()


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, }


def count_members(rows):
    return sum(int(r["membership"]) for r in rows)


# ============================================================
# CACHE BUILDING
# FOLLOWS THE SAME ORIGINAL-LOADER / MODALITY-RESOLVER PATH
# AS THE WORKING RECONSTRUCTION ATTACK.
# ============================================================

def cache_path(cache_dir, split):
    return cache_dir / f"{split}_membership_features.pt"


@torch.no_grad()
def build_cache(split, sf, s4, feature_model, mcsr, device, cache_dir):
    path = cache_path(cache_dir, split)

    if USE_CACHE and path.exists():
        print(f"\nLoading cache: {path}")
        cache = safe_load(path, "cpu")

        required = {"z_full", "z_min", "q", "modalities", "img_names", "questions", "dataset_indices", }
        missing = required - set(cache.keys())
        if missing:
            raise RuntimeError(f"Existing cache is missing keys {sorted(missing)}.\n"
            f"Delete this cache and rerun:\n{path}")
        return cache

    # EXACT same mechanism used in your reconstruction script.
    _, loader = sf.build_original_loader(s4, split)

    raw_rows = sf.load_raw_slake_metadata(s4.SLAKE_ROOT, split)
    resolver = sf.ModalityResolver(raw_rows)

    z_all = []
    zmin_all = []
    q_all = []

    modalities = []
    names = []
    questions = []
    indices = []

    print("\n" + "=" * 100)
    print(f"PRECOMPUTING {split.upper()} REPRESENTATIONS")
    print("=" * 100)

    feature_model.eval()
    mcsr.eval()

    for bi, batch in enumerate(loader):
        images = batch["image"].to(device)
        qs = batch["question"]
        img_names = batch["img_name"]
        dataset_indices = batch["dataset_index"]

        z, q, _ = feature_model.extract(images, qs)
        zmin, _ = mcsr(z, q)

        if z.dim() != 3:
            raise RuntimeError(f"Expected Z [B,N,D], got {tuple(z.shape)}")

        if zmin.dim() != 3 or zmin.size(1) != TARGET_K:
            raise RuntimeError(f"Expected Z_min [B,{TARGET_K},D], got {tuple(zmin.shape)}")

        z_all.append(z.detach().cpu().half() if CACHE_FP16 else z.detach().cpu())
        zmin_all.append(zmin.detach().cpu().half() if CACHE_FP16 else zmin.detach().cpu())
        q_all.append(q.detach().cpu().half() if CACHE_FP16 else q.detach().cpu())

        for b in range(len(qs)):
            raw_modality = resolver.resolve(img_names[b], qs[b])
            modality = sf.canonical_client_modality(raw_modality)

            modalities.append(modality)
            names.append(str(img_names[b]))
            questions.append(str(qs[b]))

            idx_obj = dataset_indices[b]
            if torch.is_tensor(idx_obj):
                indices.append(int(idx_obj.item()))
            else:
                indices.append(int(idx_obj))

        if (bi + 1) % 25 == 0:
            done = sum(x.size(0) for x in z_all)
            print(f"  extracted {done}")

    cache = {"z_full": torch.cat(z_all, dim=0), "z_min": torch.cat(zmin_all, dim=0), "q": torch.cat(q_all, dim=0),
        "modalities": modalities, "img_names": names, "questions": questions, "dataset_indices": indices, }

    print(f"\n{split.upper()} partition:")
    counts = Counter(modalities)
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: {counts[client]}")
    print(f"  TOTAL   : {len(modalities)}")

    if USE_CACHE:
        torch.save(cache, str(path))
        print("Saved:", path)

    return cache


# ============================================================
# CONVERT CACHE -> ATTACK ROWS
# ============================================================

def cache_to_rows(cache, membership):
    rows = []

    n = len(cache["img_names"])

    for i in range(n):
        z = cache["z_full"][i].float()  # [196,384]
        zmin = cache["z_min"][i].float()  # [K,384]
        q = cache["q"][i].float()  # [768]

        full_pooled = z.mean(dim=0)
        zmin_pooled = zmin.mean(dim=0)

        q_only = q
        full_q = torch.cat([full_pooled, q], dim=0)
        zmin_q = torch.cat([zmin_pooled, q], dim=0)

        rows.append({"membership": int(membership), "image_name": normalize_image_name(cache["img_names"][i]),
            "dataset_index": int(cache["dataset_indices"][i]), "question": str(cache["questions"][i]),
            "modality": str(cache["modalities"][i]), "q_only": q_only.numpy().astype(np.float32),
            "full_q": full_q.numpy().astype(np.float32), "zmin_q": zmin_q.numpy().astype(np.float32), })

    return rows


# ============================================================
# BUILD A BALANCED MEMBER/NONMEMBER POOL
# ============================================================

def balanced_pool(member_rows, nonmember_rows, seed, modality=None):
    if modality is not None:
        member_rows = [r for r in member_rows if r["modality"] == modality]
        nonmember_rows = [r for r in nonmember_rows if r["modality"] == modality]

    if len(member_rows) == 0 or len(nonmember_rows) == 0:
        raise RuntimeError(f"No usable member/non-member rows for modality={modality}")

    rng = np.random.default_rng(seed)

    n = min(len(member_rows), len(nonmember_rows))

    member_idx = rng.choice(len(member_rows), size=n, replace=False, )
    nonmember_idx = rng.choice(len(nonmember_rows), size=n, replace=False, )

    rows = [member_rows[int(i)] for i in member_idx]
    rows += [nonmember_rows[int(i)] for i in nonmember_idx]

    rng.shuffle(rows)

    return rows


# ============================================================
# IMAGE-GROUPED ATTACK SPLIT
# ============================================================

def split_rows_by_image(rows, seed):
    """
    Stratify by membership label at image level.

    All QA pairs belonging to one image remain within one attacker split.
    """
    grouped = {0: defaultdict(list), 1: defaultdict(list), }

    for r in rows:
        grouped[int(r["membership"])][r["image_name"]].append(r)

    rng = np.random.default_rng(seed)

    out = {"train": [], "val": [], "test": [], }

    for membership in [0, 1]:
        image_names = list(grouped[membership].keys())

        if len(image_names) < 5:
            raise RuntimeError(f"Too few unique images for membership={membership}: "
            f"{len(image_names)}")

        rng.shuffle(image_names)

        n = len(image_names)

        n_train = max(1, int(round(ATTACK_TRAIN_FRACTION * n)), )
        n_val = max(1, int(round(ATTACK_VAL_FRACTION * n)), )

        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        train_images = image_names[:n_train]
        val_images = image_names[n_train:n_train + n_val]
        test_images = image_names[n_train + n_val:]

        for name in train_images:
            out["train"].extend(grouped[membership][name])

        for name in val_images:
            out["val"].extend(grouped[membership][name])

        for name in test_images:
            out["test"].extend(grouped[membership][name])

    # Leak check.
    sets = {split: set(r["image_name"] for r in out[split]) for split in out}

    if sets["train"] & sets["val"]:
        raise RuntimeError("Image leakage: train vs val")
    if sets["train"] & sets["test"]:
        raise RuntimeError("Image leakage: train vs test")
    if sets["val"] & sets["test"]:
        raise RuntimeError("Image leakage: val vs test")

    # Also ensure both labels exist in each split.
    for split in ["train", "val", "test"]:
        labels = set(int(r["membership"]) for r in out[split])
        if labels != {0, 1}:
            raise RuntimeError(f"Attack split {split} does not contain both membership classes.")

    return out


# ============================================================
# ATTACK DATASET / MODEL
# ============================================================

class AttackDataset(Dataset):
    def __init__(self, rows, feature_key):
        self.x = np.stack([r[feature_key] for r in rows], axis=0, ).astype(np.float32)

        self.y = np.asarray([r["membership"] for r in rows], dtype=np.float32, )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.x[idx]), torch.tensor(self.y[idx], dtype=torch.float32, ),)


class MembershipAttackMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.net = nn.Sequential(nn.Linear(input_dim, ATTACK_HIDDEN_DIM), nn.ReLU(inplace=True),
            nn.Dropout(ATTACK_DROPOUT),

            nn.Linear(ATTACK_HIDDEN_DIM, ATTACK_HIDDEN_DIM // 2, ), nn.ReLU(inplace=True), nn.Dropout(ATTACK_DROPOUT),

            nn.Linear(ATTACK_HIDDEN_DIM // 2, 1, ), )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def standardize_using_train(train_rows, val_rows, test_rows, feature_key, ):
    x_train = np.stack([r[feature_key] for r in train_rows], axis=0, ).astype(np.float32)

    mu = x_train.mean(axis=0, keepdims=True, )
    sigma = x_train.std(axis=0, keepdims=True, )
    sigma = np.maximum(sigma, 1e-6, )

    transformed = {}

    for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows), ]:
        rr = []

        for row in rows:
            new_row = dict(row)
            new_row[feature_key] = ((row[feature_key][None, :] - mu) / sigma)[0].astype(np.float32)

            rr.append(new_row)

        transformed[split_name] = rr

    return (transformed["train"], transformed["val"], transformed["test"],)


def make_loader(rows, feature_key, shuffle):
    return DataLoader(AttackDataset(rows, feature_key, ), batch_size=ATTACK_BATCH_SIZE, shuffle=shuffle,
        num_workers=0, )


# ============================================================
# ATTACK METRICS
# ============================================================

def tpr_at_fpr(y_true, y_prob, target_fpr):
    fpr, tpr, _ = roc_curve(y_true, y_prob, )

    valid = np.where(fpr <= target_fpr)[0]

    if len(valid) == 0:
        return 0.0

    return float(np.max(tpr[valid]))


def evaluate_attacker(model, loader, device):
    model.eval()

    y_true = []
    y_prob = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)

            logits = model(x)
            prob = torch.sigmoid(logits)

            y_true.extend(y.cpu().numpy().tolist())
            y_prob.extend(prob.cpu().numpy().tolist())

    y_true = np.asarray(y_true, dtype=np.int64, )
    y_prob = np.asarray(y_prob, dtype=np.float64, )
    y_pred = (y_prob >= 0.5).astype(np.int64)

    if len(np.unique(y_true)) != 2:
        raise RuntimeError("ROC-AUC cannot be computed because only one membership "
                           "class is present in this attack split.")

    return {"accuracy": float(accuracy_score(y_true, y_pred, )),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred, )),
        "precision": float(precision_score(y_true, y_pred, zero_division=0, )),
        "recall": float(recall_score(y_true, y_pred, zero_division=0, )),
        "f1": float(f1_score(y_true, y_pred, zero_division=0, )), "roc_auc": float(roc_auc_score(y_true, y_prob, )),
        "tpr_at_fpr_10pct": tpr_at_fpr(y_true, y_prob, 0.10, ), "tpr_at_fpr_1pct": tpr_at_fpr(y_true, y_prob, 0.01, ),
        "y_true": y_true, "y_prob": y_prob, "y_pred": y_pred, }


# ============================================================
# ATTACK TRAINING
# ============================================================

def train_one_attacker(train_rows, val_rows, test_rows, feature_key, device, seed, ):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    (train_rows, val_rows, test_rows,) = standardize_using_train(train_rows, val_rows, test_rows, feature_key, )

    train_loader = make_loader(train_rows, feature_key, shuffle=True, )
    val_loader = make_loader(val_rows, feature_key, shuffle=False, )
    test_loader = make_loader(test_rows, feature_key, shuffle=False, )

    input_dim = int(len(train_rows[0][feature_key]))

    model = MembershipAttackMLP(input_dim=input_dim, ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=ATTACK_LR, weight_decay=ATTACK_WEIGHT_DECAY, )

    criterion = nn.BCEWithLogitsLoss()

    best_auc = -float("inf")
    best_epoch = -1
    best_state = None
    stale = 0

    for epoch in range(1, ATTACK_EPOCHS + 1, ):
        model.train()

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y, )

            optimizer.zero_grad(set_to_none=True, )
            loss.backward()
            optimizer.step()

        val_metrics = evaluate_attacker(model, val_loader, device, )

        val_auc = val_metrics["roc_auc"]

        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if stale >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("No membership attacker checkpoint was selected.")

    model.load_state_dict(best_state, strict=True, )
    model.to(device)

    test_metrics = evaluate_attacker(model, test_loader, device, )

    test_metrics["best_epoch"] = int(best_epoch)
    test_metrics["best_val_auc"] = float(best_auc)

    return (test_metrics, test_rows,)


# ============================================================
# REPEATED-SEED EVALUATION
# ============================================================

def summarize_runs(runs):
    metric_names = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "tpr_at_fpr_10pct",
        "tpr_at_fpr_1pct", ]

    return {key: mean_std([r[key] for r in runs]) for key in metric_names}


def run_attack_for_representation(balanced_rows, feature_key, display_name, device, scope_name, ):
    runs = []
    prediction_rows = []

    print("\n" + "=" * 108)
    print(f"MEMBERSHIP ATTACK | {scope_name} | {display_name}")
    print("=" * 108)

    for seed in ATTACK_SEEDS:
        split = split_rows_by_image(balanced_rows, seed, )

        train_rows = split["train"]
        val_rows = split["val"]
        test_rows = split["test"]

        print(f"\nSeed {seed} | "
        f"train={len(train_rows)} "
        f"(M={count_members(train_rows)}, "
        f"N={len(train_rows) - count_members(train_rows)}) | "
        f"val={len(val_rows)} "
        f"(M={count_members(val_rows)}, "
        f"N={len(val_rows) - count_members(val_rows)}) | "
        f"test={len(test_rows)} "
        f"(M={count_members(test_rows)}, "
        f"N={len(test_rows) - count_members(test_rows)})")

        metrics, standardized_test_rows = train_one_attacker(train_rows=train_rows, val_rows=val_rows,
            test_rows=test_rows, feature_key=feature_key, device=device, seed=seed, )

        print(f"  AUC={metrics['roc_auc']:.4f} | "
        f"bal-acc={metrics['balanced_accuracy']:.4f} | "
        f"acc={metrics['accuracy']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"TPR@10%FPR={metrics['tpr_at_fpr_10pct']:.4f}")

        runs.append({"seed": int(seed), "n_train": int(len(train_rows)), "n_val": int(len(val_rows)),
            "n_test": int(len(test_rows)), "best_epoch": metrics["best_epoch"], "best_val_auc": metrics["best_val_auc"],
            "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
            "precision": metrics["precision"], "recall": metrics["recall"], "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"], "tpr_at_fpr_10pct": metrics["tpr_at_fpr_10pct"],
            "tpr_at_fpr_1pct": metrics["tpr_at_fpr_1pct"], })

        for row, yt, yp, yhat in zip(standardized_test_rows, metrics["y_true"], metrics["y_prob"], metrics["y_pred"], ):
            prediction_rows.append({"scope": scope_name, "representation": display_name, "seed": int(seed),
                "image_name": row["image_name"], "dataset_index": int(row["dataset_index"]),
                "question": row["question"], "modality": row["modality"], "membership_true": int(yt),
                "membership_probability": float(yp), "membership_pred": int(yhat), })

    return {"scope": scope_name, "representation": display_name, "feature_key": feature_key, "runs": runs,
        "summary": summarize_runs(runs), "predictions": prediction_rows, }


# ============================================================
# ROC FIGURE
# ============================================================

def save_roc_figure(prediction_rows, output_path, title):
    fig = plt.figure(figsize=(6.5, 5.5), )
    ax = fig.add_subplot(111)

    by_rep = defaultdict(list)

    for row in prediction_rows:
        by_rep[row["representation"]].append(row)

    for rep, rows in by_rep.items():
        y_true = np.asarray([r["membership_true"] for r in rows], dtype=np.int64, )
        y_prob = np.asarray([r["membership_probability"] for r in rows], dtype=np.float64, )

        fpr, tpr, _ = roc_curve(y_true, y_prob, )

        pooled_auc = roc_auc_score(y_true, y_prob, )

        ax.plot(fpr, tpr, linewidth=2, label=f"{rep} (pooled AUC={pooled_auc:.3f})", )

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Random", )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=240, bbox_inches="tight", )
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 118)
    print("CAUSALSPLIT-VQA - SLAKE REPRESENTATION-LEVEL MEMBERSHIP INFERENCE")
    print("=" * 118)

    if not SPLITFED_SCRIPT.exists():
        raise FileNotFoundError(
            "Could not find SLAKE SplitFed script.\n" + "\n".join(str(p) for p in SPLITFED_SCRIPT_CANDIDATES))

    # Load the exact same SplitFed helper path used by reconstruction code.
    sf = load_module("causalsplit_splitfed_membership", SPLITFED_SCRIPT, )

    project_root = sf.PROJECT_ROOT

    output_dir = (project_root / f"step11_membership_inference_slake_K{TARGET_K}")
    cache_dir = (output_dir / "activation_cache")

    output_dir.mkdir(parents=True, exist_ok=True, )
    cache_dir.mkdir(parents=True, exist_ok=True, )

    summary_json = (output_dir / f"membership_inference_summary_slake_K{TARGET_K}.json")
    summary_csv = (output_dir / f"membership_inference_summary_slake_K{TARGET_K}.csv")
    predictions_csv = (output_dir / f"membership_inference_predictions_slake_K{TARGET_K}.csv")
    pooled_roc_png = (output_dir / f"membership_inference_ROC_pooled_slake_K{TARGET_K}.png")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), )

    print("SplitFed script:", SPLITFED_SCRIPT, )
    print("Stage-4 script:", sf.STAGE4_SCRIPT, )
    print("MCSR checkpoint:", sf.MCSR_CHECKPOINT, )
    print("Output directory:", output_dir, )

    # ========================================================
    # LOAD STAGE-4 + EXACT MCSR USED BY SPLITFED/RECONSTRUCTION
    # ========================================================

    s4 = sf.load_python_module("causalsplit_stage4_membership", sf.STAGE4_SCRIPT, )

    mcsr_ckpt = sf.safe_torch_load(sf.MCSR_CHECKPOINT, device, )

    if mcsr_ckpt.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("Expected latent_mcsr checkpoint.")

    num_latents = int(mcsr_ckpt["num_latents"])

    if num_latents != TARGET_K:
        raise RuntimeError(f"Expected final SLAKE K={TARGET_K}, "
        f"but SplitFed MCSR checkpoint has K={num_latents}.")

    cfg = mcsr_ckpt.get("model_config", {}, )

    visual_dim_ckpt = int(cfg.get("visual_dim", 384, ))
    question_dim_ckpt = int(cfg.get("question_dim", 768, ))
    num_heads = int(cfg.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(cfg.get("dropout", 0.10, ))

    print(f"Latent K={num_latents}")
    print(f"Z     = [B, 196, {visual_dim_ckpt}]")
    print(f"Z_min = [B, {num_latents}, {visual_dim_ckpt}]")

    feature_model = s4.FrozenFeatureModel().to(device)

    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )

    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False

    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)

    if (visual_dim != visual_dim_ckpt or question_dim != question_dim_ckpt):
        raise RuntimeError("Feature dimension mismatch with MCSR checkpoint.")

    mcsr = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
        num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(device)

    mcsr.load_state_dict(mcsr_ckpt["learner_state_dict"], strict=True, )

    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    # ========================================================
    # CACHE ORIGINAL TRAIN + TEST REPRESENTATIONS
    # ========================================================

    train_cache = build_cache("train", sf, s4, feature_model, mcsr, device, cache_dir, )

    test_cache = build_cache("test", sf, s4, feature_model, mcsr, device, cache_dir, )

    member_rows = cache_to_rows(train_cache, membership=1, )

    nonmember_rows = cache_to_rows(test_cache, membership=0, )

    print("\nCandidate membership pools:")
    print("  Members (TRAIN)     :", len(member_rows), )
    print("  Non-members (TEST)  :", len(nonmember_rows), )

    # ========================================================
    # OVERALL POOLED ATTACK
    # ========================================================

    all_results = {}
    all_prediction_rows = []

    pooled_rows = balanced_pool(member_rows, nonmember_rows, seed=SEED, modality=None, )

    pooled_members = count_members(pooled_rows)
    pooled_nonmembers = (len(pooled_rows) - pooled_members)

    print("\nBalanced pooled attack set:")
    print("  Members    :", pooled_members, )
    print("  Non-members:", pooled_nonmembers, )
    print("  Total      :", len(pooled_rows), )

    pooled_results = {}

    for display_name, feature_key in REPRESENTATIONS.items():
        result = run_attack_for_representation(balanced_rows=pooled_rows, feature_key=feature_key,
            display_name=display_name, device=device, scope_name="Pooled", )

        pooled_results[display_name] = result
        all_prediction_rows.extend(result["predictions"])

    all_results["Pooled"] = pooled_results

    pooled_predictions = [r for r in all_prediction_rows if r["scope"] == "Pooled"]

    save_roc_figure(pooled_predictions, pooled_roc_png, "SLAKE Membership Inference — Pooled", )

    # ========================================================
    # OPTIONAL PER-MODALITY ATTACKS
    # ========================================================

    for modality in CLIENT_ORDER:
        print("\n" + "#" * 118)
        print(f"PER-MODALITY MEMBERSHIP INFERENCE: {modality}")
        print("#" * 118)

        modality_rows = balanced_pool(member_rows, nonmember_rows, seed=SEED, modality=modality, )

        print(f"Balanced {modality}: "
        f"M={count_members(modality_rows)}, "
        f"N={len(modality_rows) - count_members(modality_rows)}, "
        f"total={len(modality_rows)}")

        modality_results = []

        # To reduce runtime, compare the two main transmitted representations
        # per modality. Q-only is already reported in pooled analysis.
        for display_name in ["Full-Z + q", "Z_min + q", ]:
            feature_key = REPRESENTATIONS[display_name]

            result = run_attack_for_representation(balanced_rows=modality_rows, feature_key=feature_key,
                display_name=display_name, device=device, scope_name=modality, )

            modality_results.append(result)
            all_prediction_rows.extend(result["predictions"])

        all_results[modality] = {r["representation"]: r for r in modality_results}

        modality_predictions = [r for r in all_prediction_rows if r["scope"] == modality]

        modality_roc = (
                output_dir / f"membership_inference_ROC_{modality.replace('-', '').replace(' ', '_')}_K{TARGET_K}.png")

        save_roc_figure(modality_predictions, modality_roc, f"SLAKE Membership Inference — {modality}", )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    if all_prediction_rows:
        with open(predictions_csv, "w", newline="", encoding="utf-8", ) as f:
            writer = csv.DictWriter(f, fieldnames=list(all_prediction_rows[0].keys()), )
            writer.writeheader()
            writer.writerows(all_prediction_rows)

    # ========================================================
    # COMPACT SUMMARY TABLE
    # ========================================================

    summary_rows = []

    for scope, rep_dict in all_results.items():
        for rep_name, result in rep_dict.items():
            s = result["summary"]

            summary_rows.append({"scope": scope, "representation": rep_name, "accuracy_mean": s["accuracy"]["mean"],
                "accuracy_std": s["accuracy"]["std"], "balanced_accuracy_mean": s["balanced_accuracy"]["mean"],
                "balanced_accuracy_std": s["balanced_accuracy"]["std"], "roc_auc_mean": s["roc_auc"]["mean"],
                "roc_auc_std": s["roc_auc"]["std"], "f1_mean": s["f1"]["mean"], "f1_std": s["f1"]["std"],
                "tpr_at_fpr_10pct_mean": s["tpr_at_fpr_10pct"]["mean"],
                "tpr_at_fpr_10pct_std": s["tpr_at_fpr_10pct"]["std"],
                "tpr_at_fpr_1pct_mean": s["tpr_at_fpr_1pct"]["mean"],
                "tpr_at_fpr_1pct_std": s["tpr_at_fpr_1pct"]["std"], })

    with open(summary_csv, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), )
        writer.writeheader()
        writer.writerows(summary_rows)

    # ========================================================
    # JSON SUMMARY
    # ========================================================

    json_results = {}

    for scope, rep_dict in all_results.items():
        json_results[scope] = {}

        for rep_name, result in rep_dict.items():
            json_results[scope][rep_name] = {"runs": result["runs"], "summary": result["summary"], }

    summary = {"dataset": "SLAKE", "experiment": "representation_level_membership_inference", "target_k": TARGET_K,
        "splitfed_script": str(SPLITFED_SCRIPT), "stage4_script": str(sf.STAGE4_SCRIPT),
        "mcsr_checkpoint": str(sf.MCSR_CHECKPOINT), "member_definition": "original SLAKE train split",
        "nonmember_definition": "original SLAKE test split",
        "representation_inputs": {"Q-only": "q", "Full-Z + q": "mean_pool(Full-Z) || q",
            "Z_min + q": "mean_pool(Z_min) || q", },
        "dimensions": {"visual_dim": visual_dim, "question_dim": question_dim,
            "full_attack_dim": visual_dim + question_dim, "zmin_attack_dim": visual_dim + question_dim,
            "q_only_dim": question_dim, },
        "attack_architecture": {"type": "2-layer MLP", "hidden_dim": ATTACK_HIDDEN_DIM, "dropout": ATTACK_DROPOUT,
            "optimizer": "AdamW", "lr": ATTACK_LR, "weight_decay": ATTACK_WEIGHT_DECAY, "epochs_max": ATTACK_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE, },
        "attack_split_protocol": {"grouped_by": "image_name", "train_fraction": ATTACK_TRAIN_FRACTION,
            "validation_fraction": ATTACK_VAL_FRACTION, "test_fraction": ATTACK_TEST_FRACTION,
            "attack_seeds": ATTACK_SEEDS, "balanced_membership_classes_before_group_split": True, },
        "results": json_results, "interpretation": ("Attack ROC-AUC and balanced accuracy closer to 0.5 indicate "
                                                    "lower empirical membership leakage. Compare Full-Z + q and "
                                                    "Z_min + q under the same attack protocol. Q-only is included "
                                                    "as a diagnostic baseline. Lower attack AUC for Z_min + q than "
                                                    "Full-Z + q supports reduced representation-level membership "
                                                    "leakage, but does not constitute a formal privacy guarantee."), }

    with open(summary_json, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )

    # ========================================================
    # PRINT FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 118)
    print("FINAL SLAKE MEMBERSHIP-INFERENCE RESULTS")
    print("=" * 118)

    for scope in ["Pooled", *CLIENT_ORDER, ]:
        if scope not in all_results:
            continue

        print(f"\n{scope}")
        print("-" * 118)

        for rep_name, result in all_results[scope].items():
            s = result["summary"]

            print(f"{rep_name:<15} | "
            f"AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
            f"BalAcc={s['balanced_accuracy']['mean']:.4f}±{s['balanced_accuracy']['std']:.4f} | "
            f"Acc={s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f} | "
            f"TPR@10%FPR={s['tpr_at_fpr_10pct']['mean']:.4f}±{s['tpr_at_fpr_10pct']['std']:.4f}")

    pooled_full_auc = (all_results["Pooled"]["Full-Z + q"]["summary"]["roc_auc"]["mean"])
    pooled_zmin_auc = (all_results["Pooled"]["Z_min + q"]["summary"]["roc_auc"]["mean"])
    pooled_q_auc = (all_results["Pooled"]["Q-only"]["summary"]["roc_auc"]["mean"])

    print("\nPooled privacy comparison:")
    print(f"  Q-only AUC       : {pooled_q_auc:.4f}")
    print(f"  Full-Z + q AUC   : {pooled_full_auc:.4f}")
    print(f"  Z_min + q AUC    : {pooled_zmin_auc:.4f}")
    print(f"  Z_min - Full AUC : "
    f"{pooled_zmin_auc - pooled_full_auc:+.4f}")

    if pooled_zmin_auc < pooled_full_auc:
        print("  Direction         : reduced membership leakage for Z_min + q.")
    elif pooled_zmin_auc > pooled_full_auc:
        print("  Direction         : increased membership leakage for Z_min + q.")
    else:
        print("  Direction         : no difference.")

    print("\nSaved:")
    print("  JSON summary :", summary_json, )
    print("  CSV summary  :", summary_csv, )
    print("  Predictions  :", predictions_csv, )
    print("  Pooled ROC   :", pooled_roc_png, )
    print("=" * 118 + "\n")


if __name__ == "__main__":
    main()
