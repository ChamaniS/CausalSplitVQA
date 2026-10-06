# ============================================================
# 11_membership_inference_SLAKE.py
# CausalSplit-VQA — SLAKE Representation-Level Membership Inference
# ============================================================
#
# Goal
# ----
# Compare membership leakage from:
#   1) Full-Z representation + question embedding
#   2) CausalSplit Z_min representation + question embedding
#
# Membership definition:
#   member     = sample from the Stage-4 TRAIN split
#   non-member = sample from the Stage-4 TEST split
#
# Attack input:
#   Full-Z attack:  mean-pooled Full-Z [384] || q [768]
#   Z_min attack:   mean-pooled Z_min [384]  || q [768]
#
# The SAME attack architecture/training protocol is used for both representations.
#
# Important methodology:
#   - Balanced member/non-member attack dataset.
#   - Attack train/validation/test splits are GROUPED BY IMAGE NAME,
#     so QA pairs from the same image do not leak across attack splits.
#   - The feature extractor and MCSR are frozen.
#   - This is an evaluation-only script; it does not modify the trained VQA model.
#
# Outputs:
#   - JSON summary
#   - CSV summary
#   - per-example attack predictions
#   - ROC curves
# ============================================================
import sys
import csv
import json
import random
import importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, )
import matplotlib.pyplot as plt
# ============================================================
# PATHS
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
STAGE4_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation.py",
                     PROJECT_ROOT / "4_train_minimal_representation.py",
                     SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
                     PROJECT_ROOT / "4_train_minimal_representation_corrected.py", ]
STAGE4_SCRIPT = next((p for p in STAGE4_CANDIDATES if p.exists()), STAGE4_CANDIDATES[0], )
# Final SLAKE operating point.
TARGET_K = 1
MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation_slake" / f"latent_mcsr_K{TARGET_K}_best.pth",
                              PROJECT_ROOT / "step4_minimal_representation_slake" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = next((p for p in MCSR_CHECKPOINT_CANDIDATES if p.exists()), MCSR_CHECKPOINT_CANDIDATES[0], )
OUTPUT_DIR = PROJECT_ROOT / f"step11_membership_inference_slake_K{TARGET_K}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = OUTPUT_DIR / f"membership_inference_summary_slake_K{TARGET_K}.json"
SUMMARY_CSV = OUTPUT_DIR / f"membership_inference_summary_slake_K{TARGET_K}.csv"
PREDICTIONS_CSV = OUTPUT_DIR / f"membership_inference_predictions_slake_K{TARGET_K}.csv"
ROC_PNG = OUTPUT_DIR / f"membership_inference_roc_slake_K{TARGET_K}.png"
# ============================================================
# SETTINGS
# ============================================================
SEED = 42
NUM_WORKERS = 0
FEATURE_BATCH_SIZE = 16
# Attack dataset split by IMAGE, not QA pair.
ATTACK_TRAIN_FRACTION = 0.60
ATTACK_VAL_FRACTION = 0.20
ATTACK_TEST_FRACTION = 0.20
# MLP attacker.
ATTACK_BATCH_SIZE = 64
ATTACK_HIDDEN_DIM = 256
ATTACK_DROPOUT = 0.30
ATTACK_LR = 1e-3
ATTACK_WEIGHT_DECAY = 1e-4
ATTACK_EPOCHS = 100
ATTACK_PATIENCE = 12
# Repeat the attacker across multiple random image-group splits.
ATTACK_SEEDS = [42, 43, 44, 45, 46]
EPS = 1e-8
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
# ============================================================
# HELPERS
# ============================================================
def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def normalize_image_name(x):
    return str(x).strip().lower()
def infer_answer_string(batch, idx):
    if "answer" in batch:
        return str(batch["answer"][idx])
    return str(int(batch["label"][idx].view(-1)[0].item()))
def get_slake_split_records(s4):
    """
    Return train/val/test records using the Stage-4 code.
    The script supports several likely Stage-4 helper names because
    SLAKE project files may use slightly different naming.
    """
    candidate_functions = ["load_split_records", "load_fixed_split_records", "load_slake_split_records",
        "load_dataset_splits", ]
    for name in candidate_functions:
        fn = getattr(s4, name, None)
        if callable(fn):
            out = fn()
            if isinstance(out, (tuple, list)) and len(out) >= 3:
                return out[0], out[1], out[2]
    # Fallback: common module-level record variables.
    candidate_triplets = [("train_records", "val_records", "test_records"),
        ("TRAIN_RECORDS", "VAL_RECORDS", "TEST_RECORDS"), ]
    for a, b, c in candidate_triplets:
        if all(hasattr(s4, x) for x in (a, b, c)):
            return getattr(s4, a), getattr(s4, b), getattr(s4, c)
    raise RuntimeError("Could not find a Stage-4 function that returns SLAKE train/val/test records.\n"
                       "Expected one of: load_split_records(), load_fixed_split_records(), "
                       "load_slake_split_records(), or load_dataset_splits().")
def build_dataset(s4, records):
    """
    Construct the SLAKE dataset using the same dataset class as Stage-4.
    """
    dataset_candidates = ["SLAKEDataset", "SlakeDataset", "SLAKEBinaryDataset", ]
    dataset_cls = None
    for name in dataset_candidates:
        if hasattr(s4, name):
            dataset_cls = getattr(s4, name)
            break
    if dataset_cls is None:
        raise RuntimeError("Could not find SLAKE dataset class in Stage-4 script. "
                           "Expected SLAKEDataset / SlakeDataset / SLAKEBinaryDataset.")
    base = dataset_cls(records)
    if hasattr(s4, "IndexedDataset"):
        return s4.IndexedDataset(base)
    return base
def get_collate_fn(s4):
    for name in ["collate_fn", "cached_collate_fn"]:
        fn = getattr(s4, name, None)
        if callable(fn):
            return fn
    return None
def load_models(s4, device):
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError("Could not find SLAKE MCSR checkpoint.\n"
        f"Checked primary path:\n{MCSR_CHECKPOINT}\n\n"
                                "If your SLAKE checkpoint folder has a different name, edit "
                                "MCSR_CHECKPOINT_CANDIDATES near the top of this script.")
    checkpoint = torch.load(str(MCSR_CHECKPOINT), map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected checkpoint format.")
    architecture = checkpoint.get("architecture", None)
    if architecture is not None and architecture != "latent_mcsr":
        raise RuntimeError(f"Expected latent_mcsr checkpoint, got architecture={architecture!r}")
    checkpoint_dataset = checkpoint.get("dataset", None)
    if checkpoint_dataset is not None:
        ds = str(checkpoint_dataset).strip().lower()
        if "slake" not in ds:
            raise RuntimeError(f"Expected SLAKE checkpoint, but checkpoint dataset is {checkpoint_dataset!r}")
    if "learner_state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint missing learner_state_dict.")
    if "num_latents" not in checkpoint:
        raise RuntimeError("Checkpoint missing num_latents.")
    num_latents = int(checkpoint["num_latents"])
    if num_latents != TARGET_K:
        raise RuntimeError(f"Expected K={TARGET_K}, but loaded checkpoint has K={num_latents}")
    config = checkpoint.get("model_config", {})
    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = s4.FrozenFeatureModel().to(device)
    if hasattr(s4, "load_grounder_checkpoint") and hasattr(s4, "GROUNDING_CHECKPOINT"):
        s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    visual_dim_ckpt = int(config.get("visual_dim", visual_dim))
    question_dim_ckpt = int(config.get("question_dim", question_dim))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", getattr(s4, "DROPOUT", 0.10)))
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: model={visual_dim}, checkpoint={visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: model={question_dim}, checkpoint={question_dim_ckpt}")
    print("Loading trained SLAKE latent MCSR...")
    learner = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
        num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(device)
    learner.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    learner.eval()
    for p in learner.parameters():
        p.requires_grad = False
    return feature_model, learner, num_latents, visual_dim, question_dim
# ============================================================
# FEATURE EXTRACTION
# ============================================================
@torch.no_grad()
def extract_attack_features(loader, membership_label, feature_model, learner, device, ):
    """
    Extract:
        full_feature = mean(Full-Z over 196 source tokens) || q
        zmin_feature = mean(Z_min over K latent tokens)    || q
    Using mean pooling keeps both attack inputs at exactly the same dimensionality:
        384 + 768 = 1152
    so attack capacity is directly comparable.
    """
    rows = []
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        questions = batch["question"]
        z_full, q, _ = feature_model.extract(images, questions)
        z_min, _ = learner(z_full, q)
        if z_full.dim() != 3:
            raise RuntimeError(f"Expected Full-Z [B,N,D], got {tuple(z_full.shape)}")
        if z_min.dim() != 3:
            raise RuntimeError(f"Expected Z_min [B,K,D], got {tuple(z_min.shape)}")
        if z_min.size(1) != TARGET_K:
            raise RuntimeError(f"Expected K={TARGET_K}, got Z_min shape {tuple(z_min.shape)}")
        full_pooled = z_full.mean(dim=1)
        zmin_pooled = z_min.mean(dim=1)
        full_attack_x = torch.cat([full_pooled, q], dim=-1)
        zmin_attack_x = torch.cat([zmin_pooled, q], dim=-1)
        full_attack_x = full_attack_x.detach().cpu().numpy().astype(np.float32)
        zmin_attack_x = zmin_attack_x.detach().cpu().numpy().astype(np.float32)
        batch_size = len(questions)
        image_names = batch.get("img_name", None)
        dataset_indices = batch.get("dataset_index", None)
        for i in range(batch_size):
            if image_names is not None:
                image_name = normalize_image_name(image_names[i])
            else:
                image_name = f"unknown_image_{batch_idx}_{i}"
            if dataset_indices is not None:
                idx_obj = dataset_indices[i]
                if torch.is_tensor(idx_obj):
                    dataset_index = int(idx_obj.item())
                else:
                    dataset_index = int(idx_obj)
            else:
                dataset_index = -1
            label_obj = batch["label"][i]
            if torch.is_tensor(label_obj):
                answer_label = int(label_obj.view(-1)[0].item())
            else:
                answer_label = int(label_obj)
            rows.append({"membership": int(membership_label), "image_name": image_name, "dataset_index": dataset_index,
                "question": str(questions[i]), "answer": infer_answer_string(batch, i), "answer_label": answer_label,
                "full_x": full_attack_x[i], "zmin_x": zmin_attack_x[i], })
        if (batch_idx + 1) % 25 == 0:
            print(f"  extracted {len(rows)} samples "
            f"(membership={membership_label})")
    return rows
# ============================================================
# BALANCE + GROUP SPLIT
# ============================================================
def balanced_rows(member_rows, nonmember_rows, seed):
    """
    Balance the number of members and non-members.
    Sampling is deterministic for the requested seed.
    """
    rng = np.random.default_rng(seed)
    n = min(len(member_rows), len(nonmember_rows))
    if n == 0:
        raise RuntimeError("No member/non-member rows available.")
    member_idx = rng.choice(len(member_rows), size=n, replace=False)
    nonmember_idx = rng.choice(len(nonmember_rows), size=n, replace=False)
    balanced = [member_rows[int(i)] for i in member_idx]
    balanced.extend(nonmember_rows[int(i)] for i in nonmember_idx)
    rng.shuffle(balanced)
    return balanced
def split_rows_by_image(rows, seed):
    """
    Split attack data by image name.
    Stratify at image level by membership label:
      members and non-members are independently partitioned by image.
    """
    by_membership = {0: defaultdict(list), 1: defaultdict(list)}
    for row in rows:
        by_membership[int(row["membership"])][row["image_name"]].append(row)
    rng = np.random.default_rng(seed)
    split_rows = {"train": [], "val": [], "test": [], }
    for membership in [0, 1]:
        images = list(by_membership[membership].keys())
        rng.shuffle(images)
        n_images = len(images)
        if n_images < 3:
            raise RuntimeError(f"Not enough unique images for membership={membership}: {n_images}")
        n_train = max(1, int(round(ATTACK_TRAIN_FRACTION * n_images)))
        n_val = max(1, int(round(ATTACK_VAL_FRACTION * n_images)))
        if n_train + n_val >= n_images:
            n_train = max(1, n_images - 2)
            n_val = 1
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        for image_name in train_images:
            split_rows["train"].extend(by_membership[membership][image_name])
        for image_name in val_images:
            split_rows["val"].extend(by_membership[membership][image_name])
        for image_name in test_images:
            split_rows["test"].extend(by_membership[membership][image_name])
    # Verify no image overlap.
    image_sets = {split: set(r["image_name"] for r in split_rows[split]) for split in split_rows}
    if image_sets["train"] & image_sets["val"]:
        raise RuntimeError("Image leakage between attack train and validation.")
    if image_sets["train"] & image_sets["test"]:
        raise RuntimeError("Image leakage between attack train and test.")
    if image_sets["val"] & image_sets["test"]:
        raise RuntimeError("Image leakage between attack validation and test.")
    return split_rows
# ============================================================
# ATTACK DATASET + MODEL
# ============================================================
class AttackDataset(Dataset):
    def __init__(self, rows, feature_key):
        self.x = np.stack([r[feature_key] for r in rows], axis=0).astype(np.float32)
        self.y = np.asarray([r["membership"] for r in rows], dtype=np.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return (torch.from_numpy(self.x[idx]), torch.tensor(self.y[idx], dtype=torch.float32),)
class MembershipAttackMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, ATTACK_HIDDEN_DIM), nn.ReLU(inplace=True),
            nn.Dropout(ATTACK_DROPOUT), nn.Linear(ATTACK_HIDDEN_DIM, ATTACK_HIDDEN_DIM // 2), nn.ReLU(inplace=True),
            nn.Dropout(ATTACK_DROPOUT), nn.Linear(ATTACK_HIDDEN_DIM // 2, 1), )
    def forward(self, x):
        return self.net(x).squeeze(-1)
def standardize_from_train(train_rows, val_rows, test_rows, feature_key):
    """
    Standardize features using TRAIN statistics only.
    """
    x_train = np.stack([r[feature_key] for r in train_rows], axis=0).astype(np.float32)
    mu = x_train.mean(axis=0, keepdims=True)
    sigma = x_train.std(axis=0, keepdims=True)
    sigma = np.maximum(sigma, 1e-6)
    out = {}
    for name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows), ]:
        transformed = []
        for r in rows:
            rr = dict(r)
            rr[feature_key] = ((r[feature_key][None, :] - mu) / sigma)[0].astype(np.float32)
            transformed.append(rr)
        out[name] = transformed
    return out["train"], out["val"], out["test"]
def make_loader(rows, feature_key, shuffle):
    ds = AttackDataset(rows, feature_key)
    return DataLoader(ds, batch_size=ATTACK_BATCH_SIZE, shuffle=shuffle, num_workers=0, )
def evaluate_attacker(model, loader, device):
    model.eval()
    ys = []
    probs = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            p = torch.sigmoid(logits)
            ys.extend(y.cpu().numpy().tolist())
            probs.extend(p.cpu().numpy().tolist())
    y_true = np.asarray(ys, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int64)
    auc = roc_auc_score(y_true, y_prob)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)), "roc_auc": float(auc), "y_true": y_true,
        "y_prob": y_prob, "y_pred": y_pred, }
def tpr_at_fpr(y_true, y_prob, target_fpr):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))
def train_one_attacker(train_rows, val_rows, test_rows, feature_key, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_rows, val_rows, test_rows = standardize_from_train(train_rows, val_rows, test_rows, feature_key, )
    train_loader = make_loader(train_rows, feature_key, shuffle=True)
    val_loader = make_loader(val_rows, feature_key, shuffle=False)
    test_loader = make_loader(test_rows, feature_key, shuffle=False)
    input_dim = len(train_rows[0][feature_key])
    model = MembershipAttackMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ATTACK_LR, weight_decay=ATTACK_WEIGHT_DECAY, )
    criterion = nn.BCEWithLogitsLoss()
    best_auc = -np.inf
    best_state = None
    best_epoch = -1
    patience = 0
    for epoch in range(1, ATTACK_EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        val_metrics = evaluate_attacker(model, val_loader, device)
        val_auc = val_metrics["roc_auc"]
        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= ATTACK_PATIENCE:
            break
    if best_state is None:
        raise RuntimeError("Attacker training failed to produce a checkpoint.")
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    test_metrics = evaluate_attacker(model, test_loader, device)
    test_metrics["tpr_at_fpr_10pct"] = tpr_at_fpr(test_metrics["y_true"], test_metrics["y_prob"], 0.10, )
    test_metrics["tpr_at_fpr_1pct"] = tpr_at_fpr(test_metrics["y_true"], test_metrics["y_prob"], 0.01, )
    test_metrics["best_epoch"] = int(best_epoch)
    test_metrics["best_val_auc"] = float(best_auc)
    return test_metrics, test_rows
# ============================================================
# MULTI-SEED ATTACK EVALUATION
# ============================================================
def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, }
def summarize_runs(runs):
    metric_names = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "tpr_at_fpr_10pct",
        "tpr_at_fpr_1pct", ]
    summary = {}
    for name in metric_names:
        summary[name] = mean_std([r[name] for r in runs])
    return summary
def run_representation_attack(balanced, feature_key, display_name, device, ):
    runs = []
    prediction_rows = []
    print("\n" + "=" * 100)
    print(f"MEMBERSHIP ATTACK: {display_name}")
    print("=" * 100)
    for seed in ATTACK_SEEDS:
        split = split_rows_by_image(balanced, seed)
        train_rows = split["train"]
        val_rows = split["val"]
        test_rows = split["test"]
        def count_members(rows):
            return sum(int(r["membership"]) for r in rows)
        print(f"\nSeed {seed}: "
        f"train={len(train_rows)} "
        f"(M={count_members(train_rows)}, N={len(train_rows) - count_members(train_rows)}) | "
        f"val={len(val_rows)} "
        f"(M={count_members(val_rows)}, N={len(val_rows) - count_members(val_rows)}) | "
        f"test={len(test_rows)} "
        f"(M={count_members(test_rows)}, N={len(test_rows) - count_members(test_rows)})")
        metrics, standardized_test_rows = train_one_attacker(train_rows=train_rows, val_rows=val_rows,
            test_rows=test_rows, feature_key=feature_key, device=device, seed=seed, )
        print(f"  test acc={metrics['accuracy']:.4f} | "
        f"bal-acc={metrics['balanced_accuracy']:.4f} | "
        f"AUC={metrics['roc_auc']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"TPR@10%FPR={metrics['tpr_at_fpr_10pct']:.4f}")
        run_record = {"seed": int(seed), "n_train": int(len(train_rows)), "n_val": int(len(val_rows)),
            "n_test": int(len(test_rows)), "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"], "precision": metrics["precision"],
            "recall": metrics["recall"], "f1": metrics["f1"], "roc_auc": metrics["roc_auc"],
            "tpr_at_fpr_10pct": metrics["tpr_at_fpr_10pct"], "tpr_at_fpr_1pct": metrics["tpr_at_fpr_1pct"],
            "best_epoch": metrics["best_epoch"], "best_val_auc": metrics["best_val_auc"], }
        runs.append(run_record)
        for row, y_true, y_prob, y_pred in zip(standardized_test_rows, metrics["y_true"], metrics["y_prob"],
                metrics["y_pred"], ):
            prediction_rows.append({"representation": display_name, "seed": int(seed), "image_name": row["image_name"],
                "dataset_index": row["dataset_index"], "question": row["question"], "answer": row["answer"],
                "answer_label": row["answer_label"], "membership_true": int(y_true),
                "membership_probability": float(y_prob), "membership_pred": int(y_pred), })
    return {"representation": display_name, "feature_key": feature_key, "runs": runs, "summary": summarize_runs(runs),
        "prediction_rows": prediction_rows, }
# ============================================================
# ROC PLOT
# ============================================================
def save_mean_roc(prediction_rows):
    """
    Plot pooled test predictions from all seeds for visualization only.
    Numeric paper results should use the mean +/- std across seeds.
    """
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(111)
    by_rep = defaultdict(list)
    for row in prediction_rows:
        by_rep[row["representation"]].append(row)
    for rep, rows in by_rep.items():
        y_true = np.asarray([r["membership_true"] for r in rows], dtype=np.int64, )
        y_prob = np.asarray([r["membership_probability"] for r in rows], dtype=np.float64, )
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=2, label=f"{rep} (pooled AUC={auc:.3f})", )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Random", )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("SLAKE Membership Inference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROC_PNG, dpi=240, bbox_inches="tight")
    plt.close(fig)
# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 108)
    print("CAUSALSPLIT-VQA - SLAKE REPRESENTATION-LEVEL MEMBERSHIP INFERENCE")
    print("=" * 108)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nStage-4 script:", STAGE4_SCRIPT)
    print("Target latent budget K:", TARGET_K)
    print("MCSR checkpoint:", MCSR_CHECKPOINT)
    print("Output directory:", OUTPUT_DIR)
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find SLAKE Stage-4 script.\n" + "\n".join(str(p) for p in STAGE4_CANDIDATES))
    s4 = load_python_module("causalsplit_stage4_slake_membership", STAGE4_SCRIPT, )
    print("\nLoading SLAKE train/test records...")
    train_records, _val_records, test_records = get_slake_split_records(s4)
    train_dataset = build_dataset(s4, train_records)
    test_dataset = build_dataset(s4, test_records)
    collate_fn = get_collate_fn(s4)
    train_loader = DataLoader(train_dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, )
    test_loader = DataLoader(test_dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, )
    print("Stage-4 train samples (candidate members):", len(train_dataset))
    print("Stage-4 test samples  (candidate non-members):", len(test_dataset))
    feature_model, learner, num_latents, visual_dim, question_dim = load_models(s4, device, )
    print("\nLoaded K:", num_latents)
    print("Visual dim:", visual_dim)
    print("Question dim:", question_dim)
    print("\nExtracting MEMBER features from Stage-4 train split...")
    member_rows = extract_attack_features(loader=train_loader, membership_label=1, feature_model=feature_model,
        learner=learner, device=device, )
    print("\nExtracting NON-MEMBER features from Stage-4 test split...")
    nonmember_rows = extract_attack_features(loader=test_loader, membership_label=0, feature_model=feature_model,
        learner=learner, device=device, )
    print("\nExtracted rows:")
    print("  Members    :", len(member_rows))
    print("  Non-members:", len(nonmember_rows))
    balanced = balanced_rows(member_rows, nonmember_rows, seed=SEED, )
    n_members = sum(int(r["membership"]) for r in balanced)
    n_nonmembers = len(balanced) - n_members
    print("\nBalanced attack pool:")
    print("  Members    :", n_members)
    print("  Non-members:", n_nonmembers)
    print("  Total      :", len(balanced))
    full_result = run_representation_attack(balanced=balanced, feature_key="full_x", display_name="Full-Z + q",
        device=device, )
    zmin_result = run_representation_attack(balanced=balanced, feature_key="zmin_x",
        display_name=f"Z_min(K={TARGET_K}) + q", device=device, )
    all_predictions = (full_result["prediction_rows"] + zmin_result["prediction_rows"])
    save_mean_roc(all_predictions)
    # Save prediction CSV.
    if all_predictions:
        with open(PREDICTIONS_CSV, "w", newline="", encoding="utf-8", ) as f:
            writer = csv.DictWriter(f, fieldnames=list(all_predictions[0].keys()), )
            writer.writeheader()
            writer.writerows(all_predictions)
    summary = {"dataset": "SLAKE", "experiment": "representation_level_membership_inference", "target_k": TARGET_K,
        "stage4_script": str(STAGE4_SCRIPT), "mcsr_checkpoint": str(MCSR_CHECKPOINT),
        "member_definition": "Stage-4 training samples", "nonmember_definition": "Stage-4 test samples",
        "attack_input_full": "mean_pool(Full-Z) || q", "attack_input_zmin": "mean_pool(Z_min) || q",
        "attack_feature_dim": int(visual_dim + question_dim),
        "attack_architecture": {"type": "2-layer MLP", "hidden_dim": ATTACK_HIDDEN_DIM, "dropout": ATTACK_DROPOUT,
            "optimizer": "AdamW", "lr": ATTACK_LR, "weight_decay": ATTACK_WEIGHT_DECAY,
            "early_stopping_patience": ATTACK_PATIENCE, },
        "attack_split": {"grouping_unit": "image_name", "train_fraction": ATTACK_TRAIN_FRACTION,
            "validation_fraction": ATTACK_VAL_FRACTION, "test_fraction": ATTACK_TEST_FRACTION,
            "attack_seeds": ATTACK_SEEDS, },
        "balanced_pool": {"members": int(n_members), "nonmembers": int(n_nonmembers), "total": int(len(balanced)), },
        "full_z": {"runs": full_result["runs"], "summary": full_result["summary"], },
        "z_min": {"runs": zmin_result["runs"], "summary": zmin_result["summary"], },
        "interpretation": ("Membership attack performance closer to random guessing "
                           "(ROC-AUC=0.5 and balanced accuracy=0.5) indicates lower "
                           "membership leakage. Compare Full-Z and Z_min under the same "
                           "attack protocol. Lower attack AUC for Z_min supports reduced "
                           "representation-level membership leakage, but does not constitute "
                           "a formal privacy guarantee."), }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    # Save compact summary CSV.
    fields = ["representation", "accuracy_mean", "accuracy_std", "balanced_accuracy_mean", "balanced_accuracy_std",
        "roc_auc_mean", "roc_auc_std", "f1_mean", "f1_std", "tpr_at_fpr_10pct_mean", "tpr_at_fpr_10pct_std",
        "tpr_at_fpr_1pct_mean", "tpr_at_fpr_1pct_std", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in [full_result, zmin_result]:
            s = result["summary"]
            writer.writerow({"representation": result["representation"], "accuracy_mean": s["accuracy"]["mean"],
                "accuracy_std": s["accuracy"]["std"], "balanced_accuracy_mean": s["balanced_accuracy"]["mean"],
                "balanced_accuracy_std": s["balanced_accuracy"]["std"], "roc_auc_mean": s["roc_auc"]["mean"],
                "roc_auc_std": s["roc_auc"]["std"], "f1_mean": s["f1"]["mean"], "f1_std": s["f1"]["std"],
                "tpr_at_fpr_10pct_mean": s["tpr_at_fpr_10pct"]["mean"],
                "tpr_at_fpr_10pct_std": s["tpr_at_fpr_10pct"]["std"],
                "tpr_at_fpr_1pct_mean": s["tpr_at_fpr_1pct"]["mean"],
                "tpr_at_fpr_1pct_std": s["tpr_at_fpr_1pct"]["std"], })
    print("\n" + "=" * 108)
    print("FINAL MEMBERSHIP-INFERENCE SUMMARY")
    print("=" * 108)
    for result in [full_result, zmin_result]:
        s = result["summary"]
        print(f"\n{result['representation']}")
        print(f"  Accuracy       : "
        f"{s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}")
        print(f"  Balanced acc.  : "
        f"{s['balanced_accuracy']['mean']:.4f} ± "
        f"{s['balanced_accuracy']['std']:.4f}")
        print(f"  ROC-AUC        : "
        f"{s['roc_auc']['mean']:.4f} ± {s['roc_auc']['std']:.4f}")
        print(f"  F1             : "
        f"{s['f1']['mean']:.4f} ± {s['f1']['std']:.4f}")
        print(f"  TPR @ 10% FPR  : "
        f"{s['tpr_at_fpr_10pct']['mean']:.4f} ± "
        f"{s['tpr_at_fpr_10pct']['std']:.4f}")
        print(f"  TPR @ 1% FPR   : "
        f"{s['tpr_at_fpr_1pct']['mean']:.4f} ± "
        f"{s['tpr_at_fpr_1pct']['std']:.4f}")
    full_auc = full_result["summary"]["roc_auc"]["mean"]
    zmin_auc = zmin_result["summary"]["roc_auc"]["mean"]
    print("\nPrivacy comparison:")
    print(f"  Full-Z attack AUC : {full_auc:.4f}")
    print(f"  Z_min attack AUC  : {zmin_auc:.4f}")
    print(f"  AUC change        : {zmin_auc - full_auc:+.4f}")
    if zmin_auc < full_auc:
        print("  Direction         : lower membership leakage for Z_min "
              "under this attack.")
    elif zmin_auc > full_auc:
        print("  Direction         : higher membership leakage for Z_min "
              "under this attack.")
    else:
        print("  Direction         : no AUC difference.")
    print("\nSaved:")
    print("  Summary JSON :", SUMMARY_JSON)
    print("  Summary CSV  :", SUMMARY_CSV)
    print("  Predictions  :", PREDICTIONS_CSV)
    print("  ROC figure   :", ROC_PNG)
    print("=" * 108 + "\n")
if __name__ == "__main__":
    main()
