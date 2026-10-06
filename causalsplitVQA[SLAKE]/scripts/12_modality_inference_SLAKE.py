# ============================================================
# 12_modality_inference_SLAKE.py
# CausalSplit-VQA — SLAKE Modality Attribute-Inference Attack
# ============================================================
#
# Predict MRI / X-Ray / Other from:
#   (1) Full visual representation Z
#   (2) Minimal representation Z_min
#
# Uses the SAME SplitFed data-loading and modality-resolver path as the
# working SLAKE reconstruction attack.
#
# IMPORTANT:
#   * Attacker receives ONLY visual tokens (no question embedding q).
#   * Same attacker architecture and training protocol for Z and Z_min.
#   * Original SLAKE train / validate / test splits are preserved.
#   * Balanced accuracy and Macro-F1 are primary because classes are imbalanced.
#   * Lower attack performance for Z_min => lower empirical modality leakage.
#   * This is empirical privacy evidence, not a formal guarantee.
# ============================================================

import csv
import json
import random
import importlib.util
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

# ============================================================
# PATHS — SAME HELPER PIPELINE AS SLAKE RECONSTRUCTION ATTACK
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

SPLITFED_SCRIPT_CANDIDATES = [
    SCRIPT_DIR / "9_splitfed_3client_modality_ce.py",
    SCRIPT_DIR / "7_SplitFed_3client_modality_CE.py",
    SCRIPT_DIR / "7_splitfed_3client_modality_ce.py",
    SCRIPT_DIR / "7_SplitFed_3client_modality_CE_correct_only_visualization.py",
]

SPLITFED_SCRIPT = next(
    (p for p in SPLITFED_SCRIPT_CANDIDATES if p.exists()),
    SPLITFED_SCRIPT_CANDIDATES[0],
)

# ============================================================
# SETTINGS
# ============================================================

SEED = 42
ATTACK_SEEDS = [42, 43, 44, 45, 46]
TARGET_K = 1

FEATURE_BATCH_SIZE = 16
ATTACK_BATCH_SIZE = 64
EVAL_BATCH_SIZE = 128
NUM_WORKERS = 0

USE_CACHE = True
CACHE_FP16 = True

ATTACKER_DIM = 256
ATTACKER_HEADS = 4
ATTACKER_DROPOUT = 0.20
ATTACK_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 12
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4

CLASSES = ["MRI", "X-Ray", "Other"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
INDEX_TO_CLASS = {i: name for name, i in CLASS_TO_INDEX.items()}
REPRESENTATIONS = ["Z", "Z_min"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_load(path, device="cpu"):
    return torch.load(str(path), map_location=device)


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


# ============================================================
# CACHE REPRESENTATIONS
# ============================================================

def cache_path(cache_dir, split):
    return cache_dir / f"{split}_modality_features.pt"


@torch.no_grad()
def build_cache(split, sf, s4, feature_model, mcsr, device, cache_dir):
    path = cache_path(cache_dir, split)

    if USE_CACHE and path.exists():
        print(f"\nLoading cache: {path}")
        cache = safe_load(path, "cpu")
        required = {
            "z_full", "z_min", "modalities",
            "img_names", "questions", "dataset_indices"
        }
        missing = required - set(cache.keys())
        if missing:
            raise RuntimeError(
                f"Cache missing keys {sorted(missing)}. Delete and rerun:\n{path}"
            )
        if int(cache["z_min"].shape[1]) != TARGET_K:
            raise RuntimeError(
                f"Cached Z_min has K={cache['z_min'].shape[1]}, expected {TARGET_K}. "
                f"Delete and rerun:\n{path}"
            )
        return cache

    # Exact same data path used by the working reconstruction attack.
    _, loader = sf.build_original_loader(s4, split)
    raw_rows = sf.load_raw_slake_metadata(s4.SLAKE_ROOT, split)
    resolver = sf.ModalityResolver(raw_rows)

    z_all, zmin_all = [], []
    modalities, names, questions, indices = [], [], [], []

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
            raise RuntimeError(
                f"Expected Z_min [B,{TARGET_K},D], got {tuple(zmin.shape)}"
            )

        z_all.append(z.detach().cpu().half() if CACHE_FP16 else z.detach().cpu())
        zmin_all.append(
            zmin.detach().cpu().half() if CACHE_FP16 else zmin.detach().cpu()
        )

        for b in range(len(qs)):
            raw_modality = resolver.resolve(img_names[b], qs[b])
            modality = sf.canonical_client_modality(raw_modality)

            if modality not in CLASS_TO_INDEX:
                raise RuntimeError(f"Unexpected modality: {modality!r}")

            modalities.append(modality)
            names.append(str(img_names[b]))
            questions.append(str(qs[b]))

            idx = dataset_indices[b]
            indices.append(int(idx.item()) if torch.is_tensor(idx) else int(idx))

        if (bi + 1) % 25 == 0:
            print(f"  extracted {sum(x.size(0) for x in z_all)}")

    cache = {
        "z_full": torch.cat(z_all, dim=0),
        "z_min": torch.cat(zmin_all, dim=0),
        "modalities": modalities,
        "img_names": names,
        "questions": questions,
        "dataset_indices": indices,
    }

    counts = Counter(modalities)
    print(f"\n{split.upper()} partition:")
    for c in CLASSES:
        print(f"  {c:<8}: {counts[c]}")
    print(f"  TOTAL   : {len(modalities)}")

    if USE_CACHE:
        torch.save(cache, str(path))
        print("Saved:", path)

    return cache


# ============================================================
# DATASET
# ============================================================

class ModalityAttackDataset(Dataset):
    def __init__(self, cache, representation):
        self.cache = cache
        self.representation = representation

    def __len__(self):
        return len(self.cache["modalities"])

    def __getitem__(self, idx):
        tokens = (
            self.cache["z_full"][idx]
            if self.representation == "Z"
            else self.cache["z_min"][idx]
        )
        modality = self.cache["modalities"][idx]

        return {
            "tokens": tokens.float(),
            "label": CLASS_TO_INDEX[modality],
            "modality": modality,
            "img_name": str(self.cache["img_names"][idx]),
            "question": str(self.cache["questions"][idx]),
            "dataset_index": int(self.cache["dataset_indices"][idx]),
        }


def collate_attack(batch):
    return {
        "tokens": torch.stack([x["tokens"] for x in batch]),
        "label": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        "modality": [x["modality"] for x in batch],
        "img_name": [x["img_name"] for x in batch],
        "question": [x["question"] for x in batch],
        "dataset_index": torch.tensor(
            [x["dataset_index"] for x in batch], dtype=torch.long
        ),
    }


# ============================================================
# SAME VARIABLE-TOKEN ATTACKER FOR Z AND Z_min
# ============================================================

class TokenModalityAttacker(nn.Module):
    """
    Z:     [B,196,384]
    Z_min: [B,K,384]

    A learned attribute query cross-attends to the observed token set,
    then predicts MRI / X-Ray / Other.

    q is NOT given to this attacker.
    """
    def __init__(self, input_dim=384, hidden_dim=256, heads=4, dropout=0.2):
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")

        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.token_proj = nn.Linear(input_dim, hidden_dim)
        self.attribute_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, len(CLASSES)),
        )

    def split_heads(self, x):
        b, n, h = x.shape
        return x.view(
            b, n, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)

    def merge_heads(self, x):
        b, h, n, d = x.shape
        return x.permute(
            0, 2, 1, 3
        ).contiguous().view(b, n, h * d)

    def forward(self, tokens):
        b = tokens.size(0)
        x = self.token_proj(tokens)

        query = self.attribute_query.unsqueeze(0).expand(b, -1, -1)

        q = self.split_heads(self.q_proj(query))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))

        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = attn / np.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)

        context = torch.matmul(attn, v)
        context = self.merge_heads(context)
        context = self.out_proj(context)

        h = self.norm1(query + context)
        h = self.norm2(h + self.ffn(h))

        return self.classifier(h[:, 0, :])


# ============================================================
# TRAINING + EVALUATION
# ============================================================

def class_weights_from_train(cache):
    labels = np.asarray(
        [CLASS_TO_INDEX[m] for m in cache["modalities"]],
        dtype=np.int64,
    )
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)

    if np.any(counts == 0):
        raise RuntimeError(f"Missing class in train split: {counts.tolist()}")

    weights = counts.sum() / (len(CLASSES) * counts)
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, dataset, device):
    loader = DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_attack,
    )

    model.eval()
    y_true, y_pred, y_prob = [], [], []
    metadata = []

    for batch in loader:
        tokens = batch["tokens"].to(device)
        labels = batch["label"].to(device)

        logits = model(tokens)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

        for i in range(len(batch["modality"])):
            metadata.append({
                "dataset_index": int(batch["dataset_index"][i].item()),
                "img_name": batch["img_name"][i],
                "question": batch["question"][i],
                "true_modality": batch["modality"][i],
            })

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    try:
        macro_auc = float(
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
            )
        )
    except Exception:
        macro_auc = None

    recalls = recall_score(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        average=None,
        zero_division=0,
    )

    rows = []
    for meta, yt, yp, prob in zip(metadata, y_true, y_pred, y_prob):
        rows.append({
            **meta,
            "true_label": int(yt),
            "predicted_label": int(yp),
            "predicted_modality": INDEX_TO_CLASS[int(yp)],
            "p_MRI": float(prob[CLASS_TO_INDEX["MRI"]]),
            "p_XRay": float(prob[CLASS_TO_INDEX["X-Ray"]]),
            "p_Other": float(prob[CLASS_TO_INDEX["Other"]]),
        })

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_ovr_auc": macro_auc,
        "per_class_recall": {
            CLASSES[i]: float(recalls[i]) for i in range(len(CLASSES))
        },
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
        ).tolist(),
        "prediction_rows": rows,
    }


def train_one_seed(
    train_ds,
    val_ds,
    test_ds,
    train_cache,
    visual_dim,
    seed,
    device,
):
    set_seed(seed)

    model = TokenModalityAttacker(
        input_dim=visual_dim,
        hidden_dim=ATTACKER_DIM,
        heads=ATTACKER_HEADS,
        dropout=ATTACKER_DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_from_train(train_cache).to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loader = DataLoader(
        train_ds,
        batch_size=ATTACK_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_attack,
    )

    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    stale = 0

    for epoch in range(1, ATTACK_EPOCHS + 1):
        model.train()

        for batch in loader:
            tokens = batch["tokens"].to(device)
            labels = batch["label"].to(device)

            logits = model(tokens)
            loss = criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        val_metrics = evaluate(model, val_ds, device)
        score = val_metrics["balanced_accuracy"]

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1

        if epoch == 1 or epoch % 10 == 0 or stale >= EARLY_STOPPING_PATIENCE:
            print(
                f"    epoch={epoch:03d} | "
                f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
                f"val_macroF1={val_metrics['macro_f1']:.4f}"
            )

        if stale >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("No attacker checkpoint selected.")

    model.load_state_dict(best_state, strict=True)
    model.to(device).eval()

    metrics = evaluate(model, test_ds, device)
    metrics["best_epoch"] = int(best_epoch)
    metrics["best_val_balanced_accuracy"] = float(best_score)

    return metrics


def summarize_runs(runs):
    keys = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
    ]

    summary = {
        key: mean_std([r[key] for r in runs])
        for key in keys
    }

    aucs = [
        r["macro_ovr_auc"]
        for r in runs
        if r["macro_ovr_auc"] is not None
    ]
    summary["macro_ovr_auc"] = (
        mean_std(aucs)
        if aucs
        else {"mean": None, "std": None}
    )

    summary["per_class_recall"] = {
        c: mean_std([r["per_class_recall"][c] for r in runs])
        for c in CLASSES
    }

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 118)
    print("CAUSALSPLIT-VQA - SLAKE MODALITY ATTRIBUTE-INFERENCE ATTACK")
    print("Predict MRI / X-Ray / Other from Full-Z vs Z_min")
    print("=" * 118)

    if not SPLITFED_SCRIPT.exists():
        raise FileNotFoundError(
            "Could not find SLAKE SplitFed script.\n"
            + "\n".join(str(p) for p in SPLITFED_SCRIPT_CANDIDATES)
        )

    sf = load_module(
        "causalsplit_splitfed_modality_attack",
        SPLITFED_SCRIPT,
    )

    project_root = sf.PROJECT_ROOT
    output_dir = project_root / f"step12_modality_inference_slake_K{TARGET_K}"
    cache_dir = output_dir / "activation_cache"

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    results_json = output_dir / f"modality_inference_results_slake_K{TARGET_K}.json"
    summary_csv = output_dir / f"modality_inference_summary_slake_K{TARGET_K}.csv"
    predictions_csv = output_dir / f"modality_inference_predictions_slake_K{TARGET_K}.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("SplitFed script:", SPLITFED_SCRIPT)
    print("Stage-4 script:", sf.STAGE4_SCRIPT)
    print("MCSR checkpoint:", sf.MCSR_CHECKPOINT)
    print("Output directory:", output_dir)

    s4 = sf.load_python_module(
        "causalsplit_stage4_modality_attack",
        sf.STAGE4_SCRIPT,
    )

    mcsr_ckpt = sf.safe_torch_load(
        sf.MCSR_CHECKPOINT,
        device,
    )

    if mcsr_ckpt.get("architecture", None) != "latent_mcsr":
        raise RuntimeError("Expected latent_mcsr checkpoint.")

    num_latents = int(mcsr_ckpt["num_latents"])
    if num_latents != TARGET_K:
        raise RuntimeError(
            f"Expected SLAKE K={TARGET_K}, loaded checkpoint has K={num_latents}."
        )

    cfg = mcsr_ckpt.get("model_config", {})
    visual_dim_ckpt = int(cfg.get("visual_dim", 384))
    question_dim_ckpt = int(cfg.get("question_dim", 768))
    num_heads = int(cfg.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(cfg.get("dropout", 0.10))

    print(f"Latent K={num_latents}")
    print(f"Z     = [B, 196, {visual_dim_ckpt}]")
    print(f"Z_min = [B, {num_latents}, {visual_dim_ckpt}]")
    print("Attacker receives visual representation ONLY (no q).")

    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(
        feature_model,
        s4.GROUNDING_CHECKPOINT,
        device,
    )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False

    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)

    if visual_dim != visual_dim_ckpt or question_dim != question_dim_ckpt:
        raise RuntimeError("Feature dimension mismatch with MCSR checkpoint.")

    mcsr = s4.MinimalCausalRepresentationLearner(
        visual_dim=visual_dim,
        question_dim=question_dim,
        num_latents=num_latents,
        num_heads=num_heads,
        dropout=dropout,
    ).to(device)

    mcsr.load_state_dict(
        mcsr_ckpt["learner_state_dict"],
        strict=True,
    )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    train_cache = build_cache(
        "train", sf, s4, feature_model, mcsr, device, cache_dir
    )
    val_cache = build_cache(
        "validate", sf, s4, feature_model, mcsr, device, cache_dir
    )
    test_cache = build_cache(
        "test", sf, s4, feature_model, mcsr, device, cache_dir
    )

    del feature_model, mcsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Majority baseline on test split.
    train_counts = Counter(train_cache["modalities"])
    majority_class = max(CLASSES, key=lambda c: train_counts[c])
    majority_idx = CLASS_TO_INDEX[majority_class]

    y_test = np.asarray(
        [CLASS_TO_INDEX[m] for m in test_cache["modalities"]],
        dtype=np.int64,
    )
    majority_pred = np.full_like(y_test, majority_idx)

    majority_baseline = {
        "majority_class": majority_class,
        "accuracy": float(accuracy_score(y_test, majority_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, majority_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                majority_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }

    print("\nMajority baseline:")
    print(
        f"  {majority_class} | "
        f"Acc={majority_baseline['accuracy']:.4f} | "
        f"BalAcc={majority_baseline['balanced_accuracy']:.4f} | "
        f"MacroF1={majority_baseline['macro_f1']:.4f}"
    )

    all_results = {}
    all_prediction_rows = []

    for representation in REPRESENTATIONS:
        print("\n" + "=" * 118)
        print(f"MODALITY ATTACK | {representation}")
        print("=" * 118)

        train_ds = ModalityAttackDataset(train_cache, representation)
        val_ds = ModalityAttackDataset(val_cache, representation)
        test_ds = ModalityAttackDataset(test_cache, representation)

        runs = []

        for seed in ATTACK_SEEDS:
            print(f"\n  Seed {seed}")

            metrics = train_one_seed(
                train_ds=train_ds,
                val_ds=val_ds,
                test_ds=test_ds,
                train_cache=train_cache,
                visual_dim=visual_dim,
                seed=seed,
                device=device,
            )

            auc_text = (
                "N/A"
                if metrics["macro_ovr_auc"] is None
                else f"{metrics['macro_ovr_auc']:.4f}"
            )

            print(
                f"    TEST | "
                f"BalAcc={metrics['balanced_accuracy']:.4f} | "
                f"MacroF1={metrics['macro_f1']:.4f} | "
                f"Acc={metrics['accuracy']:.4f} | "
                f"MacroOVR-AUC={auc_text}"
            )
            print(
                "    Recall | "
                + " | ".join(
                    f"{c}={metrics['per_class_recall'][c]:.4f}"
                    for c in CLASSES
                )
            )

            run_record = {
                k: v
                for k, v in metrics.items()
                if k != "prediction_rows"
            }
            run_record["seed"] = int(seed)
            runs.append(run_record)

            for row in metrics["prediction_rows"]:
                all_prediction_rows.append({
                    "representation": representation,
                    "seed": int(seed),
                    **row,
                })

        all_results[representation] = {
            "runs": runs,
            "summary": summarize_runs(runs),
        }

    # Save predictions.
    if all_prediction_rows:
        with open(predictions_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(all_prediction_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(all_prediction_rows)

    # Save compact summary CSV.
    summary_rows = []
    for representation in REPRESENTATIONS:
        s = all_results[representation]["summary"]
        summary_rows.append({
            "representation": representation,
            "accuracy_mean": s["accuracy"]["mean"],
            "accuracy_std": s["accuracy"]["std"],
            "balanced_accuracy_mean": s["balanced_accuracy"]["mean"],
            "balanced_accuracy_std": s["balanced_accuracy"]["std"],
            "macro_f1_mean": s["macro_f1"]["mean"],
            "macro_f1_std": s["macro_f1"]["std"],
            "macro_ovr_auc_mean": s["macro_ovr_auc"]["mean"],
            "macro_ovr_auc_std": s["macro_ovr_auc"]["std"],
            "MRI_recall_mean": s["per_class_recall"]["MRI"]["mean"],
            "MRI_recall_std": s["per_class_recall"]["MRI"]["std"],
            "XRay_recall_mean": s["per_class_recall"]["X-Ray"]["mean"],
            "XRay_recall_std": s["per_class_recall"]["X-Ray"]["std"],
            "Other_recall_mean": s["per_class_recall"]["Other"]["mean"],
            "Other_recall_std": s["per_class_recall"]["Other"]["std"],
        })

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    results = {
        "dataset": "SLAKE",
        "experiment": "modality_attribute_inference",
        "target_attribute": "modality",
        "classes": CLASSES,
        "target_k": TARGET_K,
        "splitfed_script": str(SPLITFED_SCRIPT),
        "stage4_script": str(sf.STAGE4_SCRIPT),
        "mcsr_checkpoint": str(sf.MCSR_CHECKPOINT),
        "attacker_inputs": {
            "Z": "Full visual tokens only; q not provided",
            "Z_min": "Minimal visual latent tokens only; q not provided",
        },
        "same_attacker_architecture": True,
        "primary_metrics": [
            "balanced_accuracy",
            "macro_f1",
        ],
        "majority_baseline": majority_baseline,
        "split_counts": {
            "train": dict(Counter(train_cache["modalities"])),
            "validate": dict(Counter(val_cache["modalities"])),
            "test": dict(Counter(test_cache["modalities"])),
        },
        "results": all_results,
        "interpretation": (
            "Lower balanced accuracy and macro-F1 for Z_min than Z indicate "
            "reduced modality attribute leakage under this attacker. "
            "This is empirical privacy evidence, not a formal guarantee."
        ),
    }

    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Final console summary.
    print("\n" + "=" * 118)
    print("FINAL SLAKE MODALITY-INFERENCE RESULTS")
    print("=" * 118)

    print(
        f"\nMajority baseline | "
        f"Acc={majority_baseline['accuracy']:.4f} | "
        f"BalAcc={majority_baseline['balanced_accuracy']:.4f} | "
        f"MacroF1={majority_baseline['macro_f1']:.4f}"
    )

    for representation in REPRESENTATIONS:
        s = all_results[representation]["summary"]

        auc_mean = s["macro_ovr_auc"]["mean"]
        auc_std = s["macro_ovr_auc"]["std"]
        auc_text = (
            "N/A"
            if auc_mean is None
            else f"{auc_mean:.4f} ± {auc_std:.4f}"
        )

        print(f"\n{representation}")
        print(
            f"  Accuracy      : "
            f"{s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}"
        )
        print(
            f"  Balanced Acc. : "
            f"{s['balanced_accuracy']['mean']:.4f} ± "
            f"{s['balanced_accuracy']['std']:.4f}"
        )
        print(
            f"  Macro F1      : "
            f"{s['macro_f1']['mean']:.4f} ± {s['macro_f1']['std']:.4f}"
        )
        print(f"  Macro OVR AUC : {auc_text}")

        for c in CLASSES:
            r = s["per_class_recall"][c]
            print(
                f"  Recall {c:<6}: "
                f"{r['mean']:.4f} ± {r['std']:.4f}"
            )

    z_bal = all_results["Z"]["summary"]["balanced_accuracy"]["mean"]
    zm_bal = all_results["Z_min"]["summary"]["balanced_accuracy"]["mean"]
    z_f1 = all_results["Z"]["summary"]["macro_f1"]["mean"]
    zm_f1 = all_results["Z_min"]["summary"]["macro_f1"]["mean"]

    print("\nPrivacy comparison (Z_min - Z):")
    print(f"  Balanced accuracy change : {zm_bal - z_bal:+.4f}")
    print(f"  Macro-F1 change          : {zm_f1 - z_f1:+.4f}")

    if zm_bal < z_bal and zm_f1 < z_f1:
        print("  Direction                : reduced modality leakage for Z_min.")
    elif zm_bal > z_bal and zm_f1 > z_f1:
        print("  Direction                : increased modality leakage for Z_min.")
    else:
        print("  Direction                : mixed; inspect both primary metrics.")

    print("\nSaved:")
    print("  Results JSON :", results_json)
    print("  Summary CSV  :", summary_csv)
    print("  Predictions  :", predictions_csv)
    print("=" * 118 + "\n")


if __name__ == "__main__":
    main()
