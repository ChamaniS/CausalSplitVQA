# ============================================================
# 12_client_attribute_inference_PathVQA.py
# CausalSplit-VQA — PathVQA Visual-Client Attribute-Inference Attack
# ============================================================
#
# IMPORTANT TERMINOLOGY
# ---------------------
# PathVQA does NOT use MRI / X-Ray / Other modality labels in the
# reconstruction/SplitFed pipeline. Instead, it uses a 3-client
# IMAGE-LEVEL frozen-ViT K-Means partition:
#
#   Client-1 / Client-2 / Client-3
#
# Therefore this script attacks the recoverability of that learned
# visual client/cluster attribute from:
#
#   1) Full visual representation Z
#   2) Minimal representation Z_min
#
# It follows the SAME client-partition procedure as the working
# PathVQA reconstruction code:
#   - cache train / validation / test activations
#   - build one descriptor per unique train image
#   - fit K-Means on TRAIN unique images only
#   - remap clusters by size
#   - assign validation/test images to nearest TRAIN centroid
#
# Privacy interpretation:
#   lower client-inference Balanced Accuracy / Macro-F1 from Z_min
#   than from Z indicates reduced visual-cluster attribute leakage.
#
# This is an empirical attribute-inference test, NOT a formal
# privacy guarantee.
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
# PATHS — SAME AS PATHVQA RECONSTRUCTION CODE
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

SPLITFED_SCRIPT_CANDIDATES = [
    SCRIPT_DIR / "7_SplitFed_3client_CE.py",
    SCRIPT_DIR / "7_splitfed_3client_pathvqa_ce_clean.py",
    SCRIPT_DIR / "7_splitfed_3client_pathvqa_ce.py",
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
ATTACK_BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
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

CLIENT_ORDER = ["Client-1", "Client-2", "Client-3"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLIENT_ORDER)}
INDEX_TO_CLASS = {i: name for name, i in CLASS_TO_INDEX.items()}

REPRESENTATIONS = ["Z", "Z_min"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# HELPERS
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


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


# ============================================================
# CACHE PATHVQA ACTIVATIONS
# ============================================================

def cache_path(cache_dir, split):
    return cache_dir / f"{split}_client_attribute_features.pt"


@torch.no_grad()
def build_cache(split, sf, s4, feature_model, mcsr, device, cache_dir):
    """
    Cache PathVQA Full-Z and Z_min.

    Client labels are assigned AFTER all three splits are cached using
    the exact same image-level frozen-ViT K-Means procedure as the
    PathVQA reconstruction/SplitFed code.
    """
    path = cache_path(cache_dir, split)

    if USE_CACHE and path.exists():
        print(f"\nLoading cache: {path}")
        cache = safe_load(path, "cpu")

        required = {
            "z_full",
            "z_min",
            "image_ids",
            "questions",
            "dataset_indices",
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

    _, loader = sf.build_original_loader(s4, split)

    z_all = []
    zmin_all = []
    image_ids = []
    questions = []
    indices = []

    print("\n" + "=" * 105)
    print(f"PRECOMPUTING PATHVQA {split.upper()} REPRESENTATIONS")
    print("=" * 105)

    feature_model.eval()
    mcsr.eval()

    for bi, batch in enumerate(loader):
        images = batch["image"].to(device)
        qs = batch["question"]
        batch_image_ids = batch["image_id"]
        dataset_indices = batch["dataset_index"]

        z, q, _ = feature_model.extract(images, qs)
        zmin, _ = mcsr(z, q)

        if z.dim() != 3:
            raise RuntimeError(
                f"Expected Z [B,N,D], got {tuple(z.shape)}"
            )

        if zmin.dim() != 3 or zmin.size(1) != TARGET_K:
            raise RuntimeError(
                f"Expected Z_min [B,{TARGET_K},D], got {tuple(zmin.shape)}"
            )

        z_all.append(
            z.detach().cpu().half()
            if CACHE_FP16
            else z.detach().cpu()
        )

        zmin_all.append(
            zmin.detach().cpu().half()
            if CACHE_FP16
            else zmin.detach().cpu()
        )

        image_ids.extend(str(x) for x in batch_image_ids)
        questions.extend(str(x) for x in qs)

        if torch.is_tensor(dataset_indices):
            indices.extend(
                int(x)
                for x in dataset_indices.detach().cpu().tolist()
            )
        else:
            indices.extend(int(x) for x in dataset_indices)

        if (bi + 1) % 25 == 0:
            print(f"  extracted {sum(x.size(0) for x in z_all)}")

    cache = {
        "dataset": "PathVQA",
        "split": split,
        "z_full": torch.cat(z_all, dim=0),
        "z_min": torch.cat(zmin_all, dim=0),
        "image_ids": image_ids,
        "img_names": image_ids,
        "questions": questions,
        "dataset_indices": indices,
    }

    print(f"\n{split.upper()} cached QA pairs : {len(image_ids)}")
    print(f"{split.upper()} unique images   : {len(set(image_ids))}")

    if USE_CACHE:
        torch.save(cache, str(path))
        print("Saved:", path)

    return cache


# ============================================================
# EXACT PATHVQA 3-CLIENT VISUAL PARTITION
# Copied/adapted from reconstruction pipeline.
# ============================================================

def unique_image_matrix(cache):
    """
    One 384-D descriptor per unique image:
        mean over Z_full tokens
        -> average duplicate QA copies
        -> L2 normalize.
    """
    sums = {}
    counts = {}

    for idx, image_id in enumerate(cache["image_ids"]):
        embedding = cache["z_full"][idx].float().mean(dim=0)
        embedding = F.normalize(
            embedding,
            p=2,
            dim=0,
        )

        if image_id not in sums:
            sums[image_id] = embedding.clone()
            counts[image_id] = 1
        else:
            sums[image_id] += embedding
            counts[image_id] += 1

    image_ids = sorted(sums.keys())

    matrix = torch.stack(
        [
            sums[image_id] / float(counts[image_id])
            for image_id in image_ids
        ],
        dim=0,
    )

    matrix = F.normalize(
        matrix,
        p=2,
        dim=-1,
    )

    return image_ids, matrix.numpy()


def squared_euclidean_distance(x, centroids):
    return (
        (x[:, None, :] - centroids[None, :, :]) ** 2
    ).sum(axis=2)


def initialize_kmeans_plus_plus(x, k, seed):
    rng = np.random.default_rng(seed)
    n = x.shape[0]

    if n < k:
        raise RuntimeError(
            f"Cannot create {k} clients from only {n} unique images."
        )

    first = int(rng.integers(0, n))
    centroids = [x[first].copy()]

    min_dist_sq = (
        (x - centroids[0]) ** 2
    ).sum(axis=1)

    while len(centroids) < k:
        total = float(min_dist_sq.sum())

        if total <= 0:
            next_index = int(
                rng.integers(0, n)
            )
        else:
            probability = min_dist_sq / total
            next_index = int(
                rng.choice(n, p=probability)
            )

        centroids.append(
            x[next_index].copy()
        )

        new_dist_sq = (
            (x - centroids[-1]) ** 2
        ).sum(axis=1)

        min_dist_sq = np.minimum(
            min_dist_sq,
            new_dist_sq,
        )

    return np.stack(
        centroids,
        axis=0,
    )


def fit_kmeans(x, k, seed, max_iter=100, tol=1e-6):
    centroids = initialize_kmeans_plus_plus(
        x,
        k,
        seed,
    )

    previous_labels = None

    for iteration in range(
        1,
        max_iter + 1,
    ):
        distance = squared_euclidean_distance(
            x,
            centroids,
        )

        labels = distance.argmin(
            axis=1
        )

        # Empty-cluster repair.
        for cluster_id in range(k):
            if not np.any(
                labels == cluster_id
            ):
                assigned_distance = distance[
                    np.arange(x.shape[0]),
                    labels,
                ]

                farthest_index = int(
                    np.argmax(
                        assigned_distance
                    )
                )

                labels[
                    farthest_index
                ] = cluster_id

        new_centroids = np.zeros_like(
            centroids
        )

        for cluster_id in range(k):
            members = x[
                labels == cluster_id
            ]

            new_centroids[
                cluster_id
            ] = members.mean(
                axis=0
            )

        norms = np.linalg.norm(
            new_centroids,
            axis=1,
            keepdims=True,
        )

        new_centroids = (
            new_centroids
            / np.maximum(
                norms,
                1e-12,
            )
        )

        shift = float(
            np.sqrt(
                (
                    (new_centroids - centroids) ** 2
                ).sum(axis=1)
            ).max()
        )

        same_labels = (
            previous_labels is not None
            and np.array_equal(
                labels,
                previous_labels,
            )
        )

        centroids = new_centroids

        if shift <= tol or same_labels:
            print(
                f"K-Means converged at iteration {iteration}."
            )
            break

        previous_labels = labels.copy()

    distance = squared_euclidean_distance(
        x,
        centroids,
    )

    labels = distance.argmin(
        axis=1
    )

    return labels, centroids


def remap_clusters_by_size(labels, centroids):
    counts = Counter(
        int(x)
        for x in labels.tolist()
    )

    old_ids = sorted(
        range(len(CLIENT_ORDER)),
        key=lambda cluster_id: (
            -counts[cluster_id],
            cluster_id,
        ),
    )

    mapping = {
        old_id: new_id
        for new_id, old_id in enumerate(old_ids)
    }

    remapped_labels = np.asarray(
        [
            mapping[int(label)]
            for label in labels
        ],
        dtype=np.int64,
    )

    remapped_centroids = np.stack(
        [
            centroids[old_id]
            for old_id in old_ids
        ],
        axis=0,
    )

    return (
        remapped_labels,
        remapped_centroids,
    )


def fit_train_client_partition(train_cache):
    print("\n" + "=" * 105)
    print("FITTING PATHVQA 3-CLIENT VISUAL PARTITION")
    print("=" * 105)

    image_ids, matrix = unique_image_matrix(
        train_cache
    )

    print(
        "Unique train images:",
        len(image_ids),
    )
    print(
        "Visual embedding shape:",
        matrix.shape,
    )

    labels, centroids = fit_kmeans(
        matrix,
        k=len(CLIENT_ORDER),
        seed=SEED,
    )

    labels, centroids = remap_clusters_by_size(
        labels,
        centroids,
    )

    image_to_client = {
        image_id: CLIENT_ORDER[int(label)]
        for image_id, label in zip(
            image_ids,
            labels.tolist(),
        )
    }

    return (
        image_to_client,
        centroids,
    )


def assign_cache_to_clients(
    cache,
    train_centroids,
    fixed_train_mapping=None,
):
    if fixed_train_mapping is not None:
        image_to_client = dict(
            fixed_train_mapping
        )
    else:
        image_ids, matrix = unique_image_matrix(
            cache
        )

        distance = squared_euclidean_distance(
            matrix,
            train_centroids,
        )

        nearest = distance.argmin(
            axis=1
        )

        image_to_client = {
            image_id: CLIENT_ORDER[int(cluster_id)]
            for image_id, cluster_id in zip(
                image_ids,
                nearest.tolist(),
            )
        }

    clients = []

    for image_id in cache["image_ids"]:
        if image_id not in image_to_client:
            raise RuntimeError(
                f"No client assignment for image {image_id!r}"
            )

        clients.append(
            image_to_client[image_id]
        )

    cache["clients"] = clients

    # Compatibility alias with reconstruction code.
    cache["modalities"] = clients

    return image_to_client


def print_client_partition(split_name, cache):
    print(
        f"\n{split_name.upper()} VISUAL CLIENT PARTITION"
    )
    print("-" * 90)

    counts = Counter(
        cache["clients"]
    )

    image_sets = {
        client: set()
        for client in CLIENT_ORDER
    }

    for image_id, client in zip(
        cache["image_ids"],
        cache["clients"],
    ):
        image_sets[
            client
        ].add(
            image_id
        )

    for client in CLIENT_ORDER:
        print(
            f"  {client:<9} | "
            f"QA={counts[client]:5d} | "
            f"Images={len(image_sets[client]):4d}"
        )

    for i in range(
        len(CLIENT_ORDER)
    ):
        for j in range(
            i + 1,
            len(CLIENT_ORDER),
        ):
            overlap = (
                image_sets[CLIENT_ORDER[i]]
                & image_sets[CLIENT_ORDER[j]]
            )

            if overlap:
                raise RuntimeError(
                    f"Image leakage between "
                    f"{CLIENT_ORDER[i]} and {CLIENT_ORDER[j]}"
                )

    print(
        "  Image-disjoint check: PASSED"
    )


# ============================================================
# ATTACK DATASET
# ============================================================

class ClientAttributeAttackDataset(Dataset):
    def __init__(
        self,
        cache,
        representation,
    ):
        self.cache = cache
        self.representation = representation

        if "clients" not in cache:
            raise RuntimeError(
                "Client labels have not been assigned to this cache."
            )

    def __len__(self):
        return len(
            self.cache["clients"]
        )

    def __getitem__(self, idx):
        if self.representation == "Z":
            tokens = self.cache[
                "z_full"
            ][idx]
        else:
            tokens = self.cache[
                "z_min"
            ][idx]

        client = self.cache[
            "clients"
        ][idx]

        return {
            "tokens": tokens.float(),
            "label": CLASS_TO_INDEX[client],
            "client": client,
            "image_id": str(
                self.cache["image_ids"][idx]
            ),
            "question": str(
                self.cache["questions"][idx]
            ),
            "dataset_index": int(
                self.cache["dataset_indices"][idx]
            ),
        }


def collate_attack(batch):
    return {
        "tokens": torch.stack(
            [x["tokens"] for x in batch]
        ),
        "label": torch.tensor(
            [x["label"] for x in batch],
            dtype=torch.long,
        ),
        "client": [
            x["client"]
            for x in batch
        ],
        "image_id": [
            x["image_id"]
            for x in batch
        ],
        "question": [
            x["question"]
            for x in batch
        ],
        "dataset_index": torch.tensor(
            [x["dataset_index"] for x in batch],
            dtype=torch.long,
        ),
    }


# ============================================================
# SAME VARIABLE-TOKEN ATTACKER FOR Z AND Z_min
# ============================================================

class TokenClientAttributeAttacker(nn.Module):
    """
    Same architecture for both representations:

      Z     : [B,196,384]
      Z_min : [B,K,384]

    A learned attribute query cross-attends to observed tokens,
    then predicts Client-1 / Client-2 / Client-3.

    The attacker receives NO question embedding.
    """
    def __init__(
        self,
        input_dim=384,
        hidden_dim=256,
        heads=4,
        dropout=0.20,
    ):
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by heads"
            )

        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.token_proj = nn.Linear(
            input_dim,
            hidden_dim,
        )

        self.attribute_query = nn.Parameter(
            torch.randn(
                1,
                hidden_dim,
            ) * 0.02
        )

        self.q_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
        )
        self.k_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
        )
        self.v_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
        )
        self.out_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.norm1 = nn.LayerNorm(
            hidden_dim
        )
        self.norm2 = nn.LayerNorm(
            hidden_dim
        )

        self.ffn = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim * 2,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim * 2,
                hidden_dim,
            ),
            nn.Dropout(
                dropout
            ),
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim // 2,
                len(CLIENT_ORDER),
            ),
        )

    def split_heads(self, x):
        b, n, h = x.shape

        return (
            x.view(
                b,
                n,
                self.heads,
                self.head_dim,
            )
            .permute(
                0,
                2,
                1,
                3,
            )
        )

    def merge_heads(self, x):
        b, heads, n, d = x.shape

        return (
            x.permute(
                0,
                2,
                1,
                3,
            )
            .contiguous()
            .view(
                b,
                n,
                heads * d,
            )
        )

    def forward(self, tokens):
        b = tokens.size(0)

        x = self.token_proj(
            tokens
        )

        query = (
            self.attribute_query
            .unsqueeze(0)
            .expand(
                b,
                -1,
                -1,
            )
        )

        q = self.split_heads(
            self.q_proj(
                query
            )
        )
        k = self.split_heads(
            self.k_proj(
                x
            )
        )
        v = self.split_heads(
            self.v_proj(
                x
            )
        )

        attn = torch.matmul(
            q,
            k.transpose(
                -2,
                -1,
            ),
        )

        attn = (
            attn
            / np.sqrt(
                self.head_dim
            )
        )

        attn = F.softmax(
            attn,
            dim=-1,
        )

        context = torch.matmul(
            attn,
            v,
        )

        context = self.merge_heads(
            context
        )

        context = self.out_proj(
            context
        )

        h = self.norm1(
            query + context
        )

        h = self.norm2(
            h + self.ffn(h)
        )

        return self.classifier(
            h[:, 0, :]
        )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def class_weights_from_train(train_cache):
    labels = np.asarray(
        [
            CLASS_TO_INDEX[c]
            for c in train_cache["clients"]
        ],
        dtype=np.int64,
    )

    counts = np.bincount(
        labels,
        minlength=len(CLIENT_ORDER),
    ).astype(np.float64)

    if np.any(
        counts == 0
    ):
        raise RuntimeError(
            f"Missing class in train split: {counts.tolist()}"
        )

    weights = (
        counts.sum()
        / (
            len(CLIENT_ORDER)
            * counts
        )
    )

    weights = (
        weights
        / weights.mean()
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    dataset,
    device,
):
    loader = DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_attack,
    )

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []
    metadata = []

    for batch in loader:
        tokens = batch[
            "tokens"
        ].to(device)

        labels = batch[
            "label"
        ].to(device)

        logits = model(
            tokens
        )

        probs = F.softmax(
            logits,
            dim=-1,
        )

        preds = logits.argmax(
            dim=-1
        )

        y_true.extend(
            labels.cpu().numpy().tolist()
        )
        y_pred.extend(
            preds.cpu().numpy().tolist()
        )
        y_prob.extend(
            probs.cpu().numpy().tolist()
        )

        for i in range(
            len(batch["client"])
        ):
            metadata.append(
                {
                    "dataset_index": int(
                        batch["dataset_index"][i].item()
                    ),
                    "image_id": batch[
                        "image_id"
                    ][i],
                    "question": batch[
                        "question"
                    ][i],
                    "true_client": batch[
                        "client"
                    ][i],
                }
            )

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )
    y_pred = np.asarray(
        y_pred,
        dtype=np.int64,
    )
    y_prob = np.asarray(
        y_prob,
        dtype=np.float64,
    )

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
        labels=list(
            range(
                len(CLIENT_ORDER)
            )
        ),
        average=None,
        zero_division=0,
    )

    prediction_rows = []

    for meta, yt, yp, prob in zip(
        metadata,
        y_true,
        y_pred,
        y_prob,
    ):
        prediction_rows.append(
            {
                **meta,
                "true_label": int(yt),
                "predicted_label": int(yp),
                "predicted_client": INDEX_TO_CLASS[
                    int(yp)
                ],
                "p_Client1": float(
                    prob[
                        CLASS_TO_INDEX["Client-1"]
                    ]
                ),
                "p_Client2": float(
                    prob[
                        CLASS_TO_INDEX["Client-2"]
                    ]
                ),
                "p_Client3": float(
                    prob[
                        CLASS_TO_INDEX["Client-3"]
                    ]
                ),
            }
        )

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_ovr_auc": macro_auc,
        "per_class_recall": {
            CLIENT_ORDER[i]: float(
                recalls[i]
            )
            for i in range(
                len(CLIENT_ORDER)
            )
        },
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(
                range(
                    len(CLIENT_ORDER)
                )
            ),
        ).tolist(),
        "prediction_rows": prediction_rows,
    }


# ============================================================
# TRAIN ONE ATTACKER
# ============================================================

def train_one_seed(
    train_ds,
    val_ds,
    test_ds,
    train_cache,
    visual_dim,
    seed,
    device,
):
    set_seed(
        seed
    )

    model = TokenClientAttributeAttacker(
        input_dim=visual_dim,
        hidden_dim=ATTACKER_DIM,
        heads=ATTACKER_HEADS,
        dropout=ATTACKER_DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_from_train(
            train_cache
        ).to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=ATTACK_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_attack,
    )

    best_score = -float(
        "inf"
    )
    best_epoch = -1
    best_state = None
    stale = 0

    for epoch in range(
        1,
        ATTACK_EPOCHS + 1,
    ):
        model.train()

        for batch in train_loader:
            tokens = batch[
                "tokens"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)

            logits = model(
                tokens
            )

            loss = criterion(
                logits,
                labels,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )

            optimizer.step()

        val_metrics = evaluate(
            model,
            val_ds,
            device,
        )

        score = val_metrics[
            "balanced_accuracy"
        ]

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

        if (
            epoch == 1
            or epoch % 10 == 0
            or stale >= EARLY_STOPPING_PATIENCE
        ):
            print(
                f"    epoch={epoch:03d} | "
                f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
                f"val_macroF1={val_metrics['macro_f1']:.4f}"
            )

        if stale >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(
            "No attacker checkpoint selected."
        )

    model.load_state_dict(
        best_state,
        strict=True,
    )

    model.to(
        device
    ).eval()

    test_metrics = evaluate(
        model,
        test_ds,
        device,
    )

    test_metrics[
        "best_epoch"
    ] = int(
        best_epoch
    )

    test_metrics[
        "best_val_balanced_accuracy"
    ] = float(
        best_score
    )

    return test_metrics


def summarize_runs(runs):
    metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
    ]

    summary = {
        key: mean_std(
            [r[key] for r in runs]
        )
        for key in metric_keys
    }

    aucs = [
        r["macro_ovr_auc"]
        for r in runs
        if r["macro_ovr_auc"] is not None
    ]

    summary[
        "macro_ovr_auc"
    ] = (
        mean_std(
            aucs
        )
        if aucs
        else {
            "mean": None,
            "std": None,
        }
    )

    summary[
        "per_class_recall"
    ] = {
        client: mean_std(
            [
                r[
                    "per_class_recall"
                ][client]
                for r in runs
            ]
        )
        for client in CLIENT_ORDER
    }

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 118)
    print(
        "CAUSALSPLIT-VQA - PATHVQA VISUAL-CLIENT ATTRIBUTE-INFERENCE ATTACK"
    )
    print(
        "Predict Client-1 / Client-2 / Client-3 from Full-Z vs Z_min"
    )
    print("=" * 118)

    if not SPLITFED_SCRIPT.exists():
        raise FileNotFoundError(
            "Could not find PathVQA SplitFed script.\n"
            + "\n".join(
                str(p)
                for p in SPLITFED_SCRIPT_CANDIDATES
            )
        )

    sf = load_module(
        "causalsplit_splitfed_pathvqa_attribute_attack",
        SPLITFED_SCRIPT,
    )

    project_root = sf.PROJECT_ROOT

    output_dir = (
        project_root
        / f"step12_client_attribute_inference_pathvqa_K{TARGET_K}"
    )

    cache_dir = (
        output_dir
        / "activation_cache"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_json = (
        output_dir
        / f"client_attribute_inference_results_pathvqa_K{TARGET_K}.json"
    )

    summary_csv = (
        output_dir
        / f"client_attribute_inference_summary_pathvqa_K{TARGET_K}.csv"
    )

    predictions_csv = (
        output_dir
        / f"client_attribute_inference_predictions_pathvqa_K{TARGET_K}.csv"
    )

    partition_json = (
        output_dir
        / "pathvqa_3client_visual_partition.json"
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print(
        "SplitFed script:",
        SPLITFED_SCRIPT,
    )
    print(
        "Stage-4 script:",
        sf.STAGE4_SCRIPT,
    )
    print(
        "MCSR checkpoint:",
        sf.MCSR_CHECKPOINT,
    )
    print(
        "Output directory:",
        output_dir,
    )

    # ========================================================
    # LOAD EXACT PATHVQA STAGE-4 + MCSR
    # ========================================================

    s4 = sf.load_python_module(
        "causalsplit_stage4_pathvqa_attribute_attack",
        sf.STAGE4_SCRIPT,
    )

    mcsr_ckpt = sf.safe_torch_load(
        sf.MCSR_CHECKPOINT,
        device,
    )

    if mcsr_ckpt.get(
        "architecture",
        None,
    ) != "latent_mcsr":
        raise RuntimeError(
            "Expected latent_mcsr checkpoint."
        )

    num_latents = int(
        mcsr_ckpt["num_latents"]
    )

    if num_latents != TARGET_K:
        raise RuntimeError(
            f"Expected PathVQA K={TARGET_K}, "
            f"but loaded checkpoint has K={num_latents}."
        )

    cfg = mcsr_ckpt.get(
        "model_config",
        {},
    )

    visual_dim_ckpt = int(
        cfg.get(
            "visual_dim",
            384,
        )
    )

    question_dim_ckpt = int(
        cfg.get(
            "question_dim",
            768,
        )
    )

    num_heads = int(
        cfg.get(
            "num_heads",
            getattr(
                s4,
                "NUM_HEADS",
                4,
            ),
        )
    )

    dropout = float(
        cfg.get(
            "dropout",
            0.10,
        )
    )

    print(
        f"Latent K={num_latents}"
    )
    print(
        f"Z     = [B, 196, {visual_dim_ckpt}]"
    )
    print(
        f"Z_min = [B, {num_latents}, {visual_dim_ckpt}]"
    )
    print(
        "Attacker receives visual representation ONLY (no q)."
    )

    feature_model = s4.FrozenFeatureModel().to(
        device
    )

    s4.load_grounder_checkpoint(
        feature_model,
        s4.GROUNDING_CHECKPOINT,
        device,
    )

    feature_model.eval()

    for p in feature_model.parameters():
        p.requires_grad = False

    visual_dim = int(
        feature_model.vision_encoder.dim
    )

    question_dim = int(
        feature_model.question_encoder.dim
    )

    if (
        visual_dim != visual_dim_ckpt
        or question_dim != question_dim_ckpt
    ):
        raise RuntimeError(
            "Feature dimension mismatch with MCSR checkpoint."
        )

    mcsr = s4.MinimalCausalRepresentationLearner(
        visual_dim=visual_dim,
        question_dim=question_dim,
        num_latents=num_latents,
        num_heads=num_heads,
        dropout=dropout,
    ).to(device)

    mcsr.load_state_dict(
        mcsr_ckpt[
            "learner_state_dict"
        ],
        strict=True,
    )

    mcsr.eval()

    for p in mcsr.parameters():
        p.requires_grad = False

    # ========================================================
    # CACHE EXACT PATHVQA SPLITS
    # Note: reconstruction code uses "validation", not "validate".
    # ========================================================

    train_cache = build_cache(
        "train",
        sf,
        s4,
        feature_model,
        mcsr,
        device,
        cache_dir,
    )

    val_cache = build_cache(
        "validation",
        sf,
        s4,
        feature_model,
        mcsr,
        device,
        cache_dir,
    )

    test_cache = build_cache(
        "test",
        sf,
        s4,
        feature_model,
        mcsr,
        device,
        cache_dir,
    )

    # ========================================================
    # RECREATE EXACT 3-CLIENT VISUAL PARTITION
    # ========================================================

    (
        train_image_to_client,
        train_centroids,
    ) = fit_train_client_partition(
        train_cache
    )

    assign_cache_to_clients(
        train_cache,
        train_centroids,
        fixed_train_mapping=train_image_to_client,
    )

    val_image_to_client = assign_cache_to_clients(
        val_cache,
        train_centroids,
        fixed_train_mapping=None,
    )

    test_image_to_client = assign_cache_to_clients(
        test_cache,
        train_centroids,
        fixed_train_mapping=None,
    )

    print_client_partition(
        "train",
        train_cache,
    )
    print_client_partition(
        "validation",
        val_cache,
    )
    print_client_partition(
        "test",
        test_cache,
    )

    with open(
        partition_json,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "dataset": "PathVQA",
                "partition_method": "image_level_frozen_vit_kmeans",
                "fit_on": "unique_train_images_only",
                "validation_test_assignment": "nearest_train_centroid",
                "clients": CLIENT_ORDER,
                "train_image_to_client": train_image_to_client,
                "validation_image_to_client": val_image_to_client,
                "test_image_to_client": test_image_to_client,
            },
            f,
            indent=2,
        )

    print(
        "\nPathVQA client partition saved:"
    )
    print(
        partition_json
    )

    del feature_model
    del mcsr

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ========================================================
    # MAJORITY-CLASS BASELINE
    # ========================================================

    train_counts = Counter(
        train_cache["clients"]
    )

    majority_class = max(
        CLIENT_ORDER,
        key=lambda c: train_counts[c],
    )

    majority_idx = CLASS_TO_INDEX[
        majority_class
    ]

    y_test = np.asarray(
        [
            CLASS_TO_INDEX[c]
            for c in test_cache["clients"]
        ],
        dtype=np.int64,
    )

    majority_pred = np.full_like(
        y_test,
        majority_idx,
    )

    majority_baseline = {
        "majority_class": majority_class,
        "accuracy": float(
            accuracy_score(
                y_test,
                majority_pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_test,
                majority_pred,
            )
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

    print(
        "\nMajority baseline:"
    )

    print(
        f"  {majority_class} | "
        f"Acc={majority_baseline['accuracy']:.4f} | "
        f"BalAcc={majority_baseline['balanced_accuracy']:.4f} | "
        f"MacroF1={majority_baseline['macro_f1']:.4f}"
    )

    # ========================================================
    # TRAIN ATTRIBUTE ATTACKERS
    # ========================================================

    all_results = {}
    all_prediction_rows = []

    for representation in REPRESENTATIONS:
        print("\n" + "=" * 118)
        print(
            f"CLIENT ATTRIBUTE ATTACK | {representation}"
        )
        print("=" * 118)

        train_ds = ClientAttributeAttackDataset(
            train_cache,
            representation,
        )

        val_ds = ClientAttributeAttackDataset(
            val_cache,
            representation,
        )

        test_ds = ClientAttributeAttackDataset(
            test_cache,
            representation,
        )

        runs = []

        for seed in ATTACK_SEEDS:
            print(
                f"\n  Seed {seed}"
            )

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
                    for c in CLIENT_ORDER
                )
            )

            run_record = {
                k: v
                for k, v in metrics.items()
                if k != "prediction_rows"
            }

            run_record[
                "seed"
            ] = int(seed)

            runs.append(
                run_record
            )

            for row in metrics[
                "prediction_rows"
            ]:
                all_prediction_rows.append(
                    {
                        "representation": representation,
                        "seed": int(seed),
                        **row,
                    }
                )

        all_results[
            representation
        ] = {
            "runs": runs,
            "summary": summarize_runs(
                runs
            ),
        }

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    if all_prediction_rows:
        with open(
            predictions_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    all_prediction_rows[0].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(
                all_prediction_rows
            )

    # ========================================================
    # SAVE SUMMARY CSV
    # ========================================================

    summary_rows = []

    for representation in REPRESENTATIONS:
        s = all_results[
            representation
        ][
            "summary"
        ]

        summary_rows.append(
            {
                "representation": representation,
                "accuracy_mean": s["accuracy"]["mean"],
                "accuracy_std": s["accuracy"]["std"],
                "balanced_accuracy_mean": s["balanced_accuracy"]["mean"],
                "balanced_accuracy_std": s["balanced_accuracy"]["std"],
                "macro_f1_mean": s["macro_f1"]["mean"],
                "macro_f1_std": s["macro_f1"]["std"],
                "macro_ovr_auc_mean": s["macro_ovr_auc"]["mean"],
                "macro_ovr_auc_std": s["macro_ovr_auc"]["std"],
                "Client1_recall_mean": s["per_class_recall"]["Client-1"]["mean"],
                "Client1_recall_std": s["per_class_recall"]["Client-1"]["std"],
                "Client2_recall_mean": s["per_class_recall"]["Client-2"]["mean"],
                "Client2_recall_std": s["per_class_recall"]["Client-2"]["std"],
                "Client3_recall_mean": s["per_class_recall"]["Client-3"]["mean"],
                "Client3_recall_std": s["per_class_recall"]["Client-3"]["std"],
            }
        )

    with open(
        summary_csv,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    # ========================================================
    # SAVE JSON
    # ========================================================

    results = {
        "dataset": "PathVQA",
        "experiment": "visual_client_attribute_inference",
        "target_attribute": "image-level frozen-ViT K-Means client label",
        "classes": CLIENT_ORDER,
        "target_k": TARGET_K,
        "splitfed_script": str(
            SPLITFED_SCRIPT
        ),
        "stage4_script": str(
            sf.STAGE4_SCRIPT
        ),
        "mcsr_checkpoint": str(
            sf.MCSR_CHECKPOINT
        ),
        "client_partition": {
            "method": "image_level_frozen_vit_kmeans",
            "fit_on": "unique_train_images_only",
            "validation_test_assignment": "nearest_train_centroid",
            "partition_file": str(
                partition_json
            ),
        },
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
            "train": dict(
                Counter(
                    train_cache["clients"]
                )
            ),
            "validation": dict(
                Counter(
                    val_cache["clients"]
                )
            ),
            "test": dict(
                Counter(
                    test_cache["clients"]
                )
            ),
        },
        "results": all_results,
        "interpretation": (
            "Lower balanced accuracy and macro-F1 for Z_min than Z indicate "
            "reduced leakage of the PathVQA visual-client/cluster attribute "
            "under this attacker. Because these are learned visual clusters "
            "rather than clinical modality labels, this experiment should be "
            "reported as visual-client or cluster-attribute inference, not "
            "MRI/X-Ray modality inference."
        ),
    }

    with open(
        results_json,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    # ========================================================
    # FINAL CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 118)
    print(
        "FINAL PATHVQA VISUAL-CLIENT ATTRIBUTE-INFERENCE RESULTS"
    )
    print("=" * 118)

    print(
        f"\nMajority baseline | "
        f"Acc={majority_baseline['accuracy']:.4f} | "
        f"BalAcc={majority_baseline['balanced_accuracy']:.4f} | "
        f"MacroF1={majority_baseline['macro_f1']:.4f}"
    )

    for representation in REPRESENTATIONS:
        s = all_results[
            representation
        ][
            "summary"
        ]

        auc_mean = s[
            "macro_ovr_auc"
        ][
            "mean"
        ]

        auc_std = s[
            "macro_ovr_auc"
        ][
            "std"
        ]

        auc_text = (
            "N/A"
            if auc_mean is None
            else f"{auc_mean:.4f} ± {auc_std:.4f}"
        )

        print(
            f"\n{representation}"
        )

        print(
            f"  Accuracy      : "
            f"{s['accuracy']['mean']:.4f} ± "
            f"{s['accuracy']['std']:.4f}"
        )

        print(
            f"  Balanced Acc. : "
            f"{s['balanced_accuracy']['mean']:.4f} ± "
            f"{s['balanced_accuracy']['std']:.4f}"
        )

        print(
            f"  Macro F1      : "
            f"{s['macro_f1']['mean']:.4f} ± "
            f"{s['macro_f1']['std']:.4f}"
        )

        print(
            f"  Macro OVR AUC : {auc_text}"
        )

        for client in CLIENT_ORDER:
            r = s[
                "per_class_recall"
            ][
                client
            ]

            print(
                f"  Recall {client:<8}: "
                f"{r['mean']:.4f} ± "
                f"{r['std']:.4f}"
            )

    z_bal = all_results[
        "Z"
    ][
        "summary"
    ][
        "balanced_accuracy"
    ][
        "mean"
    ]

    zm_bal = all_results[
        "Z_min"
    ][
        "summary"
    ][
        "balanced_accuracy"
    ][
        "mean"
    ]

    z_f1 = all_results[
        "Z"
    ][
        "summary"
    ][
        "macro_f1"
    ][
        "mean"
    ]

    zm_f1 = all_results[
        "Z_min"
    ][
        "summary"
    ][
        "macro_f1"
    ][
        "mean"
    ]

    print(
        "\nPrivacy comparison (Z_min - Z):"
    )

    print(
        f"  Balanced accuracy change : "
        f"{zm_bal - z_bal:+.4f}"
    )

    print(
        f"  Macro-F1 change          : "
        f"{zm_f1 - z_f1:+.4f}"
    )

    if (
        zm_bal < z_bal
        and zm_f1 < z_f1
    ):
        print(
            "  Direction                : reduced visual-client leakage for Z_min."
        )
    elif (
        zm_bal > z_bal
        and zm_f1 > z_f1
    ):
        print(
            "  Direction                : increased visual-client leakage for Z_min."
        )
    else:
        print(
            "  Direction                : mixed; inspect both primary metrics."
        )

    print(
        "\nSaved:"
    )

    print(
        "  Results JSON :",
        results_json,
    )
    print(
        "  Summary CSV  :",
        summary_csv,
    )
    print(
        "  Predictions  :",
        predictions_csv,
    )
    print(
        "  Partition    :",
        partition_json,
    )

    print("=" * 118 + "\n")


if __name__ == "__main__":
    main()
