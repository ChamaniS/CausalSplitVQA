# ============================================================
# 7_FedAvg_VQA_PathVQA_3clients_10seeds.py
#
# PathVQA FedAvg VQA baseline
# SAME 3-CLIENT VISUAL-CLUSTER PARTITION AS PATHVQA SPLITFED
#
# Standard FedAvg baseline:
#   - No split point
#   - No Z/Z_min transmission
#   - No grounding/MCSR/counterfactual stages
#   - Frozen ViT + Frozen DistilBERT
#   - Trainable VQA head only
#   - Aggregate VQA-head parameters with weighted FedAvg
#
# Client partition:
#   - Unique TRAIN images only
#   - Frozen ViT mean-pooled image embedding
#   - L2 normalize
#   - K-Means, K=3
#   - All QA pairs for one image remain in one client
#   - Validation/test images -> nearest TRAIN centroid
#
# Multi-seed:
#   - Seeds 42..51
#   - Mean +/- sample std (ddof=1)
# ============================================================
import sys
import json
import csv
import random
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )

PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")
IMAGE_SIZE = 224
GRID_SIZE = 14
NUM_VISUAL_TOKENS = GRID_SIZE * GRID_SIZE
NUM_CLASSES = 2
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3"]
NUM_CLIENTS = len(CLIENT_ORDER)
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
KMEANS_MAX_ITER = 100
KMEANS_TOL = 1e-6
RUN_SEEDS = list(range(42, 52))

OUTPUT_DIR = (PROJECT_ROOT / "step7_fedavg_vqa_pathvqa_visual_3clients_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = (OUTPUT_DIR / "fedavg_vqa_pathvqa_visual_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "fedavg_vqa_pathvqa_visual_10seed_mean_std.json")
SUMMARY_CSV = (OUTPUT_DIR / "fedavg_vqa_pathvqa_visual_10seed_mean_std.csv")
PARTITION_JSON = (OUTPUT_DIR / "pathvqa_visual_partition_counts.json")
PARTITION_ASSIGNMENTS_JSON = (OUTPUT_DIR / "pathvqa_visual_partition_assignments.json")

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], ), ])

class PathVQADataset(Dataset):
    def __init__(self, dataset_dict, split, transform=None):
        super().__init__()
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
            f"Available: {list(dataset_dict.keys())}")
        self.dataset = dataset_dict[split]
        self.split = split
        self.transform = transform
        required = {"image", "question", "answer"}
        missing = required - set(self.dataset.column_names)
        if missing:
            raise KeyError(f"Missing PathVQA columns for split '{split}': "
            f"{sorted(missing)}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for source_index, answer in enumerate(self.dataset["answer"]):
            answer_norm = self.normalize_answer(answer)
            if answer_norm == "yes":
                self.indices.append(source_index)
                self.labels.append(1)
                yes_count += 1
            elif answer_norm == "no":
                self.indices.append(source_index)
                self.labels.append(0)
                no_count += 1
        print(f"\nPathVQA {split}")
        print(f"Original QA pairs : {len(self.dataset):,}")
        print(f"Yes/No QA pairs   : {len(self.indices):,}")
        print(f"YES               : {yes_count:,}")
        print(f"NO                : {no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No QA pairs found in split '{split}'.")
    @staticmethod
    def normalize_answer(answer):
        if answer is None:
            return None
        answer = (str(answer).strip().lower().strip(" .,!?:;\"'"))
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None
    @staticmethod
    def stable_image_id(pil_image):
        filename = getattr(pil_image, "filename", None)
        if filename:
            return Path(filename).name
        small = pil_image.convert("RGB").resize((64, 64))
        arr = np.asarray(small, dtype=np.uint8)
        digest = hashlib.md5(arr.tobytes()).hexdigest()
        return f"pathvqa_{digest}"
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        source_index = self.indices[index]
        sample = self.dataset[source_index]
        pil_image = sample["image"].convert("RGB")
        image_id = self.stable_image_id(pil_image)
        image = pil_image
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "question": str(sample["question"]).strip(), "answer": str(sample["answer"]).strip(),
            "label": torch.tensor(self.labels[index], dtype=torch.long, ), "image_id": image_id,
            "source_index": int(source_index), "dataset_index": int(index), }

class ClientAnnotatedDataset(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.client_labels = [None] * len(base_dataset)
        self.image_ids = [None] * len(base_dataset)
        self.labels = torch.tensor(base_dataset.labels, dtype=torch.long, )
    def __len__(self):
        return len(self.base_dataset)
    def __getitem__(self, index):
        sample = dict(self.base_dataset[index])
        sample["client"] = self.client_labels[index]
        return sample
class DatasetSubset(Dataset):
    def __init__(self, parent_dataset, indices):
        self.parent_dataset = parent_dataset
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        return self.parent_dataset[self.indices[index]]

def collate_fn(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "image_id": [str(sample["image_id"]) for sample in batch],
        "dataset_index": torch.tensor([int(sample["dataset_index"]) for sample in batch], dtype=torch.long, ),
        "source_index": torch.tensor([int(sample["source_index"]) for sample in batch], dtype=torch.long, ),
        "client": [sample.get("client", None) for sample in batch], }

def keep_patch_tokens_only(z):
    if z.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got {tuple(z.shape)}")
    if z.size(1) == NUM_VISUAL_TOKENS:
        return z
    if z.size(1) == NUM_VISUAL_TOKENS + 1:
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 ViT tokens, got {z.size(1)}")

class FederatedVQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM, num_classes=NUM_CLASSES, )
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.question_encoder.parameters():
            p.requires_grad = False
    def forward(self, images, questions):
        device = images.device
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z = self.vision_encoder(images)
            q = self.question_encoder(questions, device, )
        return self.vqa_model(z, q)

def get_federated_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items() if
    key.startswith("vqa_model.")}
def load_federated_state(model, state):
    full_state = model.state_dict()
    for key, value in state.items():
        if key not in full_state:
            raise KeyError(f"Missing model key: {key}")
        full_state[key] = value.to(full_state[key].device)
    model.load_state_dict(full_state, strict=True, )

class FrozenClientPartitionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
    @torch.no_grad()
    def forward(self, images):
        self.vision_encoder.eval()
        z = self.vision_encoder(images)
        z = keep_patch_tokens_only(z)
        image_embedding = z.mean(dim=1)
        return F.normalize(image_embedding, p=2, dim=-1, )

@torch.no_grad()
def extract_unique_image_embeddings(dataset, partition_encoder, device, ):
    loader = DataLoader(dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=torch.cuda.is_available(), )
    sums = {}
    counts = {}
    processed = 0
    print("\nExtracting frozen-ViT image embeddings "
          "for client partition...")
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True, )
        image_ids = batch["image_id"]
        embeddings = (partition_encoder(images).detach().cpu())
        for row_index, image_id in enumerate(image_ids):
            embedding = embeddings[row_index].float()
            if image_id not in sums:
                sums[image_id] = embedding.clone()
                counts[image_id] = 1
            else:
                sums[image_id] += embedding
                counts[image_id] += 1
        processed += len(image_ids)
        if processed % 400 < len(image_ids):
            print(f"  {processed}/{len(dataset)} QA pairs")
    image_ids = sorted(sums.keys())
    matrix = torch.stack([sums[image_id] / float(counts[image_id]) for image_id in image_ids], dim=0, )
    matrix = F.normalize(matrix, p=2, dim=-1, )
    return image_ids, matrix.numpy()

def squared_euclidean_distance(x, centroids):
    return ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
def initialize_kmeans_plus_plus(x, k, seed):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    if n < k:
        raise RuntimeError(f"Cannot create {k} clients from {n} unique images.")
    first = int(rng.integers(0, n))
    centroids = [x[first].copy()]
    min_dist_sq = ((x - centroids[0]) ** 2).sum(axis=1)
    while len(centroids) < k:
        total = float(min_dist_sq.sum())
        if total <= 0:
            next_index = int(rng.integers(0, n))
        else:
            probability = min_dist_sq / total
            next_index = int(rng.choice(n, p=probability, ))
        centroids.append(x[next_index].copy())
        new_dist_sq = ((x - centroids[-1]) ** 2).sum(axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq, )
    return np.stack(centroids, axis=0, )
def fit_kmeans(x, k, seed, max_iter=KMEANS_MAX_ITER, tol=KMEANS_TOL, ):
    centroids = initialize_kmeans_plus_plus(x, k, seed, )
    previous_labels = None
    for iteration in range(1, max_iter + 1, ):
        distance = squared_euclidean_distance(x, centroids, )
        labels = distance.argmin(axis=1)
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
        if shift <= tol or same_labels:
            print(f"K-Means converged at iteration {iteration}.")
            break
        previous_labels = labels.copy()
    final_distance = squared_euclidean_distance(x, centroids, )
    final_labels = final_distance.argmin(axis=1)
    return final_labels, centroids
def remap_clusters_by_size(labels, centroids):
    counts = Counter(int(value) for value in labels.tolist())
    old_ids = sorted(range(NUM_CLIENTS), key=lambda cluster_id: (-counts[cluster_id], cluster_id,), )
    mapping = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    remapped_labels = np.asarray([mapping[int(label)] for label in labels], dtype=np.int64, )
    remapped_centroids = np.stack([centroids[old_id] for old_id in old_ids], axis=0, )
    return remapped_labels, remapped_centroids

def build_pathvqa_split(dataset_dict, split):
    base_dataset = PathVQADataset(dataset_dict=dataset_dict, split=split, transform=IMAGE_TRANSFORM, )
    dataset = ClientAnnotatedDataset(base_dataset)
    print(f"\nCollecting image IDs for {split}...")
    for index in range(len(dataset)):
        sample = dataset.base_dataset[index]
        dataset.image_ids[index] = str(sample["image_id"])
    return dataset
def fit_train_client_partition(train_dataset, partition_encoder, device, ):
    print("\n" + "=" * 100)
    print("FITTING PATHVQA 3-CLIENT VISUAL PARTITION")
    print("=" * 100)
    image_ids, image_matrix = (extract_unique_image_embeddings(train_dataset, partition_encoder, device, ))
    print("Unique train images:", len(image_ids), )
    print("Visual embedding shape:", image_matrix.shape, )
    raw_labels, raw_centroids = fit_kmeans(image_matrix, k=NUM_CLIENTS, seed=42, )
    labels, centroids = remap_clusters_by_size(raw_labels, raw_centroids, )
    image_to_client = {image_id: CLIENT_ORDER[int(label)] for image_id, label in zip(image_ids, labels.tolist(), )}
    return image_to_client, centroids
def assign_split_to_clients(dataset, partition_encoder, device, train_centroids, fixed_train_mapping=None, ):
    if fixed_train_mapping is not None:
        image_to_client = dict(fixed_train_mapping)
    else:
        image_ids, matrix = (extract_unique_image_embeddings(dataset, partition_encoder, device, ))
        distance = squared_euclidean_distance(matrix, train_centroids, )
        nearest = distance.argmin(axis=1)
        image_to_client = {image_id: CLIENT_ORDER[int(cluster_id)] for image_id, cluster_id in
        zip(image_ids, nearest.tolist(), )}
    client_indices = {client: [] for client in CLIENT_ORDER}
    for index, image_id in enumerate(dataset.image_ids):
        if image_id not in image_to_client:
            raise RuntimeError(f"No client assignment for image '{image_id}'.")
        client = image_to_client[image_id]
        dataset.client_labels[index] = client
        client_indices[client].append(index)
    return client_indices, image_to_client
def partition_statistics(split, dataset, client_indices, ):
    print(f"\n{split.upper()} VISUAL CLIENT PARTITION")
    print("-" * 90)
    result = {}
    image_sets = {}
    for client in CLIENT_ORDER:
        indices = client_indices[client]
        unique_images = {dataset.image_ids[index] for index in indices}
        yes_count = sum(int(dataset.labels[index].item() == 1) for index in indices)
        no_count = (len(indices) - yes_count)
        image_sets[client] = unique_images
        result[client] = {"qa_pairs": int(len(indices)), "unique_images": int(len(unique_images)),
            "yes": int(yes_count), "no": int(no_count), }
        print(f"  {client:<9} | "
        f"QA={len(indices):5d} | "
        f"Images={len(unique_images):4d} | "
        f"YES={yes_count:5d} | "
        f"NO={no_count:5d}")
    total_samples = sum(len(client_indices[client]) for client in CLIENT_ORDER)
    if total_samples != len(dataset):
        raise RuntimeError(f"Partition covers {total_samples} samples, "
        f"dataset has {len(dataset)}.")
    for i in range(len(CLIENT_ORDER)):
        for j in range(i + 1, len(CLIENT_ORDER), ):
            overlap = (image_sets[CLIENT_ORDER[i]] & image_sets[CLIENT_ORDER[j]])
            if overlap:
                raise RuntimeError(f"Image leakage between "
                f"{CLIENT_ORDER[i]} and "
                f"{CLIENT_ORDER[j]}.")
    print("  Image-disjoint check: PASSED")
    return result

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    if not local_state_dicts:
        raise RuntimeError("No client updates available for FedAvg.")
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero total samples.")
    global_state = {}
    reference_state = local_state_dicts[0]
    for key in reference_state.keys():
        first_tensor = reference_state[key]
        if not torch.is_floating_point(first_tensor):
            global_state[key] = (first_tensor.clone())
            continue
        averaged = torch.zeros_like(first_tensor)
        for state_dict, n_k in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(n_k) / total_samples)
            averaged += (state_dict[key] * weight)
        global_state[key] = averaged
    return global_state

def train_local_client(global_state, client_dataset, device, client_seed, ):
    set_seed(client_seed)
    local_model = (FederatedVQA().to(device))
    load_federated_state(local_model, global_state, )
    trainable_parameters = [p for p in local_model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    generator = torch.Generator()
    generator.manual_seed(int(client_seed) + 100000)
    loader = DataLoader(client_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, generator=generator, pin_memory=torch.cuda.is_available(), )
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for _ in range(LOCAL_EPOCHS):
        local_model.train()
        local_model.vision_encoder.eval()
        local_model.question_encoder.eval()
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True, )
            questions = batch["question"]
            labels = batch["label"].to(device)
            logits = local_model(images, questions, )
            loss = criterion(logits, labels, )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=5.0, )
            optimizer.step()
            pred = logits.argmax(dim=-1)
            batch_size = labels.size(0)
            total_loss += (float(loss.item()) * batch_size)
            total_correct += int((pred == labels).sum().item())
            total_seen += batch_size
    local_state = get_federated_state(local_model)
    metrics = {"loss": (total_loss / max(total_seen, 1)), "accuracy": (total_correct / max(total_seen, 1)),
        "num_training_examples": int(len(client_dataset)), }
    del local_model
    del optimizer
    del criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return local_state, metrics

@torch.no_grad()
def evaluate(model, dataset, device, ):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=torch.cuda.is_available(), )
    criterion = nn.CrossEntropyLoss()
    model.eval()
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    per_client = {client: {"correct": 0, "count": 0, } for client in CLIENT_ORDER}
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True, )
        questions = batch["question"]
        labels = batch["label"].to(device)
        clients = batch["client"]
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        pred = logits.argmax(dim=-1)
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((pred == labels).sum().item())
        total_samples += batch_size
        for row_index in range(batch_size):
            client = clients[row_index]
            per_client[client]["count"] += 1
            if (pred[row_index].item() == labels[row_index].item()):
                per_client[client]["correct"] += 1
    client_metrics = {}
    for client in CLIENT_ORDER:
        count = per_client[client]["count"]
        correct = per_client[client]["correct"]
        client_metrics[client] = {"num_samples": int(count), "accuracy": float(correct / count if count > 0 else 0.0), }
    return {"loss": (total_loss / max(total_samples, 1)), "accuracy": (total_correct / max(total_samples, 1)),
        "per_client": client_metrics, }

def communication_profile(model):
    state = get_federated_state(model)
    one_update_bytes = sum(int(tensor.numel()) * int(tensor.element_size()) for tensor in state.values())
    per_round_bytes = (one_update_bytes * len(CLIENT_ORDER) * 2)
    return {"one_model_update_bytes": int(one_update_bytes),
        "one_model_update_mib": float(one_update_bytes / (1024.0 ** 2)),
        "per_round_bidirectional_mib": float(per_round_bytes / (1024.0 ** 2)),
        "full_run_bidirectional_mib": float(per_round_bytes * NUM_ROUNDS / (1024.0 ** 2)),
        "note": ("FedAvg communicates VQA-head model updates. "
                 "There is no split-activation communication."), }

def run_one_seed(run_seed, train_dataset, val_dataset, test_dataset, train_client_indices, device, ):
    print("\n" + "#" * 112)
    print(f"PATHVQA FEDAVG VQA | "
    f"VISUAL CLIENTS | "
    f"SEED={run_seed}")
    print("#" * 112)
    set_seed(run_seed)
    seed_dir = (OUTPUT_DIR / f"seed_{run_seed}")
    seed_dir.mkdir(parents=True, exist_ok=True, )
    best_path = (seed_dir / "fedavg_global_best.pth")
    history_path = (seed_dir / "training_history.json")
    global_model = (FederatedVQA().to(device))
    global_state = get_federated_state(global_model)
    communication = communication_profile(global_model)
    client_train_datasets = {}
    for client in CLIENT_ORDER:
        indices = train_client_indices[client]
        if len(indices) == 0:
            raise RuntimeError(f"Client '{client}' has 0 training samples.")
        client_train_datasets[client] = (DatasetSubset(train_dataset, indices, ))
    print("\nTraining client sizes:")
    for client in CLIENT_ORDER:
        print(f"  {client:<9}: "
        f"{len(client_train_datasets[client])}")
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    history = []
    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 100)
        print(f"GLOBAL ROUND "
        f"{round_idx}/"
        f"{NUM_ROUNDS}")
        print("=" * 100)
        local_states = []
        local_counts = []
        client_round_metrics = {}
        for client_index, client_name in enumerate(CLIENT_ORDER):
            local_dataset = (client_train_datasets[client_name])
            client_seed = (int(run_seed) + round_idx * 100 + client_index)
            local_state, local_metrics = (
                train_local_client(global_state=global_state, client_dataset=local_dataset, device=device,
                    client_seed=client_seed, ))
            local_states.append(local_state)
            local_counts.append(len(local_dataset))
            client_round_metrics[client_name] = local_metrics
            print(f"  {client_name:<9} "
            f"N={len(local_dataset):5d} | "
            f"loss={local_metrics['loss']:.5f} | "
            f"acc={local_metrics['accuracy']:.4f}")
        global_state = weighted_fedavg(local_state_dicts=local_states, local_sample_counts=local_counts, )
        load_federated_state(global_model, global_state, )
        val_metrics = evaluate(global_model, val_dataset, device, )
        print(f"\n  Global validation loss : "
        f"{val_metrics['loss']:.5f}")
        print(f"  Global validation acc  : "
        f"{val_metrics['accuracy']:.4f}")
        for client in CLIENT_ORDER:
            print(f"    {client:<9}: "
            f"{val_metrics['per_client'][client]['accuracy']:.4f} "
            f"(N="
            f"{val_metrics['per_client'][client]['num_samples']})")
        history.append(
            {"round": int(round_idx), "client_training": client_round_metrics, "global_validation": val_metrics, })
        improved = (val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        tied_better_loss = (
                abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12 and val_metrics["loss"] < best_val_loss)
        if improved or tied_better_loss:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_idx)
            torch.save({"dataset": "PathVQA", "task": "binary_yes_no", "method": "FedAvg VQA",
                "partition": ("image_level_frozen_vit_kmeans"), "clients": CLIENT_ORDER, "run_seed": int(run_seed),
                "num_rounds": int(NUM_ROUNDS), "local_epochs": int(LOCAL_EPOCHS), "best_round": int(best_round),
                "global_federated_state": global_state, "best_validation": val_metrics,
                "communication": communication, }, str(best_path), )
            print("  >>> Saved new best global FedAvg model")
    checkpoint = torch.load(str(best_path), map_location=device, )
    load_federated_state(global_model, checkpoint["global_federated_state"], )
    final_val = evaluate(global_model, val_dataset, device, )
    final_test = evaluate(global_model, test_dataset, device, )
    with open(history_path, "w", encoding="utf-8", ) as file:
        json.dump(history, file, indent=2, )
    print("\n" + "=" * 95)
    print(f"FINAL PATHVQA FEDAVG | "
    f"SEED={run_seed}")
    print("=" * 95)
    print(f"Best round          : "
    f"{best_round}")
    print(f"Validation accuracy : "
    f"{final_val['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  Val {client:<9}: "
        f"{final_val['per_client'][client]['accuracy']:.4f}")
    print(f"Test accuracy       : "
    f"{final_test['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  Test {client:<9}: "
        f"{final_test['per_client'][client]['accuracy']:.4f}")
    result = {"run_seed": int(run_seed), "best_round": int(best_round), "validation": final_val, "test": final_test,
        "communication": communication, "checkpoint": str(best_path), "history": str(history_path), }
    del global_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values):
    arr = np.asarray(values, dtype=np.float64, )
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return (float(arr.mean()), float(arr.std(ddof=1)),)
def aggregate_runs(all_runs):
    summary = {"dataset": "PathVQA", "task": "binary_yes_no", "method": "FedAvg VQA", "setting": "Federated",
        "partition": ("image_level_frozen_vit_kmeans"), "partition_fit": ("unique_train_images_only"),
        "validation_test_assignment": ("nearest_train_centroid"), "clients": CLIENT_ORDER,
        "num_clients": len(CLIENT_ORDER), "num_rounds": int(NUM_ROUNDS), "local_epochs": int(LOCAL_EPOCHS),
        "run_seeds": [int(x) for x in RUN_SEEDS], "std_definition": ("sample standard deviation across "
                                                                     "10 seeds, ddof=1"),
        "representation_sent": ("model parameters / updates"), "transmitted_visual_tokens": None, "visual_KiB": None,
        "total_split_KiB": None, "model_update_communication": (all_runs[0]["communication"]), "validation": {},
        "test": {}, }
    for split_name in ["validation", "test", ]:
        for metric in ["loss", "accuracy", ]:
            values = [run[split_name][metric] for run in all_runs]
            mean_value, std_value = mean_std(values)
            summary[split_name][metric] = {"mean": mean_value, "std": std_value, "values": values, }
        summary[split_name]["per_client"] = {}
        for client in CLIENT_ORDER:
            values = [run[split_name]["per_client"][client]["accuracy"] for run in all_runs]
            mean_value, std_value = mean_std(values)
            summary[split_name]["per_client"][client] = {"mean": mean_value, "std": std_value, "values": values,
                "num_samples": int(all_runs[0][split_name]["per_client"][client]["num_samples"]), }
    best_rounds = [run["best_round"] for run in all_runs]
    mean_value, std_value = mean_std(best_rounds)
    summary["best_round"] = {"mean": mean_value, "std": std_value, "values": best_rounds, }
    return summary

def save_summary_csv(all_runs, summary):
    fields = ["run_seed", "best_round", "validation_accuracy", "test_accuracy", "val_Client-1_accuracy",
        "val_Client-2_accuracy", "val_Client-3_accuracy", "test_Client-1_accuracy", "test_Client-2_accuracy",
        "test_Client-3_accuracy", "validation_loss", "test_loss", "one_model_update_MiB", "per_round_bidirectional_MiB",
        "full_run_bidirectional_MiB", "checkpoint", ]
    communication = summary["model_update_communication"]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as file:
        writer = csv.DictWriter(file, fieldnames=fields, )
        writer.writeheader()
        for run in all_runs:
            writer.writerow({"run_seed": run["run_seed"], "best_round": run["best_round"],
                "validation_accuracy": (run["validation"]["accuracy"]), "test_accuracy": (run["test"]["accuracy"]),
                "val_Client-1_accuracy": (run["validation"]["per_client"]["Client-1"]["accuracy"]),
                "val_Client-2_accuracy": (run["validation"]["per_client"]["Client-2"]["accuracy"]),
                "val_Client-3_accuracy": (run["validation"]["per_client"]["Client-3"]["accuracy"]),
                "test_Client-1_accuracy": (run["test"]["per_client"]["Client-1"]["accuracy"]),
                "test_Client-2_accuracy": (run["test"]["per_client"]["Client-2"]["accuracy"]),
                "test_Client-3_accuracy": (run["test"]["per_client"]["Client-3"]["accuracy"]),
                "validation_loss": (run["validation"]["loss"]), "test_loss": (run["test"]["loss"]),
                "one_model_update_MiB": (communication["one_model_update_mib"]),
                "per_round_bidirectional_MiB": (communication["per_round_bidirectional_mib"]),
                "full_run_bidirectional_MiB": (communication["full_run_bidirectional_mib"]),
                "checkpoint": run["checkpoint"], })
        writer.writerow({})
        writer.writerow({"run_seed": "MEAN", "best_round": (summary["best_round"]["mean"]),
            "validation_accuracy": (summary["validation"]["accuracy"]["mean"]),
            "test_accuracy": (summary["test"]["accuracy"]["mean"]),
            "val_Client-1_accuracy": (summary["validation"]["per_client"]["Client-1"]["mean"]),
            "val_Client-2_accuracy": (summary["validation"]["per_client"]["Client-2"]["mean"]),
            "val_Client-3_accuracy": (summary["validation"]["per_client"]["Client-3"]["mean"]),
            "test_Client-1_accuracy": (summary["test"]["per_client"]["Client-1"]["mean"]),
            "test_Client-2_accuracy": (summary["test"]["per_client"]["Client-2"]["mean"]),
            "test_Client-3_accuracy": (summary["test"]["per_client"]["Client-3"]["mean"]),
            "validation_loss": (summary["validation"]["loss"]["mean"]), "test_loss": (summary["test"]["loss"]["mean"]),
            "one_model_update_MiB": (communication["one_model_update_mib"]),
            "per_round_bidirectional_MiB": (communication["per_round_bidirectional_mib"]),
            "full_run_bidirectional_MiB": (communication["full_run_bidirectional_mib"]), })
        writer.writerow({"run_seed": "STD", "best_round": (summary["best_round"]["std"]),
            "validation_accuracy": (summary["validation"]["accuracy"]["std"]),
            "test_accuracy": (summary["test"]["accuracy"]["std"]),
            "val_Client-1_accuracy": (summary["validation"]["per_client"]["Client-1"]["std"]),
            "val_Client-2_accuracy": (summary["validation"]["per_client"]["Client-2"]["std"]),
            "val_Client-3_accuracy": (summary["validation"]["per_client"]["Client-3"]["std"]),
            "test_Client-1_accuracy": (summary["test"]["per_client"]["Client-1"]["std"]),
            "test_Client-2_accuracy": (summary["test"]["per_client"]["Client-2"]["std"]),
            "test_Client-3_accuracy": (summary["test"]["per_client"]["Client-3"]["std"]),
            "validation_loss": (summary["validation"]["loss"]["std"]), "test_loss": (summary["test"]["loss"]["std"]), })

def main():
    print("\n" + "=" * 120)
    print("PATHVQA FEDAVG VQA | "
          "3 VISUAL CLIENTS | "
          "10 SEEDS")
    print("=" * 120)
    print("No split point.")
    print("No Z/Z_min transmission.")
    print("No grounding or MCSR.")
    print("Clients:", CLIENT_ORDER, )
    print("Partition: frozen-ViT K-Means "
          "on UNIQUE train images.")
    print("NUM_ROUNDS   :", NUM_ROUNDS, )
    print("LOCAL_EPOCHS :", LOCAL_EPOCHS, )
    print("RUN_SEEDS    :", RUN_SEEDS, )
    print("\nPathVQA basic-VQA settings:")
    print("BATCH_SIZE       :", BATCH_SIZE, )
    print("LEARNING_RATE    :", LEARNING_RATE, )
    print("WEIGHT_DECAY     :", WEIGHT_DECAY, )
    print("SERVER_HIDDEN_DIM:", SERVER_HIDDEN_DIM, )
    print("Loss             : CrossEntropyLoss")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError(f"PATHVQA_ROOT not found:\n"
        f"{PATHVQA_ROOT}")
    print("\nLoading PathVQA DatasetDict...")
    dataset_dict = load_from_disk(str(PATHVQA_ROOT))
    print("Available splits:", list(dataset_dict.keys()), )
    train_dataset = build_pathvqa_split(dataset_dict, "train", )
    val_dataset = build_pathvqa_split(dataset_dict, "validation", )
    test_dataset = build_pathvqa_split(dataset_dict, "test", )
    print("\n" + "=" * 110)
    print("BUILDING PATHVQA VISUAL CLIENT PARTITION")
    print("=" * 110)
    partition_encoder = (FrozenClientPartitionEncoder().to(device))
    partition_encoder.eval()
    (train_image_to_client, train_centroids,) = fit_train_client_partition(train_dataset, partition_encoder, device, )
    (train_client_indices, train_image_to_client,) = assign_split_to_clients(train_dataset, partition_encoder, device,
        train_centroids, fixed_train_mapping=(train_image_to_client), )
    (val_client_indices, val_image_to_client,) = assign_split_to_clients(val_dataset, partition_encoder, device,
        train_centroids, fixed_train_mapping=None, )
    (test_client_indices, test_image_to_client,) = assign_split_to_clients(test_dataset, partition_encoder, device,
        train_centroids, fixed_train_mapping=None, )
    train_stats = partition_statistics("train", train_dataset, train_client_indices, )
    val_stats = partition_statistics("validation", val_dataset, val_client_indices, )
    test_stats = partition_statistics("test", test_dataset, test_client_indices, )
    with open(PARTITION_JSON, "w", encoding="utf-8", ) as file:
        json.dump({"dataset": "PathVQA", "task": "binary_yes_no", "partition": ("image_level_frozen_vit_kmeans"),
            "fit_on": ("unique_train_images_only"), "validation_test_assignment": ("nearest_train_centroid"),
            "clients": CLIENT_ORDER, "counts": {"train": train_stats, "validation": val_stats, "test": test_stats, }, },
            file, indent=2, )
    with open(PARTITION_ASSIGNMENTS_JSON, "w", encoding="utf-8", ) as file:
        json.dump(
            {"train_image_to_client": (train_image_to_client), "validation_image_to_client": (val_image_to_client),
                "test_image_to_client": (test_image_to_client), }, file, indent=2, )
    print("\nPartition saved:")
    print(PARTITION_JSON)
    del partition_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    all_runs = []
    for run_number, run_seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n" + "=" * 120)
        print(f"RUN "
        f"{run_number}/"
        f"{len(RUN_SEEDS)} | "
        f"SEED={run_seed}")
        print("=" * 120)
        result = run_one_seed(run_seed=run_seed, train_dataset=train_dataset, val_dataset=val_dataset,
            test_dataset=test_dataset, train_client_indices=(train_client_indices), device=device, )
        all_runs.append(result)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as file:
            json.dump({"dataset": "PathVQA", "task": "binary_yes_no", "method": "FedAvg VQA",
                "partition": ("image_level_frozen_vit_kmeans"), "completed_runs": len(all_runs),
                "target_num_runs": len(RUN_SEEDS), "runs": all_runs, }, file, indent=2, )
    summary = aggregate_runs(all_runs)
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as file:
        json.dump(summary, file, indent=2, )
    save_summary_csv(all_runs, summary, )
    val_acc_mean = (summary["validation"]["accuracy"]["mean"])
    val_acc_std = (summary["validation"]["accuracy"]["std"])
    test_acc_mean = (summary["test"]["accuracy"]["mean"])
    test_acc_std = (summary["test"]["accuracy"]["std"])
    val_loss_mean = (summary["validation"]["loss"]["mean"])
    val_loss_std = (summary["validation"]["loss"]["std"])
    test_loss_mean = (summary["test"]["loss"]["mean"])
    test_loss_std = (summary["test"]["loss"]["std"])
    print("\n" + "=" * 120)
    print("FINAL PATHVQA FEDAVG VQA | "
          "3 VISUAL CLIENTS | "
          "10 SEEDS")
    print("=" * 120)
    print(f"Validation Accuracy : "
    f"{100.0 * val_acc_mean:.2f} "
    f"+/- "
    f"{100.0 * val_acc_std:.2f}%")
    print(f"Test Accuracy       : "
    f"{100.0 * test_acc_mean:.2f} "
    f"+/- "
    f"{100.0 * test_acc_std:.2f}%")
    print(f"Validation Loss     : "
    f"{val_loss_mean:.5f} "
    f"+/- "
    f"{val_loss_std:.5f}")
    print(f"Test Loss           : "
    f"{test_loss_mean:.5f} "
    f"+/- "
    f"{test_loss_std:.5f}")
    print("\nPer-seed results:")
    for run in all_runs:
        print(f"  Seed "
        f"{run['run_seed']} | "
        f"best round="
        f"{run['best_round']} | "
        f"val="
        f"{100.0 * run['validation']['accuracy']:.2f}% | "
        f"test="
        f"{100.0 * run['test']['accuracy']:.2f}%")
    print("\nPaper-ready values:")
    print(f"  Val. Acc. = "
    f"{100.0 * val_acc_mean:.2f} "
    f"+/- "
    f"{100.0 * val_acc_std:.2f}")
    print(f"  Test Acc. = "
    f"{100.0 * test_acc_mean:.2f} "
    f"+/- "
    f"{100.0 * test_acc_std:.2f}")
    print("\nPer-client test accuracy:")
    for client in CLIENT_ORDER:
        mean_value = (summary["test"]["per_client"][client]["mean"])
        std_value = (summary["test"]["per_client"][client]["std"])
        sample_count = (summary["test"]["per_client"][client]["num_samples"])
        print(f"  {client:<9}: "
        f"{100.0 * mean_value:.2f} "
        f"+/- "
        f"{100.0 * std_value:.2f}% "
        f"(N={sample_count})")
    print("\nSaved:")
    print(" ", ALL_RUNS_JSON, )
    print(" ", SUMMARY_JSON, )
    print(" ", SUMMARY_CSV, )
    print(" ", PARTITION_JSON, )
    print("=" * 120 + "\n")

if __name__ == "__main__":
    main()
