# ============================================================
# 9_splitfed_3client_pathvqa_ce.py
#
# CausalSplit-VQA - PathVQA
# 3-CLIENT VISUAL-CLUSTER SPLITFED BASELINE
#
# CURRENT VERSION
# ---------------
#   - PathVQA binary Yes/No subset
#   - 3 simulated clients constructed from UNIQUE TRAIN images
#     using frozen-ViT visual embeddings + K-Means
#   - All QA pairs from the same image stay in one client
#   - Validation/test images are assigned to the nearest
#     TRAIN-derived centroid
#   - Frozen ViT
#   - Frozen DistilBERT
#   - Frozen grounding module
#   - Frozen latent MCSR
#   - ONLY the server-side VQA model is trained
#   - CE loss only
#   - Weighted FedAvg across 3 clients
#
# TRAINING LOGIC
# --------------
# Each client locally produces:
#
#       image, question
#             |
#             v
#      frozen encoders
#             |
#             v
#          Z_full
#             |
#             v
#       frozen MCSR
#             |
#             v
#       Z_min [K,384]
#
# Local server loss:
#
#       L_server = CrossEntropy(y_hat, y)
#
# FedAvg:
#
#       theta^(t+1)
#         =
#       sum_k N_k / sum_j N_j * theta_k^(t+1)
#
# IMPORTANT
# ---------
# Raw images and Z_full are never aggregated.
# Only local server-model parameters are sent for FedAvg.
#
# The script also creates one deterministic, correctly-predicted
# TEST visualization example per client showing:
#
#   Original image + question | Z_full | Z_min |
#   expected answer | predicted answer
import sys
import json
import copy
import random
import importlib.util
import textwrap
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import (Dataset, DataLoader, )
SCRIPT_DIR = Path(__file__).resolve().parent

if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation.py",
                            SCRIPT_DIR / "4_train_minimal_representation_pathvqa.py", ]
STAGE4_SCRIPT = next((path for path in STAGE4_SCRIPT_CANDIDATES if path.exists()), STAGE4_SCRIPT_CANDIDATES[0], )
MCSR_CHECKPOINT = (PROJECT_ROOT / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth")
OUTPUT_DIR = (PROJECT_ROOT / "step7_splitfed_3client_pathvqa_ce")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )

BEST_GLOBAL_SERVER_PATH = (OUTPUT_DIR / "splitfed_3client_pathvqa_ce_best_global_server.pth")
RESULTS_PATH = (OUTPUT_DIR / "splitfed_3client_pathvqa_ce_results.json")
TEST_PER_SAMPLE_PATH = (OUTPUT_DIR / "splitfed_3client_pathvqa_ce_test_per_sample.json")
PARTITION_PATH = (OUTPUT_DIR / "pathvqa_3client_visual_partition.json")
VISUALIZATION_PATH = (OUTPUT_DIR / "splitfed_random_client_tensor_visualization_pathvqa.png")
VISUALIZATION_METADATA_PATH = (OUTPUT_DIR / "splitfed_random_client_tensor_visualization_pathvqa.json")
VISUALIZATION_TENSORS_PATH = (OUTPUT_DIR / "splitfed_random_client_tensor_visualization_pathvqa_tensors.npz")

SEED = 42
FEATURE_BATCH_SIZE = 8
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
INITIALIZE_GLOBAL_SERVER_FROM_FULL_PROXY = True
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3", ]
NUM_CLIENTS = len(CLIENT_ORDER)
KMEANS_MAX_ITER = 100
KMEANS_TOL = 1e-6
VISUALIZATION_SEED = 200
SAVE_TENSOR_VISUALIZATION = True
VISUALIZATION_DPI = 220

def set_seed(seed, ):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(SEED)

def load_python_module(module_name, file_path, ):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n"
        f"{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_torch_load(path, device, ):
    return torch.load(str(path), map_location=device, )

def build_original_loader(s4, split, ):
    """
    Load the PathVQA binary Yes/No subset using the same
    dataset class and transform as Stage 4.
    """
    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))
    if split not in dataset_dict:
        raise ValueError(f"PathVQA split '{split}' not found. "
        f"Available: {list(dataset_dict.keys())}")
    base_dataset = s4.PathVQADataset(dataset_dict=dataset_dict, split=split, transform=s4.IMAGE_TRANSFORM, )
    indexed_dataset = s4.IndexedDataset(base_dataset)
    loader = DataLoader(indexed_dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, pin_memory=torch.cuda.is_available(), )
    return (indexed_dataset, loader,)

class CachedRepresentationDataset(Dataset):
    """
    Frozen split-point data used during SplitFed rounds.
    Stored for each QA pair:
        Z_min
        question embedding
        label
        one image-level visual embedding for clustering
        image_id
        question
        dataset_index
        source_index
        client label
    """
    def __init__(self, z_min, question_embedding, labels, image_embeddings, image_ids, questions, dataset_indices,
            source_indices, ):
        self.z_min = z_min
        self.question_embedding = question_embedding
        self.labels = labels
        self.image_embeddings = image_embeddings
        self.image_ids = list(image_ids)
        self.questions = list(questions)
        self.dataset_indices = list(dataset_indices)
        self.source_indices = list(source_indices)
        self.client_labels = [None for _ in range(len(self.labels))]
    def __len__(self, ):
        return self.labels.size(0)
    def __getitem__(self, index, ):
        return {"z_min": self.z_min[index],
            "question_embedding": self.question_embedding[index],
            "label": self.labels[index],
            "image_embedding": self.image_embeddings[index],
            "image_id": self.image_ids[index],
            "question": self.questions[index],
            "dataset_index": int(self.dataset_indices[index]),
            "source_index": int(self.source_indices[index]),
            "client": self.client_labels[index], }

class CachedSubsetDataset(Dataset):
    def __init__(self, parent_dataset, indices, ):
        self.parent_dataset = (parent_dataset)
        self.indices = list(indices)
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        return self.parent_dataset[self.indices[index]]

def cached_collate_fn(batch, ):
    return {"z_min": torch.stack([sample["z_min"] for sample in batch]),
        "question_embedding": torch.stack([sample["question_embedding"] for sample in batch]),
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "image_id": [str(sample["image_id"]) for sample in batch],
        "question": [str(sample["question"]) for sample in batch],
        "dataset_index": torch.tensor([int(sample["dataset_index"]) for sample in batch], dtype=torch.long, ),
        "source_index": torch.tensor([int(sample["source_index"]) for sample in batch], dtype=torch.long, ),
        "client": [sample["client"] for sample in batch], }

@torch.no_grad()
def precompute_split_representations(split, s4, feature_model, mcsr, device, ):
    dataset, loader = build_original_loader(s4, split, )
    z_min_all = []
    q_all = []
    labels_all = []
    image_embedding_all = []
    image_ids_all = []
    questions_all = []
    dataset_indices_all = []
    source_indices_all = []
    print(f"\nPrecomputing frozen PathVQA "
    f"Z_min for split '{split}'...")
    feature_model.eval()
    mcsr.eval()
    for batch_index, batch in enumerate(loader, start=1, ):
        images = batch["image"].to(device, non_blocking=True, )
        labels = (batch["label"].long().view(-1))
        questions = batch["question"]
        image_ids = batch["image_id"]
        dataset_indices = batch["dataset_index"]
        source_indices = batch["source_index"]
        z_full, q, _ = feature_model.extract(images, questions, )
        z_min, _ = mcsr(z_full, q, )
        image_embedding = z_full.mean(dim=1)
        image_embedding = F.normalize(image_embedding, p=2, dim=-1, )
        z_min_all.append(z_min.detach().cpu())
        q_all.append(q.detach().cpu())
        labels_all.append(labels.detach().cpu())
        image_embedding_all.append(image_embedding.detach().cpu())
        image_ids_all.extend([str(value) for value in image_ids])
        questions_all.extend([str(value) for value in questions])
        dataset_indices_all.extend([int(value) for value in dataset_indices.detach().cpu().tolist()])
        source_indices_all.extend([int(value) for value in source_indices.detach().cpu().tolist()])
        if batch_index % 25 == 0:
            done = sum(tensor.size(0) for tensor in z_min_all)
            print(f"  {done}/{len(dataset)}")
    cached_dataset = CachedRepresentationDataset(z_min=torch.cat(z_min_all, dim=0, ),
        question_embedding=torch.cat(q_all, dim=0, ),
        labels=torch.cat(labels_all, dim=0, ),
        image_embeddings=torch.cat(image_embedding_all, dim=0, ),
        image_ids=image_ids_all,
        questions=questions_all,
        dataset_indices=dataset_indices_all,
        source_indices=source_indices_all, )
    print(f"{split.upper()} QA pairs      : "
    f"{len(cached_dataset)}")
    print(f"{split.upper()} unique images : "
    f"{len(set(image_ids_all))}")
    return cached_dataset

def unique_image_matrix(dataset, ):
    """
    Average duplicate QA copies to obtain ONE visual embedding
    per unique PathVQA image.
    """
    sums = {}
    counts = {}
    for index in range(len(dataset)):
        image_id = dataset.image_ids[index]
        embedding = dataset.image_embeddings[index].float()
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
        raise RuntimeError(f"Cannot create {k} clients "
        f"from only {n} unique images.")
    first_index = int(rng.integers(0, n, ))
    centroids = [x[first_index].copy()]
    min_distance = ((x - centroids[0]) ** 2).sum(axis=1)
    while len(centroids) < k:
        total = float(min_distance.sum())
        if total <= 0:
            next_index = int(rng.integers(0, n, ))
        else:
            probability = (min_distance / total)
            next_index = int(rng.choice(n, p=probability, ))
        centroids.append(x[next_index].copy())
        new_distance = ((x - centroids[-1]) ** 2).sum(axis=1)
        min_distance = np.minimum(min_distance, new_distance, )
    return np.stack(centroids, axis=0, )

def fit_kmeans(x, k, seed, ):
    centroids = initialize_kmeans_plus_plus(x, k, seed, )
    previous_labels = None
    for iteration in range(1, KMEANS_MAX_ITER + 1, ):
        distances = squared_euclidean_distance(x, centroids, )
        labels = distances.argmin(axis=1)
        # Repair empty clusters.
        for cluster_id in range(k):
            if not np.any(labels == cluster_id):
                assigned_distance = distances[np.arange(x.shape[0]), labels,]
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
        if (shift <= KMEANS_TOL or same_labels):
            print(f"K-Means converged at "
            f"iteration {iteration}.")
            break
        previous_labels = labels.copy()
    distances = squared_euclidean_distance(x, centroids, )
    labels = distances.argmin(axis=1)
    return (labels, centroids,)

def remap_clusters_by_size(labels, centroids, ):
    """
    K-Means cluster IDs are arbitrary.
    Use stable names:
        Client-1 = largest TRAIN image cluster
        Client-2 = second largest
        Client-3 = smallest
    """
    counts = Counter(int(value) for value in labels.tolist())
    old_ids = sorted(range(NUM_CLIENTS), key=lambda cluster_id: (-counts[cluster_id], cluster_id,), )
    mapping = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    remapped_labels = np.asarray([mapping[int(label)] for label in labels], dtype=np.int64, )
    remapped_centroids = np.stack([centroids[old_id] for old_id in old_ids], axis=0, )
    return (remapped_labels, remapped_centroids,)

def fit_train_client_partition(train_dataset, ):
    print("\n" + "=" * 100)
    print("FITTING PATHVQA 3-CLIENT VISUAL PARTITION")
    print("=" * 100)
    image_ids, matrix = unique_image_matrix(train_dataset)
    print("Unique train images:", len(image_ids), )
    print("Visual embedding shape:", matrix.shape, )
    labels, centroids = fit_kmeans(matrix, k=NUM_CLIENTS, seed=SEED, )
    labels, centroids = remap_clusters_by_size(labels, centroids, )
    image_to_client = {image_id: CLIENT_ORDER[int(label)] for image_id, label in zip(image_ids, labels.tolist(), )}
    return (image_to_client, centroids,)

def assign_dataset_to_clients(dataset, train_centroids, fixed_train_mapping=None, ):
    if fixed_train_mapping is not None:
        image_to_client = dict(fixed_train_mapping)
    else:
        image_ids, matrix = unique_image_matrix(dataset)
        distances = squared_euclidean_distance(matrix, train_centroids, )
        nearest = distances.argmin(axis=1)
        image_to_client = {image_id: CLIENT_ORDER[int(cluster_id)] for image_id, cluster_id in
        zip(image_ids, nearest.tolist(), )}
    client_indices = {client: [] for client in CLIENT_ORDER}
    for index, image_id in enumerate(dataset.image_ids):
        if image_id not in image_to_client:
            raise RuntimeError(f"No client assignment for image "
            f"'{image_id}'.")
        client = image_to_client[image_id]
        dataset.client_labels[index] = client
        client_indices[client].append(index)
    return (client_indices, image_to_client,)

def print_client_partition(split_name, dataset, client_indices, ):
    print(f"\n{split_name.upper()} "
    f"VISUAL CLIENT PARTITION")
    print("-" * 90)
    image_sets = {}
    for client in CLIENT_ORDER:
        indices = client_indices[client]
        unique_images = {dataset.image_ids[index] for index in indices}
        yes_count = sum(int(dataset.labels[index].item() == 1) for index in indices)
        no_count = (len(indices) - yes_count)
        image_sets[client] = unique_images
        print(f"  {client:<9} | "
        f"QA={len(indices):5d} | "
        f"Images={len(unique_images):4d} | "
        f"YES={yes_count:5d} | "
        f"NO={no_count:5d}")
    for i in range(len(CLIENT_ORDER)):
        for j in range(i + 1, len(CLIENT_ORDER), ):
            overlap = (image_sets[CLIENT_ORDER[i]] & image_sets[CLIENT_ORDER[j]])
            if overlap:
                raise RuntimeError(f"Image leakage between "
                f"{CLIENT_ORDER[i]} and "
                f"{CLIENT_ORDER[j]}.")
    print("  Image-disjoint check: PASSED")

def build_server(s4, visual_dim, question_dim, device, ):
    """
    Use the same PathVQA QuestionConditionedProxy architecture
    as the centralized/server experiments.
    """
    return (s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES, ).to(device))

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    if len(local_state_dicts) == 0:
        raise RuntimeError("No client updates available for FedAvg.")
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero total samples.")
    global_state = {}
    reference_state = local_state_dicts[0]
    for key in reference_state.keys():
        first_tensor = reference_state[key]
        if not torch.is_floating_point(first_tensor):
            global_state[key] = first_tensor.clone()
            continue
        averaged = torch.zeros_like(first_tensor)
        for state_dict, sample_count in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(sample_count) / total_samples)
            averaged += (state_dict[key] * weight)
        global_state[key] = averaged
    return global_state

def train_local_server(global_server, client_dataset, s4, visual_dim, question_dim, device, client_seed, ):
    """
    Start from the current global server, train locally using CE,
    and return the local state + metrics.
    """
    set_seed(client_seed)
    local_server = build_server(s4, visual_dim, question_dim, device, )
    local_server.load_state_dict(copy.deepcopy(global_server.state_dict()), strict=True, )
    optimizer = torch.optim.AdamW(local_server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator()
    generator.manual_seed(client_seed + 100000)
    loader = DataLoader(client_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, generator=generator,
        num_workers=NUM_WORKERS, collate_fn=cached_collate_fn, )
    local_server.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for _ in range(LOCAL_EPOCHS):
        for batch in loader:
            z_min = batch["z_min"].to(device)
            q = batch["question_embedding"].to(device)
            labels = batch["label"].to(device)
            logits = local_server(z_min, q, )
            loss = criterion(logits, labels, )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_server.parameters(), max_norm=5.0, )
            optimizer.step()
            prediction = logits.argmax(dim=-1)
            batch_size = labels.size(0)
            total_loss += (float(loss.item()) * batch_size)
            total_correct += int((prediction == labels).sum().item())
            total_samples += (batch_size)
    state_dict_cpu = {key: value.detach().cpu().clone() for key, value in local_server.state_dict().items()}
    metrics = {"loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "num_training_examples": len(client_dataset), }
    del local_server
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (state_dict_cpu, metrics,)

@torch.no_grad()
def evaluate_server(server, dataset, device, save_per_sample=False, ):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate_fn, )
    criterion = nn.CrossEntropyLoss()
    server.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    true_probability_sum = 0.0
    per_client = {client: {"correct": 0,
        "count": 0, } for client in CLIENT_ORDER}
    per_sample = []
    for batch in loader:
        z_min = batch["z_min"].to(device)
        q = batch["question_embedding"].to(device)
        labels = batch["label"].to(device)
        clients = batch["client"]
        logits = server(z_min, q, )
        loss = criterion(logits, labels, )
        probabilities = F.softmax(logits, dim=-1, )
        prediction = logits.argmax(dim=-1)
        rows = torch.arange(labels.size(0), device=device, )
        true_probability = probabilities[rows, labels,]
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((prediction == labels).sum().item())
        true_probability_sum += float(true_probability.sum().item())
        total_samples += (batch_size)
        for row_index in range(batch_size):
            client = clients[row_index]
            per_client[client]["count"] += 1
            correct = (prediction[row_index].item() == labels[row_index].item())
            if correct:
                per_client[client]["correct"] += 1
            if save_per_sample:
                per_sample.append({"dataset_index": int(batch["dataset_index"][row_index].item()),
                    "source_index": int(batch["source_index"][row_index].item()),
                    "image_id": str(batch["image_id"][row_index]),
                    "question": str(batch["question"][row_index]),
                    "client": str(client),
                    "true_label": int(labels[row_index].item()),
                    "prediction": int(prediction[row_index].item()),
                    "correct": bool(correct),
                    "true_class_probability": float(true_probability[row_index].item()), })
    client_metrics = {}
    for client in CLIENT_ORDER:
        count = per_client[client]["count"]
        correct = per_client[client]["correct"]
        client_metrics[client] = {"num_samples": int(count),
            "accuracy": float(correct / count if count > 0 else 0.0), }
    metrics = {"loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "true_class_probability": true_probability_sum / total_samples,
        "per_client": client_metrics, }
    return (metrics, per_sample,)

def image_tensor_for_display(image_tensor, ):
    """
    Reverse ImageNet normalization used by PathVQA Stage 4.
    """
    image = (image_tensor.detach().cpu().float())
    mean = torch.tensor([0.485, 0.456, 0.406, ]).view(3, 1, 1, )
    std = torch.tensor([0.229, 0.224, 0.225, ]).view(3, 1, 1, )
    image = (image * std + mean).clamp(0, 1, )
    return (image.permute(1, 2, 0, ).numpy())

def style_table_axis(axis, ):
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)

def answer_text_from_label(label, ):
    if int(label) == 1:
        return "Yes"
    return "No"

@torch.no_grad()
def find_correct_test_candidates_by_client(global_server, test_dataset, test_client_indices, device, ):
    global_server.eval()
    correct_candidates = {client: [] for client in CLIENT_ORDER}
    for client in CLIENT_ORDER:
        for cached_index in test_client_indices[client]:
            sample = test_dataset[cached_index]
            z_min = (sample["z_min"].unsqueeze(0).to(device))
            q = (sample["question_embedding"].unsqueeze(0).to(device))
            true_label = int(sample["label"].item())
            logits = global_server(z_min, q, )
            predicted_label = int(logits.argmax(dim=-1)[0].item())
            if predicted_label == true_label:
                correct_candidates[client].append(int(cached_index))
    print("\nCorrect TEST samples available "
          "for visualization:")
    for client in CLIENT_ORDER:
        print(f"  {client:<9}: "
        f"{len(correct_candidates[client])}")
        if len(correct_candidates[client]) == 0:
            raise RuntimeError(f"No correctly predicted TEST "
            f"sample was found for {client}.")
    return correct_candidates

def get_pathvqa_raw_sample(s4, split, source_index, ):
    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))
    raw_sample = dataset_dict[split][int(source_index)]
    return raw_sample

@torch.no_grad()
def create_random_client_tensor_visualization(s4, feature_model, mcsr, global_server, test_dataset, test_client_indices,
        device, ):
    """
    Select one deterministic correctly-predicted TEST sample
    per PathVQA client and visualize:
        C1/C2/C3
        original image + question
        Z_full
        Z_min
        expected answer
        predicted answer
    """
    rng = random.Random(VISUALIZATION_SEED)
    correct_candidates = (find_correct_test_candidates_by_client(global_server=global_server, test_dataset=test_dataset,
        test_client_indices=test_client_indices, device=device, ))
    selected_cached_indices = {}
    for client in CLIENT_ORDER:
        selected_cached_indices[client] = rng.choice(correct_candidates[client])
    feature_model.eval()
    mcsr.eval()
    global_server.eval()
    visualization_rows = []
    tensor_archive = {}
    for client_number, client in enumerate(CLIENT_ORDER, start=1, ):
        cached_index = selected_cached_indices[client]
        cached_sample = test_dataset[cached_index]
        source_index = int(cached_sample["source_index"])
        question = str(cached_sample["question"])
        true_label = int(cached_sample["label"].item())
        raw_sample = get_pathvqa_raw_sample(s4, "test", source_index, )
        original_pil = (raw_sample["image"].convert("RGB"))
        original_size = (int(original_pil.width), int(original_pil.height),)
        display_image = np.asarray(original_pil)
        transformed_image = s4.IMAGE_TRANSFORM(original_pil)
        image_for_model = (transformed_image.unsqueeze(0).to(device))
        z_full, q, grounding = feature_model.extract(image_for_model, [question], )
        z_min, latent_attention = mcsr(z_full, q, )
        logits = global_server(z_min, q, )
        probabilities = F.softmax(logits, dim=-1, )
        predicted_label = int(logits.argmax(dim=-1)[0].item())
        predicted_probability = float(probabilities[0, predicted_label,].item())
        if predicted_label != true_label:
            raise RuntimeError(f"Selected sample for {client} "
            f"is no longer correctly predicted.")
        expected_answer = answer_text_from_label(true_label)
        predicted_answer = answer_text_from_label(predicted_label)
        row = {"client": client,
            "client_id": f"C{client_number}",
            "cached_index": int(cached_index),
            "dataset_index": int(cached_sample["dataset_index"]),
            "source_index": source_index,
            "image_id": str(cached_sample["image_id"]),
            "original_image_size": [int(original_size[0]),
                int(original_size[1]), ],
            "question": question,
            "true_label": true_label,
            "expected_answer": expected_answer,
            "predicted_label": predicted_label,
            "predicted_answer": predicted_answer,
            "predicted_probability": predicted_probability,
            "correct": True,
            "z_shape": [int(value) for value in z_full[0].shape],
            "z_min_shape": [int(value) for value in z_min[0].shape], }
        visualization_rows.append({**row,
            "display_image": display_image,
            "z_full": z_full[0].detach().cpu().float().numpy(),
            "z_min": z_min[0].detach().cpu().float().numpy(), })
        tensor_archive[f"{row['client_id']}_Z"] = (z_full[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_Z_min"] = (z_min[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_grounding"] = (grounding[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_latent_attention"] = (latent_attention[0].detach().cpu().float().numpy())
    figure = plt.figure(figsize=(19, 14,))
    grid = figure.add_gridspec(nrows=6, ncols=4,
        width_ratios=[0.28, 1.65, 1.65, 1.55, ],
        height_ratios=[1.0, 0.10, 1.0, 0.10, 1.0, 0.10, ],
        hspace=0.50,
        wspace=0.01, )
    for client_index, row in enumerate(visualization_rows):
        row_top = (2 * client_index)
        row_bottom = (row_top + 1)
        # Client ID
        axis_client = figure.add_subplot(grid[row_top:
                                              row_bottom + 1, 0, ])
        axis_client.set_xticks([])
        axis_client.set_yticks([])
        axis_client.text(0.5, 0.55, row["client_id"], ha="center", va="center", fontsize=16, fontweight="bold",
            transform=axis_client.transAxes, )
        axis_client.text(0.5, 0.45, f"({row['client']})", ha="center", va="center", fontsize=10,
            transform=axis_client.transAxes, )
        style_table_axis(axis_client)
        # Original image + question
        image_grid = (grid[row_top:
                           row_bottom + 1, 1, ].subgridspec(nrows=2, ncols=1,
            height_ratios=[0.24, 1.76, ],
            hspace=0.12, ))
        axis_question = figure.add_subplot(image_grid[0, 0,])
        axis_question.axis("off")
        wrapped_question = textwrap.fill(row["question"], width=40, )
        original_width = row["original_image_size"][0]
        original_height = row["original_image_size"][1]
        axis_question.text(0.5, 0.50, "Original image and the question\n" + wrapped_question + "\n" + f"Original size: "
        f"{original_width}×{original_height}", ha="center", va="center", fontsize=9,
            transform=axis_question.transAxes, )
        axis_image = figure.add_subplot(image_grid[1, 0,])
        axis_image.set_xticks([])
        axis_image.set_yticks([])
        axis_image.imshow(row["display_image"], aspect="equal", )
        axis_image.margins(0)
        style_table_axis(axis_image)
        # Z_full
        axis_z = figure.add_subplot(grid[row_top, 2,])
        axis_z.imshow(row["z_full"], aspect="auto", )
        axis_z.set_title(f"Z   "
        f"{tuple(row['z_shape'])}", fontsize=11, fontweight="bold", pad=8, )
        axis_z.set_xlabel("Feature dimension", fontsize=8, )
        axis_z.set_ylabel("Visual token", fontsize=8, )
        axis_z.tick_params(labelsize=7)
        style_table_axis(axis_z)
        # Z_min
        axis_zmin = figure.add_subplot(grid[row_bottom, 2,])
        axis_zmin.imshow(row["z_min"], aspect="auto", )
        axis_zmin.set_title(f"Z min   "
        f"{tuple(row['z_min_shape'])}", fontsize=11, fontweight="bold", pad=8, )
        axis_zmin.set_xlabel("Feature dimension", fontsize=8, )
        axis_zmin.set_ylabel("Latent token", fontsize=8, )
        axis_zmin.tick_params(labelsize=7)
        style_table_axis(axis_zmin)
        # Expected answer
        axis_expected = figure.add_subplot(grid[row_top, 3,])
        axis_expected.axis("off")
        axis_expected.text(0.5, 0.5, f"Expected answer - "
        f"{row['expected_answer']}", ha="center", va="center", fontsize=13, fontweight="bold",
            transform=axis_expected.transAxes, )
        # Prediction
        axis_predicted = figure.add_subplot(grid[row_bottom, 3,])
        axis_predicted.axis("off")
        axis_predicted.text(0.5, 0.5, f"Predicted Answer - "
        f"{row['predicted_answer']} "
        f"(Confidence: "
        f"{row['predicted_probability']:.3f})", ha="center", va="center", fontsize=11, fontweight="bold",
            transform=axis_predicted.transAxes, )
    figure.savefig(VISUALIZATION_PATH, dpi=VISUALIZATION_DPI, bbox_inches="tight", pad_inches=0.25, )
    plt.close(figure)
    np.savez_compressed(VISUALIZATION_TENSORS_PATH, **tensor_archive, )
    metadata_to_save = []
    for row in visualization_rows:
        metadata_to_save.append(
            {key: value for key, value in row.items() if key not in {"display_image", "z_full", "z_min", }})
    with open(VISUALIZATION_METADATA_PATH, "w", encoding="utf-8", ) as file:
        json.dump(metadata_to_save, file, indent=2, )
    print("\n" + "=" * 80)
    print("CORRECT-ONLY PATHVQA "
          "CAUSALSPLIT-VQA VISUALIZATION")
    print("=" * 80)
    for row in metadata_to_save:
        print(f"\n"
        f"{row['client_id']} "
        f"({row['client']})")
        print(f"  Question   : "
        f"{row['question']}")
        print(f"  Expected   : "
        f"{row['expected_answer']}")
        print(f"  Predicted  : "
        f"{row['predicted_answer']}")
        print(f"  Confidence : "
        f"{row['predicted_probability']:.4f}")
        print(f"  Z          : "
        f"{tuple(row['z_shape'])}")
        print(f"  Z_min      : "
        f"{tuple(row['z_min_shape'])}")
        print(f"  Image size : "
        f"{row['original_image_size'][0]}"
        f"×"
        f"{row['original_image_size'][1]}")
    print("\nVisualization saved:")
    print(VISUALIZATION_PATH)
    print("\nMetadata saved:")
    print(VISUALIZATION_METADATA_PATH)
    print("\nRaw tensors saved:")
    print(VISUALIZATION_TENSORS_PATH)
    return metadata_to_save

def main():
    print("\n" + "=" * 112)
    print("CAUSALSPLIT-VQA - PATHVQA "
          "3-CLIENT SPLITFED")
    print("VISUAL-CLUSTER PARTITION | "
          "CE ONLY")
    print("FROZEN ENCODERS + FROZEN MCSR + "
          "FEDERATED SERVER TRAINING")
    print("=" * 112)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("Stage-4 latent script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find the PathVQA "
                                "latent-MCSR Stage-4 script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")
    s4 = load_python_module("causalsplit_stage4_pathvqa_splitfed", STAGE4_SCRIPT, )
    print("PathVQA root:", s4.PATHVQA_ROOT, )
    mcsr_checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if (mcsr_checkpoint.get("architecture", None, ) != "latent_mcsr"):
        raise RuntimeError("This script requires a "
                           "PathVQA latent-MCSR checkpoint.")
    num_latents = int(mcsr_checkpoint["num_latents"])
    config = mcsr_checkpoint.get("model_config", {}, )
    visual_dim_checkpoint = int(config.get("visual_dim", 384, ))
    question_dim_checkpoint = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(config.get("dropout", DROPOUT, ))
    print("\nLatent budget K:", num_latents, )
    print("Expected Z_min:", f"[B, {num_latents}, "
    f"{visual_dim_checkpoint}]", )
    print("\nLoading frozen ViT + DistilBERT "
          "+ grounder...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for parameter in feature_model.parameters():
        parameter.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_checkpoint:
        raise RuntimeError(f"Visual dim mismatch: "
        f"{visual_dim} vs "
        f"{visual_dim_checkpoint}")
    if question_dim != question_dim_checkpoint:
        raise RuntimeError(f"Question dim mismatch: "
        f"{question_dim} vs "
        f"{question_dim_checkpoint}")
    print("\nLoading frozen latent MCSR...")
    mcsr = (
        s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=num_latents,
            num_heads=num_heads, dropout=dropout, ).to(device))
    mcsr.load_state_dict(mcsr_checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for parameter in mcsr.parameters():
        parameter.requires_grad = False
    print("\n" + "=" * 112)
    print("PRECOMPUTING FROZEN PATHVQA "
          "CLIENT REPRESENTATIONS")
    print("=" * 112)
    train_dataset = precompute_split_representations(split="train", s4=s4, feature_model=feature_model, mcsr=mcsr,
        device=device, )
    validation_dataset = precompute_split_representations(split="validation", s4=s4, feature_model=feature_model,
        mcsr=mcsr, device=device, )
    test_dataset = precompute_split_representations(split="test", s4=s4, feature_model=feature_model, mcsr=mcsr,
        device=device, )
    (train_image_to_client, train_centroids,) = fit_train_client_partition(train_dataset)
    (train_client_indices, train_image_to_client,) = assign_dataset_to_clients(train_dataset, train_centroids,
        fixed_train_mapping=train_image_to_client, )
    (validation_client_indices, validation_image_to_client,) = assign_dataset_to_clients(validation_dataset,
        train_centroids, fixed_train_mapping=None, )
    (test_client_indices, test_image_to_client,) = assign_dataset_to_clients(test_dataset, train_centroids,
        fixed_train_mapping=None, )
    print_client_partition("train", train_dataset, train_client_indices, )
    print_client_partition("validation", validation_dataset, validation_client_indices, )
    print_client_partition("test", test_dataset, test_client_indices, )
    with open(PARTITION_PATH, "w", encoding="utf-8", ) as file:
        json.dump({"dataset": "PathVQA",
            "task": "binary_yes_no",
            "partition_method": "image_level_frozen_vit_kmeans",
            "fit_on": "unique_train_images_only",
            "validation_test_assignment": "nearest_train_centroid",
            "same_image_kept_within_one_client": True,
            "clients": CLIENT_ORDER,
            "train_image_to_client": train_image_to_client,
            "validation_image_to_client": validation_image_to_client,
            "test_image_to_client": test_image_to_client, }, file, indent=2, )
    print("\nPartition saved:")
    print(PARTITION_PATH)
    client_train_datasets = {}
    for client in CLIENT_ORDER:
        indices = train_client_indices[client]
        if len(indices) == 0:
            raise RuntimeError(f"Client '{client}' has "
            f"0 training samples.")
        client_train_datasets[client] = CachedSubsetDataset(train_dataset, indices, )
    print("\nBuilding global PathVQA server VQA...")
    global_server = build_server(s4, visual_dim, question_dim, device, )
    if INITIALIZE_GLOBAL_SERVER_FROM_FULL_PROXY:
        print("Initializing global server from "
              "PathVQA full-Z proxy weights...")
        s4.load_proxy_checkpoint(global_server, s4.PROXY_CHECKPOINT, device, )
    else:
        print("Global server initialized randomly.")
    initial_validation, _ = evaluate_server(global_server, validation_dataset, device, save_per_sample=False, )
    print("\nInitial global validation accuracy:", f"{initial_validation['accuracy']:.4f}", )
    print("Initial validation by client:")
    for client in CLIENT_ORDER:
        print(f"  {client:<9}: "
        f"{initial_validation['per_client'][client]['accuracy']:.4f} "
        f"(N="
        f"{initial_validation['per_client'][client]['num_samples']})")
    print("\n" + "=" * 112)
    print("STARTING PATHVQA "
          "3-CLIENT SPLITFED CE TRAINING")
    print("=" * 112)
    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_round = -1
    rounds_without_improvement = 0
    history = []
    for round_index in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "-" * 112)
        print(f"ROUND "
        f"{round_index:03d}/"
        f"{NUM_ROUNDS}")
        print("-" * 112)
        local_states = []
        local_counts = []
        client_round_metrics = {}
        for client_index, client_name in enumerate(CLIENT_ORDER):
            local_dataset = client_train_datasets[client_name]
            (local_state, local_metrics,) = train_local_server(global_server=global_server,
                client_dataset=local_dataset, s4=s4, visual_dim=visual_dim, question_dim=question_dim, device=device,
                client_seed=(SEED + round_index * 100 + client_index), )
            local_states.append(local_state)
            local_counts.append(len(local_dataset))
            client_round_metrics[client_name] = local_metrics
            print(f"  {client_name:<9} "
            f"N={len(local_dataset):5d} | "
            f"loss="
            f"{local_metrics['loss']:.5f} | "
            f"acc="
            f"{local_metrics['accuracy']:.4f}")
        # Weighted FedAvg.
        aggregated_state_cpu = weighted_fedavg(local_state_dicts=local_states, local_sample_counts=local_counts, )
        aggregated_state_device = {key: value.to(device) for key, value in aggregated_state_cpu.items()}
        global_server.load_state_dict(aggregated_state_device, strict=True, )
        # Validation.
        validation_metrics, _ = evaluate_server(global_server, validation_dataset, device, save_per_sample=False, )
        print(f"\n  Global validation loss : "
        f"{validation_metrics['loss']:.5f}")
        print(f"  Global validation acc  : "
        f"{validation_metrics['accuracy']:.4f}")
        for client in CLIENT_ORDER:
            print(f"    {client:<9}: "
            f"{validation_metrics['per_client'][client]['accuracy']:.4f} "
            f"(N="
            f"{validation_metrics['per_client'][client]['num_samples']})")
        history.append({"round": int(round_index),
            "client_training": client_round_metrics,
            "global_validation": validation_metrics, })
        improved = False
        if (validation_metrics["accuracy"] > best_validation_accuracy + 1e-8):
            improved = True
        elif (abs(validation_metrics["accuracy"] - best_validation_accuracy) <= 1e-8 and validation_metrics[
            "loss"] < best_validation_loss):
            improved = True
        if improved:
            best_validation_accuracy = float(validation_metrics["accuracy"])
            best_validation_loss = float(validation_metrics["loss"])
            best_round = int(round_index)
            rounds_without_improvement = 0
            torch.save({"architecture": "pathvqa_3client_splitfed_server_ce",
                "dataset": "PathVQA",
                "task": "binary_yes_no",
                "best_round": int(best_round),
                "client_partition": {"method": "image_level_frozen_vit_kmeans",
                    "fit_on": "unique_train_images_only",
                    "clients": CLIENT_ORDER, },
                "num_latents": int(num_latents),
                "global_server_state_dict": global_server.state_dict(),
                "server_config": {"visual_dim": int(visual_dim),
                    "question_dim": int(question_dim),
                    "hidden_dim": int(SERVER_HIDDEN_DIM),
                    "num_classes": int(s4.NUM_CLASSES), },
                "training_config": {"loss": "cross_entropy_only",
                    "local_epochs": int(LOCAL_EPOCHS),
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "aggregation": "weighted_fedavg",
                    "client_side_frozen": True,
                    "mcsr_frozen": True, },
                "best_validation": validation_metrics, }, str(BEST_GLOBAL_SERVER_PATH), )
            print("  >>> Saved new best global "
                  "PathVQA SplitFed server")
        else:
            rounds_without_improvement += 1
        if (rounds_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print(f"No validation improvement for "
            f"{EARLY_STOPPING_PATIENCE} rounds.")
            break
    print("\nLoading best global "
          "PathVQA SplitFed server...")
    best_checkpoint = safe_torch_load(BEST_GLOBAL_SERVER_PATH, device, )
    global_server.load_state_dict(best_checkpoint["global_server_state_dict"], strict=True, )
    global_server.eval()
    final_validation, _ = evaluate_server(global_server, validation_dataset, device, save_per_sample=False, )
    final_test, test_per_sample = evaluate_server(global_server, test_dataset, device, save_per_sample=True, )
    visualization_metadata = None
    if SAVE_TENSOR_VISUALIZATION:
        visualization_metadata = (
            create_random_client_tensor_visualization(s4=s4, feature_model=feature_model, mcsr=mcsr,
                global_server=global_server, test_dataset=test_dataset, test_client_indices=test_client_indices,
                device=device, ))
    train_partition_counts = {client: int(len(train_client_indices[client])) for client in CLIENT_ORDER}
    validation_partition_counts = {client: int(len(validation_client_indices[client])) for client in CLIENT_ORDER}
    test_partition_counts = {client: int(len(test_client_indices[client])) for client in CLIENT_ORDER}
    results = {"experiment": "splitfed_3client_pathvqa_ce",
        "dataset": "PathVQA",
        "task": "binary_yes_no",
        "num_clients": 3,
        "clients": CLIENT_ORDER,
        "partition": "image_level_frozen_vit_kmeans",
        "partition_fit": "unique_train_images_only",
        "validation_test_assignment": "nearest_train_centroid",
        "client_side_frozen": True,
        "mcsr_frozen": True,
        "server_federated": True,
        "loss": "cross_entropy_only",
        "aggregation": "weighted_fedavg",
        "num_latents": int(num_latents),
        "z_min_shape": ["B", int(num_latents), int(visual_dim), ],
        "nominal_token_count_reduction_percentage": float(100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS)),
        "partition_counts": {"train": train_partition_counts,
            "validation": validation_partition_counts,
            "test": test_partition_counts, },
        "initial_validation": initial_validation,
        "best_round": int(best_round),
        "final_validation": final_validation,
        "final_test": final_test,
        "history": history,
        "best_global_server_path": str(BEST_GLOBAL_SERVER_PATH),
        "partition_path": str(PARTITION_PATH),
        "visualization": {"enabled": bool(SAVE_TENSOR_VISUALIZATION),
            "figure_path": str(VISUALIZATION_PATH),
            "metadata_path": str(VISUALIZATION_METADATA_PATH),
            "tensor_archive_path": str(VISUALIZATION_TENSORS_PATH),
            "selected_samples": visualization_metadata, }, }
    with open(RESULTS_PATH, "w", encoding="utf-8", ) as file:
        json.dump(results, file, indent=2, )
    with open(TEST_PER_SAMPLE_PATH, "w", encoding="utf-8", ) as file:
        json.dump(test_per_sample, file, indent=2, )
    print("\n" + "=" * 112)
    print("FINAL PATHVQA 3-CLIENT "
          "SPLITFED CE RESULTS")
    print("=" * 112)
    print(f"\nBest round                  : "
    f"{best_round}")
    print(f"Latent budget K             : "
    f"{num_latents}")
    print(f"Z_min                       : "
    f"[B, {num_latents}, "
    f"{visual_dim}]")
    print(f"Nominal token reduction     : "
    f"{results['nominal_token_count_reduction_percentage']:.2f}%")
    print("\nTraining partition:")
    for client in CLIENT_ORDER:
        print(f"  {client:<9}: "
        f"{train_partition_counts[client]}")
    print("\nValidation:")
    print(f"  Overall accuracy          : "
    f"{final_validation['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  {client:<9} accuracy     : "
        f"{final_validation['per_client'][client]['accuracy']:.4f} "
        f"(N="
        f"{final_validation['per_client'][client]['num_samples']})")
    print("\nTest:")
    print(f"  Overall accuracy          : "
    f"{final_test['accuracy']:.4f}")
    print(f"  True-class probability    : "
    f"{final_test['true_class_probability']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  {client:<9} accuracy     : "
        f"{final_test['per_client'][client]['accuracy']:.4f} "
        f"(N="
        f"{final_test['per_client'][client]['num_samples']})")
    print("\nBest global server saved:")
    print(BEST_GLOBAL_SERVER_PATH)
    print("\nResults saved:")
    print(RESULTS_PATH)
    print("\nTest per-sample results:")
    print(TEST_PER_SAMPLE_PATH)
    print("\nClient partition:")
    print(PARTITION_PATH)
    if SAVE_TENSOR_VISUALIZATION:
        print("\nRandom client visualization:")
        print(VISUALIZATION_PATH)
    print("\nInterpretation:")
    print("  Compare this PathVQA SplitFed CE-only "
          "test accuracy against centralized CE-only "
          "test accuracy.")
    print("  All QA pairs from a single image stay "
          "inside the same visual-cluster client.")
    print("  Validation/test assignments use only "
          "TRAIN-derived cluster centroids.")
    print("=" * 112 + "\n")

if __name__ == "__main__":
    main()
