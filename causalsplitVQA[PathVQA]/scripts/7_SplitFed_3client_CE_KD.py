# ============================================================
# 7_splitfed_3client_pathvqa_ce_kd.py
#
# CausalSplit-VQA - PathVQA
# 3-client SplitFed with CE + KD
#
# Client construction:
#   - Use UNIQUE PathVQA training images.
#   - Extract one frozen-ViT image embedding per image.
#   - K-means (K=3) on TRAIN images only.
#   - Keep all QA pairs from the same image in the same client.
#   - Validation/test images are assigned to the nearest TRAIN centroid.
#
# Training:
#   - Frozen ViT
#   - Frozen DistilBERT
#   - Frozen grounding module
#   - Frozen latent MCSR
#   - Frozen Full-Z PathVQA proxy used as KD teacher
#   - Train only each client's server-side VQA model
#   - Local loss = CE + lambda_KD * KD
#   - Weighted FedAvg across the three client servers
#
# Teacher:
#   Z_full + q -> frozen PathVQA full-Z proxy -> teacher logits
#
# Student:
#   Z_min + q -> local SplitFed server -> student logits
#
# KD loss:
#   T^2 * KL(
#       softmax(teacher / T)
#       ||
#       softmax(student / T)
#   )
# IMPORTANT:
#   The same image is never split between clients.
# ============================================================
import sys
import json
import copy
import random
import importlib.util
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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
                     SCRIPT_DIR / "4_train_minimal_representation_pathvqa.py", ]
STAGE4_SCRIPT = next((path for path in STAGE4_CANDIDATES if path.exists()), STAGE4_CANDIDATES[0], )
MCSR_CHECKPOINT = (PROJECT_ROOT / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth")
OUTPUT_DIR = PROJECT_ROOT / "step7_splitfed_3client_pathvqa_ce_kd"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_GLOBAL_SERVER_PATH = (OUTPUT_DIR / "splitfed_3client_pathvqa_ce_kd_best_global_server.pth")
RESULTS_PATH = (OUTPUT_DIR / "splitfed_3client_pathvqa_ce_kd_results.json")
TEST_PER_SAMPLE_PATH = (OUTPUT_DIR / "splitfed_3client_pathvqa_ce_kd_test_per_sample.json")
CLIENT_PARTITION_PATH = (OUTPUT_DIR / "pathvqa_3client_visual_partition_ce_kd.json")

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
NUM_CLIENTS = 3
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3"]
KMEANS_MAX_ITER = 100
KMEANS_TOL = 1e-6
INITIALIZE_GLOBAL_SERVER_FROM_PROXY = True
TEMPERATURE = 2.0
LAMBDA_KD = 0.50

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_torch_load(path, device):
    return torch.load(str(path), map_location=device, )


def build_original_loader(s4, split):
    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))
    if split not in dataset_dict:
        raise ValueError(f"Split '{split}' not found. "
        f"Available: {list(dataset_dict.keys())}")
    base_dataset = s4.PathVQADataset(dataset_dict=dataset_dict, split=split, transform=s4.IMAGE_TRANSFORM, )
    indexed_dataset = s4.IndexedDataset(base_dataset)
    loader = DataLoader(indexed_dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, pin_memory=torch.cuda.is_available(), )
    return indexed_dataset, loader


class CachedRepresentationDataset(Dataset):
    """
    Cache frozen client-side outputs so SplitFed rounds train
    only the server VQA.
    Stored for every QA pair:
      - Z_min
      - question embedding
      - true label
      - frozen Full-Z teacher logits
      - image embedding used only for client clustering
      - metadata
    """
    def __init__(self, z_min, question_embeddings, labels, teacher_logits, image_embeddings, image_ids, questions,
            dataset_indices, source_indices, ):
        self.z_min = z_min
        self.question_embeddings = question_embeddings
        self.labels = labels
        self.teacher_logits = teacher_logits
        self.image_embeddings = image_embeddings
        self.image_ids = list(image_ids)
        self.questions = list(questions)
        self.dataset_indices = list(dataset_indices)
        self.source_indices = list(source_indices)
        self.client_labels = [None for _ in range(len(self.labels))]
    def __len__(self):
        return self.labels.size(0)
    def __getitem__(self, index):
        return {"z_min": self.z_min[index], "question_embedding": self.question_embeddings[index],
            "label": self.labels[index], "teacher_logits": self.teacher_logits[index],
            "image_embedding": self.image_embeddings[index], "image_id": self.image_ids[index],
            "question": self.questions[index], "dataset_index": int(self.dataset_indices[index]),
            "source_index": int(self.source_indices[index]), "client": self.client_labels[index], }

class CachedSubsetDataset(Dataset):
    def __init__(self, parent_dataset, indices):
        self.parent_dataset = parent_dataset
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        return self.parent_dataset[self.indices[index]]

def cached_collate_fn(batch):
    return {"z_min": torch.stack([sample["z_min"] for sample in batch]),
        "question_embedding": torch.stack([sample["question_embedding"] for sample in batch]),
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "teacher_logits": torch.stack([sample["teacher_logits"] for sample in batch]),
        "image_id": [sample["image_id"] for sample in batch], "question": [sample["question"] for sample in batch],
        "client": [sample["client"] for sample in batch],
        "dataset_index": torch.tensor([sample["dataset_index"] for sample in batch], dtype=torch.long, ),
        "source_index": torch.tensor([sample["source_index"] for sample in batch], dtype=torch.long, ), }


@torch.no_grad()
def precompute_split_representations(split, s4, feature_model, mcsr, teacher, device, ):
    dataset, loader = build_original_loader(s4, split, )
    z_min_rows = []
    question_rows = []
    label_rows = []
    teacher_logit_rows = []
    image_embedding_rows = []
    image_ids = []
    questions = []
    dataset_indices = []
    source_indices = []
    print(f"\nPrecomputing frozen representations "
    f"+ teacher logits for '{split}'...")
    for batch_index, batch in enumerate(loader, start=1, ):
        images = batch["image"].to(device, non_blocking=True, )
        batch_questions = batch["question"]
        labels = (batch["label"].long().view(-1))
        z_full, q, _ = feature_model.extract(images, batch_questions, )
        z_min, _ = mcsr(z_full, q, )
        # Full-Z frozen proxy teacher.
        teacher_logits = teacher(z_full, q, )
        # One question-independent visual descriptor for clustering.
        image_embedding = z_full.mean(dim=1)
        image_embedding = F.normalize(image_embedding, p=2, dim=-1, )
        z_min_rows.append(z_min.detach().cpu())
        question_rows.append(q.detach().cpu())
        label_rows.append(labels.detach().cpu())
        teacher_logit_rows.append(teacher_logits.detach().cpu())
        image_embedding_rows.append(image_embedding.detach().cpu())
        image_ids.extend([str(x) for x in batch["image_id"]])
        questions.extend([str(x) for x in batch_questions])
        dataset_indices.extend([int(x) for x in batch["dataset_index"].cpu().tolist()])
        source_indices.extend([int(x) for x in batch["source_index"].cpu().tolist()])
        if batch_index % 25 == 0:
            processed = sum(row.size(0) for row in z_min_rows)
            print(f"  {processed}/{len(dataset)}")
    cached_dataset = CachedRepresentationDataset(z_min=torch.cat(z_min_rows, dim=0, ),
        question_embeddings=torch.cat(question_rows, dim=0, ), labels=torch.cat(label_rows, dim=0, ),
        teacher_logits=torch.cat(teacher_logit_rows, dim=0, ),
        image_embeddings=torch.cat(image_embedding_rows, dim=0, ), image_ids=image_ids, questions=questions,
        dataset_indices=dataset_indices, source_indices=source_indices, )
    print(f"{split.upper()} QA pairs      : "
    f"{len(cached_dataset)}")
    print(f"{split.upper()} unique images : "
    f"{len(set(image_ids))}")
    return cached_dataset


def unique_image_matrix(dataset):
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
    matrix = torch.stack([sums[image_id] / counts[image_id] for image_id in image_ids], dim=0, )
    matrix = F.normalize(matrix, p=2, dim=-1, )
    return image_ids, matrix.numpy()


def squared_euclidean_distance(x, centroids, ):
    return ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
def initialize_kmeans_pp(x, k, seed, ):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    if n < k:
        raise RuntimeError(f"Need at least {k} unique images, got {n}.")
    first_index = int(rng.integers(0, n, ))
    centroids = [x[first_index].copy()]
    min_distance = ((x - centroids[0]) ** 2).sum(axis=1)
    while len(centroids) < k:
        total = float(min_distance.sum())
        if total <= 0:
            next_index = int(rng.integers(0, n, ))
        else:
            probabilities = (min_distance / total)
            next_index = int(rng.choice(n, p=probabilities, ))
        centroids.append(x[next_index].copy())
        new_distance = ((x - centroids[-1]) ** 2).sum(axis=1)
        min_distance = np.minimum(min_distance, new_distance, )
    return np.stack(centroids, axis=0, )

def fit_kmeans(x, k, seed, ):
    centroids = initialize_kmeans_pp(x, k, seed, )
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
            print(f"K-means converged at "
            f"iteration {iteration}.")
            break
        previous_labels = (labels.copy())
    final_distances = squared_euclidean_distance(x, centroids, )
    final_labels = final_distances.argmin(axis=1)
    return (final_labels, centroids,)


def remap_clusters_by_size(labels, centroids, ):
    counts = Counter(int(label) for label in labels.tolist())
    old_ids = sorted(range(NUM_CLIENTS), key=lambda cluster_id: (-counts[cluster_id], cluster_id,), )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    remapped_labels = np.asarray([old_to_new[int(label)] for label in labels], dtype=np.int64, )
    remapped_centroids = np.stack([centroids[old_id] for old_id in old_ids], axis=0, )
    return (remapped_labels, remapped_centroids,)

def fit_train_partition(train_dataset, ):
    print("\n" + "=" * 88)
    print("FITTING 3 PATHVQA CLIENTS "
          "FROM UNIQUE TRAIN IMAGES")
    print("=" * 88)
    image_ids, matrix = unique_image_matrix(train_dataset)
    print("Unique train images:", len(image_ids), )
    print("Embedding matrix:", matrix.shape, )
    labels, centroids = fit_kmeans(matrix, NUM_CLIENTS, SEED, )
    labels, centroids = remap_clusters_by_size(labels, centroids, )
    image_to_client = {image_id: CLIENT_ORDER[int(label)] for image_id, label in zip(image_ids, labels.tolist(), )}
    return (image_to_client, centroids,)

def assign_dataset_to_clients(dataset, train_centroids, fixed_image_mapping=None, ):
    if fixed_image_mapping is not None:
        image_to_client = dict(fixed_image_mapping)
    else:
        image_ids, matrix = unique_image_matrix(dataset)
        distances = squared_euclidean_distance(matrix, train_centroids, )
        nearest = distances.argmin(axis=1)
        image_to_client = {image_id: CLIENT_ORDER[int(cluster_id)] for image_id, cluster_id in
        zip(image_ids, nearest.tolist(), )}
    client_indices = {client: [] for client in CLIENT_ORDER}
    for index, image_id in enumerate(dataset.image_ids):
        client = image_to_client[image_id]
        dataset.client_labels[index] = client
        client_indices[client].append(index)
    return (client_indices, image_to_client,)


def print_partition_statistics(split_name, dataset, client_indices, ):
    print(f"\n{split_name.upper()} client partition:")
    image_sets = {}
    for client in CLIENT_ORDER:
        indices = client_indices[client]
        unique_images = {dataset.image_ids[index] for index in indices}
        yes_count = sum(int(dataset.labels[index].item() == 1) for index in indices)
        no_count = (len(indices) - yes_count)
        image_sets[client] = unique_images
        print(f"  {client:<8} | "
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
    return (s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES, ).to(device))

def knowledge_distillation_loss(student_logits, teacher_logits, temperature=TEMPERATURE, ):
    """
    KL(
        teacher softened distribution
        ||
        student softened distribution
    ) * T^2
    """
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1, )
    teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=-1, )
    return (F.kl_div(student_log_probs, teacher_probs, reduction="batchmean", ) * (temperature ** 2))

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero samples.")
    averaged_state = {}
    reference = local_state_dicts[0]
    for key in reference:
        tensor = reference[key]
        if not torch.is_floating_point(tensor):
            averaged_state[key] = tensor.clone()
            continue
        averaged = torch.zeros_like(tensor)
        for state_dict, sample_count in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(sample_count) / total_samples)
            averaged += (state_dict[key] * weight)
        averaged_state[key] = averaged
    return averaged_state

def train_local_server(s4, global_server, client_dataset, visual_dim, question_dim, device, client_seed, ):
    torch.manual_seed(client_seed)
    local_server = build_server(s4, visual_dim, question_dim, device, )
    local_server.load_state_dict(copy.deepcopy(global_server.state_dict()), strict=True, )
    optimizer = torch.optim.AdamW(local_server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    generator = torch.Generator()
    generator.manual_seed(client_seed)
    loader = DataLoader(client_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, generator=generator,
        num_workers=NUM_WORKERS, collate_fn=cached_collate_fn, )
    total_loss = 0.0
    total_ce_loss = 0.0
    total_kd_loss = 0.0
    total_correct = 0
    total_teacher_agreement = 0
    total_seen = 0
    local_server.train()
    for _ in range(LOCAL_EPOCHS):
        for batch in loader:
            z_min = batch["z_min"].to(device)
            q = batch["question_embedding"].to(device)
            labels = batch["label"].to(device)
            teacher_logits = batch["teacher_logits"].to(device)
            student_logits = local_server(z_min, q, )
            loss_ce = F.cross_entropy(student_logits, labels, )
            loss_kd = knowledge_distillation_loss(student_logits, teacher_logits, temperature=TEMPERATURE, )
            loss = (loss_ce + LAMBDA_KD * loss_kd)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_server.parameters(), max_norm=5.0, )
            optimizer.step()
            student_pred = student_logits.argmax(dim=-1)
            teacher_pred = teacher_logits.argmax(dim=-1)
            batch_size = labels.size(0)
            total_loss += (float(loss.item()) * batch_size)
            total_ce_loss += (float(loss_ce.item()) * batch_size)
            total_kd_loss += (float(loss_kd.item()) * batch_size)
            total_correct += int((student_pred == labels).sum().item())
            total_teacher_agreement += int((student_pred == teacher_pred).sum().item())
            total_seen += (batch_size)
    cpu_state = {key: value.detach().cpu().clone() for key, value in local_server.state_dict().items()}
    metrics = {"total_loss": (total_loss / max(total_seen, 1)), "ce_loss": (total_ce_loss / max(total_seen, 1)),
        "kd_loss": (total_kd_loss / max(total_seen, 1)), "accuracy": (total_correct / max(total_seen, 1)),
        "teacher_agreement": (total_teacher_agreement / max(total_seen, 1)),
        "num_client_samples": len(client_dataset), }
    del local_server
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (cpu_state, metrics,)

@torch.no_grad()
def evaluate_server(server, dataset, device, save_per_sample=False, ):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate_fn, )
    server.eval()
    total_ce_loss = 0.0
    total_kd_loss = 0.0
    total_combined_loss = 0.0
    total_correct = 0
    total_teacher_correct = 0
    total_teacher_agreement = 0
    total_samples = 0
    true_probability_sum = 0.0
    client_correct = {client: 0 for client in CLIENT_ORDER}
    client_count = {client: 0 for client in CLIENT_ORDER}
    per_sample = []
    for batch in loader:
        z_min = batch["z_min"].to(device)
        q = batch["question_embedding"].to(device)
        labels = batch["label"].to(device)
        teacher_logits = batch["teacher_logits"].to(device)
        student_logits = server(z_min, q, )
        loss_ce = F.cross_entropy(student_logits, labels, )
        loss_kd = knowledge_distillation_loss(student_logits, teacher_logits, temperature=TEMPERATURE, )
        combined_loss = (loss_ce + LAMBDA_KD * loss_kd)
        student_probabilities = F.softmax(student_logits, dim=-1, )
        student_predictions = student_logits.argmax(dim=-1)
        teacher_predictions = teacher_logits.argmax(dim=-1)
        rows = torch.arange(labels.size(0), device=device, )
        true_probability = student_probabilities[rows, labels,]
        batch_size = labels.size(0)
        total_ce_loss += (float(loss_ce.item()) * batch_size)
        total_kd_loss += (float(loss_kd.item()) * batch_size)
        total_combined_loss += (float(combined_loss.item()) * batch_size)
        total_correct += int((student_predictions == labels).sum().item())
        total_teacher_correct += int((teacher_predictions == labels).sum().item())
        total_teacher_agreement += int((student_predictions == teacher_predictions).sum().item())
        true_probability_sum += float(true_probability.sum().item())
        total_samples += (batch_size)
        for b in range(batch_size):
            client = batch["client"][b]
            client_count[client] += 1
            is_correct = (student_predictions[b].item() == labels[b].item())
            if is_correct:
                client_correct[client] += 1
            if save_per_sample:
                per_sample.append({"dataset_index": int(batch["dataset_index"][b].item()),
                    "source_index": int(batch["source_index"][b].item()), "image_id": str(batch["image_id"][b]),
                    "question": str(batch["question"][b]), "client": str(client), "true_label": int(labels[b].item()),
                    "student_prediction": int(student_predictions[b].item()),
                    "teacher_prediction": int(teacher_predictions[b].item()), "student_correct": bool(is_correct),
                    "student_agrees_teacher": bool(student_predictions[b].item() == teacher_predictions[b].item()),
                    "student_true_class_probability": float(true_probability[b].item()), })
    per_client = {}
    for client in CLIENT_ORDER:
        count = client_count[client]
        per_client[client] = {"num_samples": int(count),
            "accuracy": float(client_correct[client] / count if count > 0 else 0.0), }
    metrics = {"combined_loss": (total_combined_loss / total_samples), "ce_loss": (total_ce_loss / total_samples),
        "kd_loss": (total_kd_loss / total_samples), "accuracy": (total_correct / total_samples),
        "teacher_accuracy": (total_teacher_correct / total_samples),
        "teacher_agreement": (total_teacher_agreement / total_samples),
        "true_class_probability": (true_probability_sum / total_samples), "per_client": per_client, }
    return (metrics, per_sample,)

def save_client_partition(train_mapping, validation_mapping, test_mapping, train_dataset, validation_dataset,
        test_dataset, train_indices, validation_indices, test_indices, ):
    def make_stats(dataset, split_indices, ):
        output = {}
        for client in CLIENT_ORDER:
            indices = split_indices[client]
            unique_images = {dataset.image_ids[index] for index in indices}
            yes_count = sum(int(dataset.labels[index].item() == 1) for index in indices)
            output[client] = {"qa_pairs": len(indices), "unique_images": len(unique_images), "yes": yes_count,
                "no": (len(indices) - yes_count), }
        return output
    payload = {"dataset": "PathVQA", "experiment": "SplitFed_CE_KD",
        "partition_method": ("image_level_frozen_vit_kmeans"), "fit_on": ("unique_train_images_only"),
        "validation_test_assignment": ("nearest_train_centroid"), "same_image_kept_within_one_client": True,
        "statistics": {"train": make_stats(train_dataset, train_indices, ),
            "validation": make_stats(validation_dataset, validation_indices, ),
            "test": make_stats(test_dataset, test_indices, ), }, "train_image_to_client": train_mapping,
        "validation_image_to_client": (validation_mapping), "test_image_to_client": (test_mapping), }
    with open(CLIENT_PARTITION_PATH, "w", encoding="utf-8", ) as file:
        json.dump(payload, file, indent=2, )

def main():
    print("\n" + "=" * 92)
    print("CAUSALSPLIT-VQA - PATHVQA "
          "3-CLIENT SPLITFED")
    print("IMAGE-LEVEL VISUAL CLUSTERS | CE + KD")
    print("=" * 92)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("Stage-4 script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )
    print("\nTraining objective:")
    print("  L_total = L_CE + "
    f"{LAMBDA_KD:.2f} * L_KD")
    print(f"  KD temperature = "
    f"{TEMPERATURE:.2f}")
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError(f"Stage-4 script not found:\n"
        f"{STAGE4_SCRIPT}")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"MCSR checkpoint not found:\n"
        f"{MCSR_CHECKPOINT}")

    s4 = load_python_module("causalsplit_stage4_pathvqa", STAGE4_SCRIPT, )
    print("PathVQA root:", s4.PATHVQA_ROOT, )

    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if checkpoint.get("architecture") != "latent_mcsr":
        raise RuntimeError("Checkpoint is not a latent_mcsr checkpoint.")
    num_latents = int(checkpoint["num_latents"])
    model_config = checkpoint.get("model_config", {}, )
    visual_dim_checkpoint = int(model_config.get("visual_dim", 384, ))
    question_dim_checkpoint = int(model_config.get("question_dim", 768, ))
    num_heads = int(model_config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    mcsr_dropout = float(model_config.get("dropout", DROPOUT, ))
    print("\nSelected latent budget K:", num_latents, )

    print("\nLoading frozen ViT + DistilBERT "
          "+ PathVQA grounder...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for parameter in feature_model.parameters():
        parameter.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_checkpoint:
        raise RuntimeError(f"Visual dimension mismatch: "
        f"{visual_dim} vs "
        f"{visual_dim_checkpoint}")
    if question_dim != question_dim_checkpoint:
        raise RuntimeError(f"Question dimension mismatch: "
        f"{question_dim} vs "
        f"{question_dim_checkpoint}")

    print("\nLoading frozen latent MCSR...")
    mcsr = (
        s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=num_latents,
            num_heads=num_heads, dropout=mcsr_dropout, ).to(device))
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for parameter in mcsr.parameters():
        parameter.requires_grad = False

    print("\nLoading frozen Full-Z "
          "PathVQA teacher proxy...")
    teacher = build_server(s4, visual_dim, question_dim, device, )
    s4.load_proxy_checkpoint(teacher, s4.PROXY_CHECKPOINT, device, )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    train_dataset = precompute_split_representations("train", s4, feature_model, mcsr, teacher, device, )
    validation_dataset = precompute_split_representations("validation", s4, feature_model, mcsr, teacher, device, )
    test_dataset = precompute_split_representations("test", s4, feature_model, mcsr, teacher, device, )

    (train_image_mapping, train_centroids,) = fit_train_partition(train_dataset)
    (train_client_indices, train_image_mapping,) = assign_dataset_to_clients(train_dataset, train_centroids,
        fixed_image_mapping=(train_image_mapping), )
    (validation_client_indices, validation_image_mapping,) = assign_dataset_to_clients(validation_dataset,
        train_centroids, )
    (test_client_indices, test_image_mapping,) = assign_dataset_to_clients(test_dataset, train_centroids, )
    print_partition_statistics("train", train_dataset, train_client_indices, )
    print_partition_statistics("validation", validation_dataset, validation_client_indices, )
    print_partition_statistics("test", test_dataset, test_client_indices, )
    save_client_partition(train_image_mapping, validation_image_mapping, test_image_mapping, train_dataset,
        validation_dataset, test_dataset, train_client_indices, validation_client_indices, test_client_indices, )
    print("\nPartition saved:")
    print(CLIENT_PARTITION_PATH)

    client_train_datasets = {}
    for client in CLIENT_ORDER:
        indices = train_client_indices[client]
        if len(indices) == 0:
            raise RuntimeError(f"{client} has no training data.")
        client_train_datasets[client] = CachedSubsetDataset(train_dataset, indices, )

    global_server = build_server(s4, visual_dim, question_dim, device, )
    if INITIALIZE_GLOBAL_SERVER_FROM_PROXY:
        print("\nInitializing global student server "
              "from PathVQA proxy weights...")
        s4.load_proxy_checkpoint(global_server, s4.PROXY_CHECKPOINT, device, )
    else:
        print("\nGlobal student server "
              "initialized randomly.")

    initial_validation, _ = evaluate_server(global_server, validation_dataset, device, save_per_sample=False, )
    print("\nInitial validation:")
    print(f"  Student accuracy      : "
    f"{initial_validation['accuracy']:.4f}")
    print(f"  Teacher accuracy      : "
    f"{initial_validation['teacher_accuracy']:.4f}")
    print(f"  Student-teacher agree : "
    f"{initial_validation['teacher_agreement']:.4f}")

    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_round = -1
    rounds_without_improvement = 0
    history = []
    print("\n" + "=" * 92)
    print("STARTING PATHVQA SPLITFED CE + KD TRAINING")
    print("=" * 92)
    for round_index in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "-" * 92)
        print(f"ROUND "
        f"{round_index}/"
        f"{NUM_ROUNDS}")
        print("-" * 92)
        local_states = []
        local_sample_counts = []
        client_training_metrics = {}
        for client_index, client in enumerate(CLIENT_ORDER):
            local_dataset = client_train_datasets[client]
            (local_state, local_metrics,) = train_local_server(s4=s4, global_server=global_server,
                client_dataset=local_dataset, visual_dim=visual_dim, question_dim=question_dim, device=device,
                client_seed=(SEED + round_index * 100 + client_index), )
            local_states.append(local_state)
            local_sample_counts.append(len(local_dataset))
            client_training_metrics[client] = local_metrics
            print(f"  {client:<8} | "
            f"N={len(local_dataset):5d} | "
            f"Total={local_metrics['total_loss']:.5f} | "
            f"CE={local_metrics['ce_loss']:.5f} | "
            f"KD={local_metrics['kd_loss']:.5f} | "
            f"Acc={local_metrics['accuracy']:.4f} | "
            f"Agree={local_metrics['teacher_agreement']:.4f}")

        averaged_state = weighted_fedavg(local_states, local_sample_counts, )
        global_server.load_state_dict({key: value.to(device) for key, value in averaged_state.items()}, strict=True, )
        validation_metrics, _ = evaluate_server(global_server, validation_dataset, device, save_per_sample=False, )
        print("\nGlobal validation:")
        print(f"  Combined loss         : "
        f"{validation_metrics['combined_loss']:.5f}")
        print(f"  CE loss               : "
        f"{validation_metrics['ce_loss']:.5f}")
        print(f"  KD loss               : "
        f"{validation_metrics['kd_loss']:.5f}")
        print(f"  Student accuracy      : "
        f"{validation_metrics['accuracy']:.4f}")
        print(f"  Teacher accuracy      : "
        f"{validation_metrics['teacher_accuracy']:.4f}")
        print(f"  Student-teacher agree : "
        f"{validation_metrics['teacher_agreement']:.4f}")
        for client in CLIENT_ORDER:
            client_result = validation_metrics["per_client"][client]
            print(f"    {client:<8}: "
            f"{client_result['accuracy']:.4f} "
            f"(N={client_result['num_samples']})")
        history.append({"round": round_index, "client_training": (client_training_metrics),
            "global_validation": (validation_metrics), })
        improved = False
        if (validation_metrics["accuracy"] > best_validation_accuracy + 1e-8):
            improved = True
        elif (abs(validation_metrics["accuracy"] - best_validation_accuracy) <= 1e-8 and validation_metrics[
            "combined_loss"] < best_validation_loss):
            improved = True
        if improved:
            best_validation_accuracy = float(validation_metrics["accuracy"])
            best_validation_loss = float(validation_metrics["combined_loss"])
            best_round = (round_index)
            rounds_without_improvement = 0
            torch.save({"architecture": ("pathvqa_3client_splitfed_server_ce_kd"), "dataset": "PathVQA",
                "task": "binary_yes_no", "best_round": best_round, "num_latents": num_latents,
                "global_server_state_dict": (global_server.state_dict()),
                "server_config": {"visual_dim": visual_dim, "question_dim": question_dim,
                    "hidden_dim": SERVER_HIDDEN_DIM, "num_classes": s4.NUM_CLASSES, },
                "partition": {"method": ("image_level_frozen_vit_kmeans"), "clients": CLIENT_ORDER, },
                "training": {"num_rounds": NUM_ROUNDS, "local_epochs": LOCAL_EPOCHS, "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY, "loss": "cross_entropy_plus_kd", "lambda_kd": LAMBDA_KD,
                    "temperature": TEMPERATURE, "aggregation": "weighted_fedavg", },
                "best_validation": (validation_metrics), }, str(BEST_GLOBAL_SERVER_PATH), )
            print(">>> Saved new best "
                  "global CE+KD server.")
        else:
            rounds_without_improvement += 1
        if (rounds_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            break

    best_checkpoint = safe_torch_load(BEST_GLOBAL_SERVER_PATH, device, )
    global_server.load_state_dict(best_checkpoint["global_server_state_dict"], strict=True, )
    final_validation, _ = evaluate_server(global_server, validation_dataset, device, save_per_sample=False, )
    final_test, test_per_sample = evaluate_server(global_server, test_dataset, device, save_per_sample=True, )

    results = {"experiment": ("pathvqa_3client_splitfed_ce_kd"), "dataset": "PathVQA", "task": "binary_yes_no",
        "partition_method": ("image_level_frozen_vit_kmeans"), "num_clients": NUM_CLIENTS, "clients": CLIENT_ORDER,
        "num_latents": num_latents, "z_min_shape": ["B", num_latents, visual_dim, ],
        "nominal_token_reduction_percent": (100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS)),
        "training_objective": {"loss": "CE + lambda_KD * KD", "lambda_kd": LAMBDA_KD, "temperature": TEMPERATURE,
            "teacher": ("frozen Full-Z PathVQA proxy"), }, "initial_validation": (initial_validation),
        "best_round": best_round, "final_validation": (final_validation), "final_test": (final_test),
        "history": history, "partition_file": str(CLIENT_PARTITION_PATH),
        "best_server_path": str(BEST_GLOBAL_SERVER_PATH), }
    with open(RESULTS_PATH, "w", encoding="utf-8", ) as file:
        json.dump(results, file, indent=2, )
    with open(TEST_PER_SAMPLE_PATH, "w", encoding="utf-8", ) as file:
        json.dump(test_per_sample, file, indent=2, )

    print("\n" + "=" * 92)
    print("FINAL PATHVQA 3-CLIENT "
          "SPLITFED CE+KD RESULTS")
    print("=" * 92)
    print(f"Best round               : "
    f"{best_round}")
    print(f"Latent budget K          : "
    f"{num_latents}")
    print(f"Z_min                    : "
    f"[B, {num_latents}, {visual_dim}]")
    print(f"KD weight                : "
    f"{LAMBDA_KD:.2f}")
    print(f"KD temperature           : "
    f"{TEMPERATURE:.2f}")
    print("\nValidation:")
    print(f"  Student accuracy       : "
    f"{final_validation['accuracy']:.4f}")
    print(f"  Teacher accuracy       : "
    f"{final_validation['teacher_accuracy']:.4f}")
    print(f"  Student-teacher agree  : "
    f"{final_validation['teacher_agreement']:.4f}")
    print(f"  CE loss                : "
    f"{final_validation['ce_loss']:.5f}")
    print(f"  KD loss                : "
    f"{final_validation['kd_loss']:.5f}")
    print("\nTest:")
    print(f"  Student accuracy       : "
    f"{final_test['accuracy']:.4f}")
    print(f"  Teacher accuracy       : "
    f"{final_test['teacher_accuracy']:.4f}")
    print(f"  Student-teacher agree  : "
    f"{final_test['teacher_agreement']:.4f}")
    print(f"  True-class probability : "
    f"{final_test['true_class_probability']:.4f}")
    print("\nTest accuracy by client:")
    for client in CLIENT_ORDER:
        result = final_test["per_client"][client]
        print(f"  {client:<8}: "
        f"{result['accuracy']:.4f} "
        f"(N={result['num_samples']})")
    print("\nBest global server:")
    print(BEST_GLOBAL_SERVER_PATH)
    print("\nResults:")
    print(RESULTS_PATH)
    print("\nClient partition:")
    print(CLIENT_PARTITION_PATH)

if __name__ == "__main__":
    main()
