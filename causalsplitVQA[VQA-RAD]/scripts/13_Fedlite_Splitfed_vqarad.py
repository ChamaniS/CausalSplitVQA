# ============================================================
# 7_FedLite_SplitFed_VQARAD_10seeds.py
#
# VQA-RAD FEDLITE-STYLE SPLITFED
#
# SAME DATASET SPLIT AND SAME CLIENT PARTITION AS THE
# PREVIOUS CAUSALSPLIT-VQA VQA-RAD SPLITFED EXPERIMENT.
#
# Dataset:
#   Closed YES / NO VQA-RAD only
#
# Fixed image-disjoint split:
#   split seed = 42
#
# Expected split sizes:
#   Train      = 817
#   Validation = 177
#   Test       = 199
#
# Clients:
#   C1, C2, C3 = deterministic uniform-random partitions
#
# Expected client counts:
#
#              Train    Val    Test
#   C1          273      59     67
#   C2          272      59     66
#   C3          272      59     66
#
# Client partition:
#
#   CLIENT_PARTITION_SEED = 42
#
#   train      -> seed 42 + 0
#   validation -> seed 42 + 1000
#   test       -> seed 42 + 2000
#
# SplitFed:
#   8 global rounds
#   5 local epochs
#   weighted FedAvg
#
# Model:
#
#   Image
#      |
#      v
#   Frozen ViT-S/16
#      |
#      v
#   Full Z [B,196,384]
#      |
#      v
#   FedLite-style quantization
#      |
#      | sends codebook + indices
#      v
#   reconstructed Z_quantized [B,196,384]
#      |
#      v
#   Local server VQA
#
#   Question
#      |
#      v
#   Frozen DistilBERT
#      |
#      +-------------------------> Local server VQA
#
# After every round:
#
#   Local server C1 \
#   Local server C2  ---> weighted FedAvg ---> global server
#   Local server C3 /
#
# Multi-seed:
#   training seeds 42...51
#
# IMPORTANT:
#   Dataset split and client partitions are FIXED across seeds.
#   Only model/training randomness changes.
import sys
import json
import csv
import math
import copy
import gc
import random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (Dataset, DataLoader, )
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]"
                   r"\causalsplitVQA[VQA-RAD]"
                   r"\89kps-osfstorage-archive")
IMAGE_FOLDER = (VQARAD_ROOT / "VQA_RAD Image Folder")
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]

SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CLIENT_PARTITION_SEED = 42
CLIENT_ORDER = ["C1", "C2", "C3", ]
EXPECTED_CLIENT_COUNTS = {"train": {"C1": 273, "C2": 272, "C3": 272, }, "validation": {"C1": 59, "C2": 59, "C3": 59, },
    "test": {"C1": 67, "C2": 66, "C3": 66, }, }
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
# Batch size 8 is intentionally retained from the centralized
# FedLite baseline because FedLite quantization is batch-dependent.
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_CLASSES = 2
FEDLITE_Q = 384
FEDLITE_R = 1
FEDLITE_L = 4
KMEANS_ITERS = 10
BITS_PER_FLOAT = 32
BYTES_PER_FLOAT = 4
QUESTION_DIM = 768
BASE_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_SEED, BASE_SEED + NUM_SEEDS, ))
OUTPUT_DIR = (PROJECT_ROOT / "fedlite_splitfed_vqarad_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON_PATH = (OUTPUT_DIR / "fedlite_splitfed_vqarad_10seed_results.json")
SUMMARY_JSON_PATH = (OUTPUT_DIR / "fedlite_splitfed_vqarad_10seed_summary.json")
SUMMARY_CSV_PATH = (OUTPUT_DIR / "fedlite_splitfed_vqarad_10seed_summary.csv")
SPLIT_INFO_PATH = (OUTPUT_DIR / "vqarad_fixed_split_seed42.json")
PARTITION_INFO_PATH = (OUTPUT_DIR / "vqarad_uniform_random_client_partition.json")

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator

def normalize_text(text):
    return " ".join(str(text).strip().lower().split())

def answer_to_label(answer):
    answer = normalize_text(answer)
    if answer in {"no", "n", "false", }:
        return 0
    if answer in {"yes", "y", "true", }:
        return 1
    return None

def first_available(row, keys, default=None, ):
    for key in keys:
        if (key in row and row[key] is not None):
            return row[key]
    return default

def find_vqarad_json():
    for path in JSON_CANDIDATES:
        if path.exists():
            return path
    json_files = list(VQARAD_ROOT.glob("*.json"))
    preferred = [path for path in json_files if ("vqa_rad" in path.name.lower() and "public" in path.name.lower())]
    if preferred:
        return preferred[0]
    if len(json_files) == 1:
        return json_files[0]
    raise FileNotFoundError("Could not find VQA-RAD JSON inside:\n"
                            f"{VQARAD_ROOT}")

def build_image_lookup():
    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", }
    lookup = {}
    for path in IMAGE_FOLDER.rglob("*"):
        if (path.is_file() and path.suffix.lower() in valid_extensions):
            lookup[path.name.lower()] = path
    if not lookup:
        raise RuntimeError("No VQA-RAD images found in:\n"
                           f"{IMAGE_FOLDER}")
    return lookup

def load_closed_vqarad_records():
    json_path = (find_vqarad_json())
    print("\nUsing VQA-RAD JSON:")
    print(json_path)
    with open(json_path, "r", encoding="utf-8", ) as f:
        data = json.load(f)
    if isinstance(data, list, ):
        rows = data
    elif isinstance(data, dict, ):
        rows = None
        for key in ["data", "questions", "annotations", "records", "dataset", ]:
            if (key in data and isinstance(data[key], list, )):
                rows = data[key]
                break
        if rows is None:
            raise RuntimeError("JSON loaded but no "
                               "record list was found.")
    else:
        raise RuntimeError("Unexpected VQA-RAD "
                           "JSON structure.")
    image_lookup = (build_image_lookup())
    records = []
    skipped_open = 0
    skipped_missing = 0
    skipped_missing_image = 0
    for row in rows:
        image_name = first_available(row, ["image_name", "img_name", "image", "image_id", "img", ], )
        question = first_available(row, ["question", "Question", "query", ], )
        answer = first_available(row, ["answer", "Answer", "label", ], )
        if (image_name is None or question is None or answer is None):
            skipped_missing += 1
            continue
        label = (answer_to_label(answer))
        # Closed YES / NO only.
        if label is None:
            skipped_open += 1
            continue
        basename = (Path(str(image_name)).name.lower())
        image_path = (image_lookup.get(basename, None, ))
        if image_path is None:
            stem = (Path(basename).stem.lower())
            matching_paths = [path for key, path in image_lookup.items() if (Path(key).stem.lower() == stem)]
            if matching_paths:
                image_path = (matching_paths[0])
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({"image_name": basename, "image_path": str(image_path), "question": str(question),
            "answer": ("yes" if label == 1 else "no"), "label": int(label), })
    print(f"Raw JSON records       : "
          f"{len(rows)}")
    print(f"Closed YES/NO records  : "
          f"{len(records)}")
    print(f"Skipped open answers   : "
          f"{skipped_open}")
    print(f"Skipped missing fields : "
          f"{skipped_missing}")
    print(f"Skipped missing images : "
          f"{skipped_missing_image}")
    counts = Counter(row["label"] for row in records)
    print(f"NO={counts[0]} | "
          f"YES={counts[1]}")
    return records


def image_disjoint_split(records, ):
    image_to_rows = defaultdict(list)
    for row in records:
        image_to_rows[row["image_name"]].append(row)
    unique_images = sorted(image_to_rows.keys())
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(unique_images)
    num_images = len(unique_images)
    num_train = int(round(TRAIN_RATIO * num_images))
    num_val = int(round(VAL_RATIO * num_images))
    train_images = set(unique_images[:num_train])
    val_images = set(unique_images[num_train:
                                   num_train + num_val])
    test_images = set(unique_images[num_train + num_val:])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [row for row in records if row["image_name"] in train_images]
    val_records = [row for row in records if row["image_name"] in val_images]
    test_records = [row for row in records if row["image_name"] in test_images]
    print("\n" + "=" * 75)
    print("FIXED IMAGE-DISJOINT VQA-RAD SPLIT")
    print("=" * 75)
    print(f"Split seed : "
          f"{SPLIT_SEED}")
    print(f"Train      : "
          f"{len(train_records)}")
    print(f"Validation : "
          f"{len(val_records)}")
    print(f"Test       : "
          f"{len(test_records)}")
    expected_sizes = {"train": 817, "validation": 177, "test": 199, }
    actual_sizes = {"train": len(train_records), "validation": len(val_records), "test": len(test_records), }
    for split_name in expected_sizes:
        if (actual_sizes[split_name] != expected_sizes[split_name]):
            print(f"WARNING: {split_name} expected "
                  f"{expected_sizes[split_name]}, "
                  f"found "
                  f"{actual_sizes[split_name]}")
    split_info = {"split_seed": int(SPLIT_SEED), "train_images": sorted(train_images),
        "validation_images": sorted(val_images), "test_images": sorted(test_images), "train_size": len(train_records),
        "validation_size": len(val_records), "test_size": len(test_records), }
    with open(SPLIT_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(split_info, f, indent=2, )
    return (train_records, val_records, test_records,)


class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = list(records)
        self.transform = transforms.Compose([transforms.Resize((224, 224,)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], ), ])

    def __len__(self, ):
        return len(self.records)

    def __getitem__(self, index, ):
        row = (self.records[index])
        image = (Image.open(row["image_path"]).convert("RGB"))
        image = (self.transform(image))
        return {"image": image, "question": row["question"], "label": torch.tensor(row["label"], dtype=torch.long, ),
            "answer": row["answer"], "img_name": row["image_name"], "dataset_index": int(index), }

def collate(batch, ):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "img_name": [sample["img_name"] for sample in batch],
        "dataset_index": torch.tensor([sample["dataset_index"] for sample in batch], dtype=torch.long, ), }

class DatasetSubset(Dataset):
    def __init__(self, parent, indices, ):
        self.parent = parent
        self.indices = list(indices)

    def __len__(self, ):
        return len(self.indices)

    def __getitem__(self, index, ):
        return self.parent[self.indices[index]]

def build_uniform_random_client_partition(num_samples, split, ):
    split_offsets = {"train": 0, "validation": 1000, "test": 2000, }
    if split not in split_offsets:
        raise ValueError(f"Unsupported split: "
                         f"{split}")
    rng = np.random.RandomState(CLIENT_PARTITION_SEED + split_offsets[split])
    shuffled_indices = np.arange(int(num_samples))
    rng.shuffle(shuffled_indices)
    chunks = np.array_split(shuffled_indices, len(CLIENT_ORDER), )
    client_indices = {client: sorted(int(idx) for idx in chunk.tolist()) for client, chunk in
    zip(CLIENT_ORDER, chunks, )}
    all_indices = []
    for client in CLIENT_ORDER:
        all_indices.extend(client_indices[client])
    if (len(all_indices) != num_samples):
        raise RuntimeError("Client partition does not "
                           "cover all samples.")
    if (len(set(all_indices)) != num_samples):
        raise RuntimeError("Client partition contains overlap.")
    print("\n" + "=" * 65)
    print(f"{split.upper()} CLIENT PARTITION")
    print("=" * 65)
    for client in CLIENT_ORDER:
        actual = len(client_indices[client])
        expected = (EXPECTED_CLIENT_COUNTS.get(split, {}, ).get(client, None, ))
        print(f"{client}: "
              f"{actual}")
        if (expected is not None and actual != expected):
            print(f"WARNING: expected "
                  f"{expected}")
    return client_indices

@torch.no_grad()
def kmeans(x, num_clusters, num_iters=10, ):
    if x.ndim != 2:
        raise ValueError("kmeans expects [N,D], "
                         f"received "
                         f"{tuple(x.shape)}")
    n = int(x.shape[0])
    if n <= 0:
        raise RuntimeError("Cannot cluster an empty tensor.")
    effective_clusters = min(int(num_clusters), n, )
    if effective_clusters == 1:
        init_indices = torch.zeros(1, dtype=torch.long, device=x.device, )
    else:
        init_indices = (torch.linspace(0, n - 1, steps=effective_clusters, device=x.device, ).round().long())
    centroids = (x[init_indices].clone())
    for _ in range(num_iters):
        distances = torch.cdist(x, centroids, p=2, )
        assignments = (distances.argmin(dim=1))
        new_centroids = (centroids.clone())
        for cluster_id in range(effective_clusters):
            mask = (assignments == cluster_id)
            if mask.any():
                new_centroids[cluster_id] = (x[mask].mean(dim=0))
        if torch.allclose(centroids, new_centroids, atol=1e-5, rtol=1e-4, ):
            centroids = (new_centroids)
            break
        centroids = (new_centroids)
    distances = torch.cdist(x, centroids, p=2, )
    assignments = (distances.argmin(dim=1))
    return (centroids, assignments,)

class FedLiteQuantizer(nn.Module):
    def __init__(self, q, r, l, kmeans_iters, ):
        super().__init__()
        self.q = int(q)
        self.r = int(r)
        self.l = int(l)
        self.kmeans_iters = int(kmeans_iters)
        if (self.q % self.r != 0):
            raise ValueError(f"q={self.q} must be "
                             f"divisible by R={self.r}")
    @torch.no_grad()
    def forward(self, visual_tokens, ):
        if (visual_tokens.ndim != 3):
            raise ValueError("Expected [B,T,D] "
                             "visual features.")
        (batch_size, num_tokens, feature_dim,) = (visual_tokens.shape)
        original_shape = (visual_tokens.shape)
        flat = (visual_tokens.reshape(batch_size, -1, ))
        d = int(flat.shape[1])
        if (d % self.q != 0):
            raise ValueError(f"d={d} must be "
                             f"divisible by q={self.q}")
        subvector_dim = (d // self.q)
        subvectors = (flat.reshape(batch_size, self.q, subvector_dim, ))
        quantized_subvectors = (torch.empty_like(subvectors))
        subvectors_per_group = (self.q // self.r)
        total_centroid_values = 0
        total_codewords = 0
        for group_id in range(self.r):
            start = (group_id * subvectors_per_group)
            end = (start + subvectors_per_group)
            group = (subvectors[:, start:end, :])
            group_vectors = (group.reshape(-1, subvector_dim, ))
            (centroids, assignments,) = kmeans(group_vectors, num_clusters=self.l, num_iters=self.kmeans_iters, )
            reconstructed = (centroids[assignments])
            reconstructed = (reconstructed.reshape(batch_size, subvectors_per_group, subvector_dim, ))
            quantized_subvectors[:, start:end, :] = reconstructed
            total_centroid_values += (centroids.numel())
            total_codewords += (assignments.numel())
        quantized_flat = (quantized_subvectors.reshape(batch_size, d, ))
        quantized_tokens = (quantized_flat.reshape(original_shape))
        original_visual_bits = (batch_size * d * BITS_PER_FLOAT)
        codebook_bits = (total_centroid_values * BITS_PER_FLOAT)
        bits_per_codeword = max(1, int(math.ceil(math.log2(max(self.l, 2, )))), )
        codeword_bits = (total_codewords * bits_per_codeword)
        compressed_visual_bits = (codebook_bits + codeword_bits)
        compression_ratio = (float(original_visual_bits) / float(compressed_visual_bits))
        full_visual_kib_per_sample = (d * BYTES_PER_FLOAT / 1024.0)
        visual_kib_batch = (compressed_visual_bits / 8.0 / 1024.0)
        visual_kib_per_sample = (visual_kib_batch / batch_size)
        question_kib_per_sample = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
        total_kib_per_sample = (visual_kib_per_sample + question_kib_per_sample)
        visual_reduction_percent = (1.0 - (visual_kib_per_sample / full_visual_kib_per_sample)) * 100.0
        quantization_mse = (torch.mean((visual_tokens - quantized_tokens) ** 2).item())
        stats = {"batch_size": int(batch_size), "num_tokens": int(num_tokens), "feature_dim": int(feature_dim),
            "flat_dim": int(d), "q": int(self.q), "R": int(self.r), "L": int(self.l),
            "subvector_dim": int(subvector_dim), "bits_per_codeword": int(bits_per_codeword),
            "codebook_bits": int(codebook_bits), "codeword_bits": int(codeword_bits),
            "compressed_visual_bits": int(compressed_visual_bits), "original_visual_bits": int(original_visual_bits),
            "compression_ratio": float(compression_ratio), "visual_kib_per_sample": float(visual_kib_per_sample),
            "question_kib_per_sample": float(question_kib_per_sample),
            "total_kib_per_sample": float(total_kib_per_sample),
            "visual_reduction_percent": float(visual_reduction_percent), "quantization_mse": float(quantization_mse), }
        return (quantized_tokens, stats,)

class FrozenFedLiteClient(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        self.quantizer = (FedLiteQuantizer(q=FEDLITE_Q, r=FEDLITE_R, l=FEDLITE_L, kmeans_iters=KMEANS_ITERS, ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False

    @torch.no_grad()
    def forward(self, images, questions, ):
        self.vision_encoder.eval()
        self.question_encoder.eval()
        device = (images.device)
        visual_tokens = (self.vision_encoder(images))
        question_embedding = (self.question_encoder(questions, device, ))
        (quantized_visual_tokens, communication_stats,) = (self.quantizer(visual_tokens))
        return (quantized_visual_tokens, question_embedding, communication_stats,)


# ============================================================
# SERVER
# ============================================================
class FedLiteServerVQA(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.visual_dropout = (nn.Dropout(REPRESENTATION_DROPOUT))
        self.question_dropout = (nn.Dropout(REPRESENTATION_DROPOUT))
        self.vqa_model = (ServerVQAModel(visual_dim=384, question_dim=QUESTION_DIM, hidden_dim=SERVER_HIDDEN_DIM,
                                         num_classes=NUM_CLASSES, ))

    def forward(self, visual_tokens, question_embedding, ):
        visual_tokens = (self.visual_dropout(visual_tokens))
        question_embedding = (self.question_dropout(question_embedding))
        return self.vqa_model(visual_tokens, question_embedding, )

class CommunicationMeter:
    def __init__(self, ):
        self.samples = 0
        self.visual_kib_sum = 0.0
        self.total_kib_sum = 0.0
        self.compression_sum = 0.0
        self.quantization_mse_sum = 0.0

    def update(self, stats, ):
        batch_size = int(stats["batch_size"])
        self.samples += (batch_size)
        self.visual_kib_sum += (stats["visual_kib_per_sample"] * batch_size)
        self.total_kib_sum += (stats["total_kib_per_sample"] * batch_size)
        self.compression_sum += (stats["compression_ratio"] * batch_size)
        self.quantization_mse_sum += (stats["quantization_mse"] * batch_size)

    def averages(self, ):
        denominator = max(self.samples, 1, )
        visual_kib = (self.visual_kib_sum / denominator)
        total_kib = (self.total_kib_sum / denominator)
        compression_ratio = (self.compression_sum / denominator)
        quantization_mse = (self.quantization_mse_sum / denominator)
        visual_reduction = (1.0 - visual_kib / 294.0) * 100.0
        return {"visual_kib_per_sample": float(visual_kib), "total_kib_per_sample": float(total_kib),
            "compression_ratio": float(compression_ratio), "visual_reduction_percent": float(visual_reduction),
            "quantization_mse": float(quantization_mse), }

def calculate_balanced_accuracy(labels, predictions, ):
    labels = np.asarray(labels, dtype=np.int64, )
    predictions = np.asarray(predictions, dtype=np.int64, )
    recalls = []
    for cls in [0, 1, ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            continue
        recalls.append(float((predictions[mask] == cls).mean()))
    if not recalls:
        return 0.0
    return float(np.mean(recalls))

def build_client_loaders(dataset, client_indices, shuffle, seed, ):
    loaders = {}
    for client_number, client in enumerate(CLIENT_ORDER):
        subset = (DatasetSubset(dataset, client_indices[client], ))
        generator = None
        if shuffle:
            generator = (make_generator(int(seed) + client_number * 10000))
        loaders[client] = (
            DataLoader(subset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS, collate_fn=collate,
                       drop_last=False, generator=generator, ))
    return loaders

def build_full_loader(dataset, ):
    return DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate,
                      drop_last=False, )

def train_local_client(global_server, frozen_client, dataloader, device, client_seed, ):
    torch.manual_seed(int(client_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(client_seed))
    local_server = copy.deepcopy(global_server).to(device)
    local_server.train()
    optimizer = (torch.optim.AdamW(local_server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, ))
    criterion = (nn.CrossEntropyLoss())
    communication_meter = (CommunicationMeter())
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for local_epoch in range(LOCAL_EPOCHS):
        for batch in dataloader:
            images = (batch["image"].to(device, non_blocking=True, ))
            labels = (batch["label"].to(device, non_blocking=True, ))
            questions = (batch["question"])
            with torch.no_grad():
                (z_quantized, question_embedding, communication_stats,) = (frozen_client(images, questions, ))
            logits = (local_server(z_quantized, question_embedding, ))
            loss = (criterion(logits, labels, ))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_server.parameters(), max_norm=5.0, )
            optimizer.step()
            batch_size = int(labels.size(0))
            total_loss += (float(loss.item()) * batch_size)
            predictions = (logits.argmax(dim=1))
            total_correct += int((predictions == labels).sum().item())
            total_samples += (batch_size)
            communication_meter.update(communication_stats)
    metrics = {"loss": total_loss / max(total_samples, 1, ), "accuracy": total_correct / max(total_samples, 1, ),
        "communication": communication_meter.averages(), }
    local_state_cpu = {key: value.detach().cpu().clone() for key, value in local_server.state_dict().items()}
    del optimizer
    del local_server
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (local_state_cpu, metrics,)

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    if not local_state_dicts:
        raise RuntimeError("No local models for FedAvg.")
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero samples.")
    global_state = {}
    reference_state = (local_state_dicts[0])
    for key in reference_state.keys():
        first_tensor = (reference_state[key])
        if not torch.is_floating_point(first_tensor):
            global_state[key] = (first_tensor.clone())
            continue
        averaged = torch.zeros_like(first_tensor)
        for (state, count,) in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(count) / total_samples)
            averaged += (state[key] * weight)
        global_state[key] = averaged
    return global_state

@torch.no_grad()
def evaluate(server, frozen_client, dataloader, device, ):
    server.eval()
    criterion = (nn.CrossEntropyLoss())
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    predictions_all = []
    communication_meter = (CommunicationMeter())
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (z_quantized, question_embedding, communication_stats,) = frozen_client(images, questions, )
        logits = (server(z_quantized, question_embedding, ))
        loss = (criterion(logits, labels, ))
        predictions = (logits.argmax(dim=1))
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_samples += (batch_size)
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(predictions.detach().cpu().tolist())
        communication_meter.update(communication_stats)
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    predictions_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == predictions_np).mean())
    balanced_accuracy = (calculate_balanced_accuracy(labels_np, predictions_np, ))
    return {"loss": total_loss / max(total_samples, 1, ), "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy), "communication": communication_meter.averages(), }

def evaluate_clients(server, frozen_client, dataset, client_indices, device, ):
    loaders = (build_client_loaders(dataset=dataset, client_indices=client_indices, shuffle=False, seed=0, ))
    results = {}
    for client in CLIENT_ORDER:
        results[client] = evaluate(server=server, frozen_client=frozen_client, dataloader=loaders[client],
                                   device=device, )
    return results

def run_one_seed(seed, train_dataset, train_indices, val_dataset, val_indices, test_dataset, test_indices, device, ):
    print("\n\n" + "#" * 90)
    print(f"VQA-RAD FEDLITE SPLITFED "
          f"| SEED {seed}")
    print("#" * 90)
    set_seed(seed)
    # FROZEN CLIENT ENCODERS
    frozen_client = (FrozenFedLiteClient().to(device))
    frozen_client.eval()
    # FRESH GLOBAL SERVER
    global_server = (FedLiteServerVQA().to(device))
    # CLIENT TRAIN LOADERS
    train_loaders = (
        build_client_loaders(dataset=train_dataset, client_indices=train_indices, shuffle=True, seed=seed, ))
    val_loader = (build_full_loader(val_dataset))
    test_loader = (build_full_loader(test_dataset))
    client_train_sizes = {client: len(train_indices[client]) for client in CLIENT_ORDER}
    checkpoint_path = (OUTPUT_DIR / (f"fedlite_splitfed_vqarad_"
                                     f"q{FEDLITE_Q}_"
                                     f"R{FEDLITE_R}_"
                                     f"L{FEDLITE_L}_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = (-1.0)
    best_val_loss = (float("inf"))
    best_round = (-1)
    history = []
    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 80)
        print(f"SEED {seed} | "
              f"ROUND "
              f"{round_idx}/"
              f"{NUM_ROUNDS}")
        print("=" * 80)
        local_states = []
        local_counts = []
        round_client_metrics = {}
        for client_number, client in enumerate(CLIENT_ORDER):
            print(f"\nClient {client}")
            client_seed = (int(seed) + round_idx * 100 + client_number)
            (local_state, local_metrics,) = (
                train_local_client(global_server=global_server, frozen_client=frozen_client,
                                   dataloader=train_loaders[client], device=device, client_seed=client_seed, ))
            local_states.append(local_state)
            local_counts.append(client_train_sizes[client])
            round_client_metrics[client] = (local_metrics)
            print(f"  Samples           : "
                  f"{client_train_sizes[client]}")
            print(f"  Local loss        : "
                  f"{local_metrics['loss']:.4f}")
            print(f"  Local accuracy    : "
                  f"{local_metrics['accuracy']:.4f}")
            print(f"  Visual KiB/sample : "
                  f"{local_metrics['communication']['visual_kib_per_sample']:.4f}")
            print(f"  Total KiB/sample  : "
                  f"{local_metrics['communication']['total_kib_per_sample']:.4f}")
        averaged_state_cpu = (weighted_fedavg(local_state_dicts=local_states, local_sample_counts=local_counts, ))
        averaged_state_device = {key: value.to(device) for key, value in averaged_state_cpu.items()}
        global_server.load_state_dict(averaged_state_device, strict=True, )
        val_metrics = (
            evaluate(server=global_server, frozen_client=frozen_client, dataloader=val_loader, device=device, ))
        print("\nGlobal validation:")
        print(f"  Loss              : "
              f"{val_metrics['loss']:.4f}")
        print(f"  Accuracy          : "
              f"{val_metrics['accuracy']:.4f}")
        print(f"  Balanced Accuracy : "
              f"{val_metrics['balanced_accuracy']:.4f}")
        print(f"  Visual KiB/sample : "
              f"{val_metrics['communication']['visual_kib_per_sample']:.4f}")
        print(f"  Total KiB/sample  : "
              f"{val_metrics['communication']['total_kib_per_sample']:.4f}")
        history.append({"round": int(round_idx), "validation": val_metrics, "clients": round_client_metrics, })
        improved = False
        if (val_metrics["accuracy"] > best_val_accuracy + 1e-8):
            improved = True
        elif (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-8 and val_metrics["loss"] < best_val_loss):
            improved = True
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_idx)
            torch.save({"dataset": "VQA-RAD", "method": "FedLite-style SplitFed", "seed": int(seed),
                "split_seed": int(SPLIT_SEED), "client_partition_seed": int(CLIENT_PARTITION_SEED),
                "best_round": int(best_round), "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss), "global_server_state_dict": global_server.state_dict(),
                "num_rounds": int(NUM_ROUNDS), "local_epochs": int(LOCAL_EPOCHS), "batch_size": int(BATCH_SIZE),
                "learning_rate": float(LEARNING_RATE), "weight_decay": float(WEIGHT_DECAY), "fedlite_q": int(FEDLITE_Q),
                "fedlite_R": int(FEDLITE_R), "fedlite_L": int(FEDLITE_L), "kmeans_iters": int(KMEANS_ITERS),
                "client_train_sizes": client_train_sizes, }, str(checkpoint_path), )
            print(f"\n>>> Best global round "
                  f"updated: {best_round}")
        del local_states
        del averaged_state_cpu
        del averaged_state_device
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    checkpoint = (torch.load(str(checkpoint_path), map_location=device, ))
    global_server.load_state_dict(checkpoint["global_server_state_dict"], strict=True, )
    final_val_metrics = (
        evaluate(server=global_server, frozen_client=frozen_client, dataloader=val_loader, device=device, ))
    test_metrics = (
        evaluate(server=global_server, frozen_client=frozen_client, dataloader=test_loader, device=device, ))
    client_test_metrics = (evaluate_clients(server=global_server, frozen_client=frozen_client, dataset=test_dataset,
                                            client_indices=test_indices, device=device, ))
    result = {"seed": int(seed), "best_round": int(best_round), "val_accuracy": float(final_val_metrics["accuracy"]),
        "val_balanced_accuracy": float(final_val_metrics["balanced_accuracy"]),
        "test_loss": float(test_metrics["loss"]), "test_accuracy": float(test_metrics["accuracy"]),
        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "C1_test_accuracy": float(client_test_metrics["C1"]["accuracy"]),
        "C2_test_accuracy": float(client_test_metrics["C2"]["accuracy"]),
        "C3_test_accuracy": float(client_test_metrics["C3"]["accuracy"]),
        "visual_kib_per_sample": float(test_metrics["communication"]["visual_kib_per_sample"]),
        "total_kib_per_sample": float(test_metrics["communication"]["total_kib_per_sample"]),
        "compression_ratio": float(test_metrics["communication"]["compression_ratio"]),
        "visual_reduction_percent": float(test_metrics["communication"]["visual_reduction_percent"]),
        "quantization_mse": float(test_metrics["communication"]["quantization_mse"]),
        "checkpoint": str(checkpoint_path), "history": history, }
    print("\n" + "=" * 80)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 80)
    print(f"Best round             : "
          f"{best_round}")
    print(f"Validation Accuracy    : "
          f"{result['val_accuracy']:.4f}")
    print(f"Test Accuracy          : "
          f"{result['test_accuracy']:.4f}")
    print(f"Test Balanced Accuracy : "
          f"{result['test_balanced_accuracy']:.4f}")
    print(f"C1 Test Accuracy       : "
          f"{result['C1_test_accuracy']:.4f}")
    print(f"C2 Test Accuracy       : "
          f"{result['C2_test_accuracy']:.4f}")
    print(f"C3 Test Accuracy       : "
          f"{result['C3_test_accuracy']:.4f}")
    print(f"Visual KiB/sample      : "
          f"{result['visual_kib_per_sample']:.4f}")
    print(f"Total KiB/sample       : "
          f"{result['total_kib_per_sample']:.4f}")
    print(f"Visual reduction       : "
          f"{result['visual_reduction_percent']:.2f}%")
    print("=" * 80)
    del global_server
    del frozen_client
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values, ):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1, )) if (len(values) > 1) else 0.0
    return (mean, std,)

def save_summary_csv(summary, ):
    rows = [("Validation Accuracy", summary["val_accuracy_mean"], summary["val_accuracy_std"],),
        ("Test Accuracy", summary["test_accuracy_mean"], summary["test_accuracy_std"],),
        ("Test Balanced Accuracy", summary["test_balanced_accuracy_mean"], summary["test_balanced_accuracy_std"],),
        ("C1 Test Accuracy", summary["C1_mean"], summary["C1_std"],),
        ("C2 Test Accuracy", summary["C2_mean"], summary["C2_std"],),
        ("C3 Test Accuracy", summary["C3_mean"], summary["C3_std"],),
        ("Visual KiB/sample", summary["visual_kib_mean"], summary["visual_kib_std"],),
        ("Total KiB/sample", summary["total_kib_mean"], summary["total_kib_std"],),
        ("Visual Reduction %", summary["visual_reduction_mean"], summary["visual_reduction_std"],), ]
    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean", "Sample Std", ])
        writer.writerows(rows)

def main():
    print("\n" + "=" * 100)
    print("VQA-RAD FEDLITE-STYLE SPLITFED")
    print("=" * 100)
    print(f"Dataset split seed     : "
          f"{SPLIT_SEED}")
    print(f"Client partition seed  : "
          f"{CLIENT_PARTITION_SEED}")
    print(f"Clients                : "
          f"{CLIENT_ORDER}")
    print(f"Global rounds          : "
          f"{NUM_ROUNDS}")
    print(f"Local epochs           : "
          f"{LOCAL_EPOCHS}")
    print(f"Batch size             : "
          f"{BATCH_SIZE}")
    print(f"Learning rate          : "
          f"{LEARNING_RATE}")
    print(f"Weight decay           : "
          f"{WEIGHT_DECAY}")
    print(f"FedLite q/R/L          : "
          f"{FEDLITE_Q}/"
          f"{FEDLITE_R}/"
          f"{FEDLITE_L}")
    print(f"Training seeds         : "
          f"{RUN_SEEDS}")
    print("=" * 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA:", torch.version.cuda, )
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError("VQARAD_ROOT not found:\n"
                                f"{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError("IMAGE_FOLDER not found:\n"
                                f"{IMAGE_FOLDER}")
    records = (load_closed_vqarad_records())
    (train_records, val_records, test_records,) = (image_disjoint_split(records))
    train_dataset = (VQARadDataset(train_records))
    val_dataset = (VQARadDataset(val_records))
    test_dataset = (VQARadDataset(test_records))
    train_indices = (build_uniform_random_client_partition(num_samples=len(train_dataset), split="train", ))
    val_indices = (build_uniform_random_client_partition(num_samples=len(val_dataset), split="validation", ))
    test_indices = (build_uniform_random_client_partition(num_samples=len(test_dataset), split="test", ))
    partition_info = {"partition_seed": int(CLIENT_PARTITION_SEED), "strategy": "deterministic_uniform_random",
        "train": {client: train_indices[client] for client in CLIENT_ORDER},
        "validation": {client: val_indices[client] for client in CLIENT_ORDER},
        "test": {client: test_indices[client] for client in CLIENT_ORDER}, }
    with open(PARTITION_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(partition_info, f, indent=2, )
    all_results = []
    for (run_number, seed,) in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 100)
        print(f"RUN "
              f"{run_number}/"
              f"{NUM_SEEDS} "
              f"| TRAINING SEED = "
              f"{seed}")
        print("=" * 100)
        result = (
            run_one_seed(seed=seed, train_dataset=train_dataset, train_indices=train_indices, val_dataset=val_dataset,
                         val_indices=val_indices, test_dataset=test_dataset, test_indices=test_indices,
                         device=device, ))
        all_results.append(result)
        # Save after each completed seed.
        with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results}, f, indent=2, )

    (val_accuracy_mean, val_accuracy_std,) = mean_std([result["val_accuracy"] for result in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([result["test_accuracy"] for result in all_results])
    (test_balanced_accuracy_mean, test_balanced_accuracy_std,) = mean_std(
        [result["test_balanced_accuracy"] for result in all_results])
    (C1_mean, C1_std,) = mean_std([result["C1_test_accuracy"] for result in all_results])
    (C2_mean, C2_std,) = mean_std([result["C2_test_accuracy"] for result in all_results])
    (C3_mean, C3_std,) = mean_std([result["C3_test_accuracy"] for result in all_results])
    (visual_kib_mean, visual_kib_std,) = mean_std([result["visual_kib_per_sample"] for result in all_results])
    (total_kib_mean, total_kib_std,) = mean_std([result["total_kib_per_sample"] for result in all_results])
    (compression_ratio_mean, compression_ratio_std,) = mean_std([result["compression_ratio"] for result in all_results])
    (visual_reduction_mean, visual_reduction_std,) = mean_std(
        [result["visual_reduction_percent"] for result in all_results])
    (best_round_mean, best_round_std,) = mean_std([result["best_round"] for result in all_results])
    summary = {"num_seeds": int(NUM_SEEDS), "seeds": [int(seed) for seed in RUN_SEEDS],
        "best_round_mean": best_round_mean, "best_round_std": best_round_std, "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std, "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std, "test_balanced_accuracy_mean": test_balanced_accuracy_mean,
        "test_balanced_accuracy_std": test_balanced_accuracy_std, "C1_mean": C1_mean, "C1_std": C1_std,
        "C2_mean": C2_mean, "C2_std": C2_std, "C3_mean": C3_mean, "C3_std": C3_std, "visual_kib_mean": visual_kib_mean,
        "visual_kib_std": visual_kib_std, "total_kib_mean": total_kib_mean, "total_kib_std": total_kib_std,
        "compression_ratio_mean": compression_ratio_mean, "compression_ratio_std": compression_ratio_std,
        "visual_reduction_mean": visual_reduction_mean, "visual_reduction_std": visual_reduction_std, }

    final_output = {"experiment": ("VQA-RAD FedLite-style "
                                   "SplitFed 3-client "
                                   "uniform-random experiment"), "dataset_split_seed": int(SPLIT_SEED),
        "client_partition_seed": int(CLIENT_PARTITION_SEED),
        "client_counts": {"train": {client: len(train_indices[client]) for client in CLIENT_ORDER},
            "validation": {client: len(val_indices[client]) for client in CLIENT_ORDER},
            "test": {client: len(test_indices[client]) for client in CLIENT_ORDER}, },
        "configuration": {"global_rounds": int(NUM_ROUNDS), "local_epochs": int(LOCAL_EPOCHS),
            "batch_size": int(BATCH_SIZE), "learning_rate": float(LEARNING_RATE), "weight_decay": float(WEIGHT_DECAY),
            "server_hidden_dim": int(SERVER_HIDDEN_DIM), "representation_dropout": float(REPRESENTATION_DROPOUT),
            "fedlite_q": int(FEDLITE_Q), "fedlite_R": int(FEDLITE_R), "fedlite_L": int(FEDLITE_L),
            "kmeans_iters": int(KMEANS_ITERS), }, "runs": all_results, "summary": summary, }
    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_summary_csv(summary)

    print("\n\n" + "=" * 100)
    print("FINAL VQA-RAD FEDLITE-STYLE SPLITFED RESULTS")
    print("=" * 100)
    print("\nVal Accuracy:")
    print(f"{100.0 * val_accuracy_mean:.2f} "
          f"+/- "
          f"{100.0 * val_accuracy_std:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * test_accuracy_mean:.2f} "
          f"+/- "
          f"{100.0 * test_accuracy_std:.2f}%")
    print("\nTest Balanced Accuracy:")
    print(f"{100.0 * test_balanced_accuracy_mean:.2f} "
          f"+/- "
          f"{100.0 * test_balanced_accuracy_std:.2f}%")
    print("\nClient Test Accuracy:")
    print(f"C1 : "
          f"{100.0 * C1_mean:.2f} "
          f"+/- "
          f"{100.0 * C1_std:.2f}%")
    print(f"C2 : "
          f"{100.0 * C2_mean:.2f} "
          f"+/- "
          f"{100.0 * C2_std:.2f}%")
    print(f"C3 : "
          f"{100.0 * C3_mean:.2f} "
          f"+/- "
          f"{100.0 * C3_std:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
          f"{visual_kib_mean:.4f} "
          f"+/- "
          f"{visual_kib_std:.4f}")
    print(f"Total KiB/sample  : "
          f"{total_kib_mean:.4f} "
          f"+/- "
          f"{total_kib_std:.4f}")
    print(f"Visual reduction  : "
          f"{visual_reduction_mean:.2f}% "
          f"+/- "
          f"{visual_reduction_std:.2f}")
    print(f"Compression ratio : "
          f"{compression_ratio_mean:.2f}x "
          f"+/- "
          f"{compression_ratio_std:.2f}")
    print("\n" + "=" * 70)
    print("PAPER-READY RESULT")
    print("=" * 70)
    print("FedLite-style SplitFed Test Acc. : "
          f"{100.0 * test_accuracy_mean:.2f} "
          f"+/- "
          f"{100.0 * test_accuracy_std:.2f}%")
    print("Visual communication              : "
          f"{visual_kib_mean:.4f} KiB/sample")
    print("Total communication               : "
          f"{total_kib_mean:.4f} KiB/sample")
    print("Visual reduction                  : "
          f"{visual_reduction_mean:.2f}%")
    print("\nSaved:")
    print(RESULTS_JSON_PATH)
    print(SUMMARY_JSON_PATH)
    print(SUMMARY_CSV_PATH)
    print("=" * 100 + "\n")

if __name__ == "__main__":
    main()
