# ============================================================
# 8_BottleNetPP_SplitFed_PathVQA_10seeds.py
#
# PathVQA BOTTLENET++-STYLE SPLITFED
#
# SAME VISUAL-CLUSTER CLIENT PARTITION AS THE PREVIOUS
# PATHVQA CAUSALSPLIT-VQA / FEDLITE SPLITFED EXPERIMENTS.
#
# ------------------------------------------------------------
# DATASET
#
# Official PathVQA:
#   train
#   validation
#   test
#
# Closed YES / NO only.
#
# Expected sizes:
#   Train      = 9751
#   Validation = 3125
#   Test       = 3362
#
# ------------------------------------------------------------
# CLIENT PARTITION
#
# 1. Extract frozen ViT representation for UNIQUE train images.
# 2. Mean-pool the 196 visual tokens.
# 3. L2-normalize image embeddings.
# 4. Fit K-Means K=3 using TRAIN images only.
# 5. All QA pairs from the same image stay in the same client.
# 6. Validation/test images are assigned to nearest TRAIN
#    centroid.
#
# Expected QA counts:
#
#                Train   Validation   Test
# Client-1        4780      1540      1587
# Client-2        3615      1151      1334
# Client-3        1356       434       441
#
# ------------------------------------------------------------
# SPLITFED
#
# Global rounds = 8
# Local epochs  = 5
# Weighted FedAvg
#
# Training:
#   batch size    = 8
#   LR            = 2e-4
#   weight decay  = 1e-4
#   hidden dim    = 384
#   loss          = CE
#
# Seeds:
#   42 ... 51
#
# ------------------------------------------------------------
# BOTTLENET++
#
# CLIENT SIDE:
#
# image
#   |
# Frozen ViT-S/16
#   |
# Z_full [B,196,384]
#   |
# reshape
#   v
# [B,384,14,14]
#   |
# Conv2d(384 -> 8, kernel=2, stride=2)
# BatchNorm2d
# Sigmoid
#   |
#   v
# [B,8,7,7]
#
#       >>> SPLIT POINT <<<
#
# Transmit:
#   visual activation [B,8,7,7]
#   question embedding [B,768]
#
# SERVER SIDE:
#
# [B,8,7,7]
#   |
# ConvTranspose2d(8 -> 384, kernel=2, stride=2)
# BatchNorm2d
# ReLU
#   |
# [B,384,14,14]
#   |
# reshape
#   v
# [B,196,384]
#   |
# ServerVQAModel + q
#   |
# Yes / No
#
# ------------------------------------------------------------
# COMMUNICATION
#
# BottleNet++:
#
#   8 * 7 * 7 = 392 float32 values
#
# Visual:
#   392 * 4 / 1024
#   = 1.53125 KiB/sample
#
# Question:
#   768 * 4 / 1024
#   = 3.00 KiB/sample
#
# Total:
#   = 4.53125 KiB/sample
#
# CausalSplit-VQA K=1:
#   visual = 1.50 KiB
#   total  = 4.50 KiB
#
# Thus BottleNet++ is approximately communication-matched.
#
# ------------------------------------------------------------
# Frozen:
#   ViT
#   DistilBERT
#
# Federated trainable components:
#   BottleNet++ encoder
#   BottleNet++ decoder
#   Server VQA model
#
# NOTE:
# This is a BottleNet++-STYLE reliable-channel baseline.
# An identity communication channel is used to isolate learned
# activation compression.

import sys
import json
import csv
import gc
import random
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (Dataset, DataLoader, )
from torchvision import transforms
from datasets import load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )

PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")

IMAGE_SIZE = 224
GRID_SIZE = 14
NUM_PATCH_TOKENS = 196
VISUAL_DIM = 384
QUESTION_DIM = 768
NUM_CLASSES = 2
CLIENT_ORDER = ["Client-1", "Client-2", "Client-3", ]
NUM_CLIENTS = 3
PARTITION_SEED = 42
EXPECTED_CLIENT_COUNTS = {
    "train": {"Client-1": 4780, "Client-2": 3615, "Client-3": 1356, },
    "validation": {"Client-1": 1540, "Client-2": 1151, "Client-3": 434, },
    "test": {"Client-1": 1587, "Client-2": 1334, "Client-3": 441, }, }

NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
BOTTLENECK_CHANNELS = 8
BOTTLENECK_KERNEL_SIZE = 2
BOTTLENECK_STRIDE = 2
BOTTLENECK_HEIGHT = 7
BOTTLENECK_WIDTH = 7
BOTTLENECK_VALUES = (BOTTLENECK_CHANNELS * BOTTLENECK_HEIGHT * BOTTLENECK_WIDTH)
BYTES_PER_FLOAT = 4
VISUAL_KIB_PER_SAMPLE = (BOTTLENECK_VALUES * BYTES_PER_FLOAT / 1024.0)
QUESTION_KIB_PER_SAMPLE = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
TOTAL_KIB_PER_SAMPLE = (VISUAL_KIB_PER_SAMPLE + QUESTION_KIB_PER_SAMPLE)
FULL_VISUAL_KIB_PER_SAMPLE = (NUM_PATCH_TOKENS * VISUAL_DIM * BYTES_PER_FLOAT / 1024.0)
VISUAL_REDUCTION_PERCENT = (1.0 - VISUAL_KIB_PER_SAMPLE / FULL_VISUAL_KIB_PER_SAMPLE) * 100.0
PARTITION_KMEANS_MAX_ITER = 100
PARTITION_KMEANS_TOL = 1e-6
RUN_SEEDS = list(range(42, 52, ))
OUTPUT_DIR = (PROJECT_ROOT / "bottlenetpp_splitfed_pathvqa_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON = (OUTPUT_DIR / "bottlenetpp_splitfed_pathvqa_all_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "bottlenetpp_splitfed_pathvqa_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "bottlenetpp_splitfed_pathvqa_summary.csv")
PARTITION_JSON = (OUTPUT_DIR / "pathvqa_visual_3client_partition.json")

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

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE,)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
                         std=[0.229, 0.224, 0.225, ], ), ])

class PathVQADataset(Dataset):
    def __init__(self, dataset_dict, split, transform=None, ):
        super().__init__()
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
                             f"Available: "
                             f"{list(dataset_dict.keys())}")
        self.dataset = (dataset_dict[split])
        self.split = split
        self.transform = transform
        required = {"image", "question", "answer", }
        missing = (required - set(self.dataset.column_names))
        if missing:
            raise KeyError(f"Missing columns: "
                           f"{sorted(missing)}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for source_index, answer in enumerate(self.dataset["answer"]):
            normalized = (self.normalize_answer(answer))
            if normalized == "yes":
                self.indices.append(source_index)
                self.labels.append(1)
                yes_count += 1
            elif normalized == "no":
                self.indices.append(source_index)
                self.labels.append(0)
                no_count += 1
        print(f"\nPathVQA {split}")
        print(f"Original QA pairs : "
              f"{len(self.dataset):,}")
        print(f"Yes/No QA pairs   : "
              f"{len(self.indices):,}")
        print(f"YES               : "
              f"{yes_count:,}")
        print(f"NO                : "
              f"{no_count:,}")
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
    def stable_image_id(pil_image, ):
        filename = getattr(pil_image, "filename", None, )
        if filename:
            return (Path(filename).name)
        # Hugging Face images do not always retain filename.
        # Hash a resized RGB image to obtain deterministic ID.
        small = (pil_image.convert("RGB").resize((64, 64,)))
        arr = np.asarray(small, dtype=np.uint8, )
        digest = (hashlib.md5(arr.tobytes()).hexdigest())
        return (f"pathvqa_{digest}")
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        source_index = (self.indices[index])
        sample = (self.dataset[source_index])
        pil_image = (sample["image"].convert("RGB"))
        image_id = (self.stable_image_id(pil_image))
        image = pil_image
        if self.transform is not None:
            image = (self.transform(image))
        question = (str(sample["question"]).strip())
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {
            "image": image,
            "question": question,
            "label": label,
            "image_id": image_id,
            "source_index": int(source_index),
            "dataset_index": int(index), }

class ClientAnnotatedDataset(Dataset):
    def __init__(self, base_dataset, ):
        self.base_dataset = (base_dataset)
        self.labels = torch.tensor(base_dataset.labels, dtype=torch.long, )
        self.client_labels = [None for _ in range(len(base_dataset))]
        self.image_ids = [None for _ in range(len(base_dataset))]
    def __len__(self):
        return len(self.base_dataset)
    def __getitem__(self, index, ):
        sample = dict(self.base_dataset[index])
        sample["client"] = (self.client_labels[index])
        return sample

class DatasetSubset(Dataset):
    def __init__(self, parent, indices, ):
        self.parent = parent
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        return (self.parent[self.indices[index]])

def collate_fn(batch):
    return {
        "image": torch.stack([x["image"] for x in batch]),
        "question": [x["question"] for x in batch],
        "label": torch.stack([x["label"] for x in batch]).long(),
        "image_id": [x["image_id"] for x in batch],
        "client": [x.get("client", None, ) for x in batch], }

def build_pathvqa_split(dataset_dict, split, ):
    base = (PathVQADataset(dataset_dict=dataset_dict,
                           split=split,
                           transform=IMAGE_TRANSFORM, ))
    dataset = (ClientAnnotatedDataset(base))
    print(f"\nCollecting image IDs "
          f"for {split}...")
    for index in range(len(dataset)):
        sample = (dataset.base_dataset[index])
        dataset.image_ids[index] = (str(sample["image_id"]))
    return dataset

def keep_patch_tokens_only(z):
    if z.ndim != 3:
        raise RuntimeError(f"Expected [B,N,D], "
                           f"got {tuple(z.shape)}")
    if z.size(1) == 196:
        return z
    if z.size(1) == 197:
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196/197 tokens; "
                       f"got {z.size(1)}")

class FrozenPartitionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
                                                   pretrained=True, ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
    @torch.no_grad()
    def forward(self, images, ):
        self.vision_encoder.eval()
        z = (self.vision_encoder(images))
        z = (keep_patch_tokens_only(z))
        embedding = (z.mean(dim=1))
        embedding = F.normalize(embedding, p=2, dim=-1, )
        return embedding

@torch.no_grad()
def extract_unique_image_embeddings(dataset, encoder, device, ):
    loader = DataLoader(dataset,
                        batch_size=FEATURE_BATCH_SIZE,
                        shuffle=False,
                        num_workers=NUM_WORKERS,
                        collate_fn=collate_fn,
                        pin_memory=torch.cuda.is_available(),
                        drop_last=False, )
    sums = {}
    counts = {}
    print("\nExtracting unique-image "
          "ViT embeddings...")
    for batch_index, batch in enumerate(loader):
        images = (batch["image"].to(device, non_blocking=True, ))
        image_ids = (batch["image_id"])
        embeddings = (encoder(images).detach().cpu())
        for row_index, image_id in enumerate(image_ids):
            embedding = (embeddings[row_index].float())
            if image_id not in sums:
                sums[image_id] = (embedding.clone())
                counts[image_id] = 1
            else:
                sums[image_id] += embedding
                counts[image_id] += 1
        if (batch_index + 1) % 100 == 0:
            print(f"  processed "
                  f"{min((batch_index + 1) * FEATURE_BATCH_SIZE, len(dataset))}"
                  f"/{len(dataset)}")
    image_ids = sorted(sums.keys())
    matrix = torch.stack([
        sums[image_id] / float(counts[image_id])
        for image_id in image_ids
    ], dim=0, )
    matrix = F.normalize(matrix, p=2, dim=-1, )
    return (image_ids, matrix.numpy(),)

def squared_distances(x, centroids, ):
    return ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
def initialize_kmeans_plus_plus(x, k, seed, ):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    first = int(rng.integers(0, n, ))
    centroids = [x[first].copy()]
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
    centroids = (initialize_kmeans_plus_plus(x, k, seed, ))
    previous_labels = None
    for iteration in range(PARTITION_KMEANS_MAX_ITER):
        distances = (squared_distances(x, centroids, ))
        labels = (distances.argmin(axis=1))
        # Repair empty cluster.
        for cluster in range(k):
            if not np.any(labels == cluster):
                assigned = (distances[np.arange(x.shape[0]), labels,])
                farthest = int(np.argmax(assigned))
                labels[farthest] = cluster
        new_centroids = np.zeros_like(centroids)
        for cluster in range(k):
            members = x[labels == cluster]
            new_centroids[cluster] = (members.mean(axis=0))
        norms = np.linalg.norm(new_centroids, axis=1, keepdims=True, )
        new_centroids = (new_centroids / np.maximum(norms, 1e-12, ))
        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1, )))
        same_labels = (previous_labels is not None and np.array_equal(labels, previous_labels, ))
        centroids = (new_centroids)
        if (shift <= PARTITION_KMEANS_TOL or same_labels):
            print("K-Means converged "
                  f"after {iteration + 1} iterations.")
            break
        previous_labels = (labels.copy())
    final_labels = (squared_distances(x, centroids, ).argmin(axis=1))
    return (final_labels, centroids,)

def remap_clusters_by_size(labels, centroids, ):
    counts = Counter(int(x) for x in labels.tolist())
    ordering = sorted(range(NUM_CLIENTS),
                      key=lambda cluster: (-counts[cluster], cluster,), )
    mapping = {
        old: new
        for new, old in enumerate(ordering)}
    remapped_labels = np.asarray([
        mapping[int(label)]
        for label in labels
    ], dtype=np.int64, )
    remapped_centroids = np.stack([
        centroids[old]
        for old in ordering
    ], axis=0, )
    return (remapped_labels, remapped_centroids,)

def fit_train_partition(train_dataset, encoder, device, ):
    image_ids, matrix = (extract_unique_image_embeddings(train_dataset, encoder, device, ))
    labels, centroids = (fit_kmeans(matrix, NUM_CLIENTS, PARTITION_SEED, ))
    labels, centroids = (remap_clusters_by_size(labels, centroids, ))
    mapping = {
        image_id: CLIENT_ORDER[int(label)]
        for image_id, label in zip(image_ids, labels.tolist(), )}
    return (mapping, centroids,)

def assign_clients(dataset, encoder, centroids, device, fixed_mapping=None, ):
    if fixed_mapping is not None:
        image_to_client = dict(fixed_mapping)
    else:
        image_ids, matrix = (extract_unique_image_embeddings(dataset, encoder, device, ))
        nearest = (squared_distances(matrix, centroids, ).argmin(axis=1))
        image_to_client = {
            image_id: CLIENT_ORDER[int(cluster)]
            for image_id, cluster in zip(image_ids, nearest.tolist(), )}
    client_indices = {
        client: []
        for client in CLIENT_ORDER}
    for index, image_id in enumerate(dataset.image_ids):
        client = (image_to_client[image_id])
        dataset.client_labels[index] = client
        client_indices[client].append(index)
    return (client_indices, image_to_client,)

def print_partition(split, dataset, client_indices, ):
    print("\n" + "=" * 80)
    print(f"{split.upper()} CLIENT PARTITION")
    print("=" * 80)
    image_sets = {}
    for client in CLIENT_ORDER:
        indices = (client_indices[client])
        images = {
            dataset.image_ids[index]
            for index in indices}
        image_sets[client] = images
        print(f"{client:<10} | "
              f"QA={len(indices):5d} | "
              f"Images={len(images):4d}")
        expected = (EXPECTED_CLIENT_COUNTS[split][client])
        if len(indices) != expected:
            print(f"  WARNING: expected "
                  f"{expected}")
    # Verify no same image occurs in multiple clients.
    for i in range(NUM_CLIENTS):
        for j in range(i + 1, NUM_CLIENTS):
            overlap = (image_sets[CLIENT_ORDER[i]] & image_sets[CLIENT_ORDER[j]])
            if overlap:
                raise RuntimeError("Image overlap across clients.")
    print("Image-disjoint client check: PASSED")

class BottleNetPPEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = (nn.Conv2d(in_channels=VISUAL_DIM,
                               out_channels=BOTTLENECK_CHANNELS,
                               kernel_size=BOTTLENECK_KERNEL_SIZE,
                               stride=BOTTLENECK_STRIDE,
                               padding=0,
                               bias=False, ))
        self.bn = (nn.BatchNorm2d(BOTTLENECK_CHANNELS))
        self.activation = (nn.Sigmoid())
    def forward(self, x, ):
        return self.activation(self.bn(self.conv(x)))

class BottleNetPPDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.deconv = (nn.ConvTranspose2d(in_channels=BOTTLENECK_CHANNELS,
                                          out_channels=VISUAL_DIM,
                                          kernel_size=BOTTLENECK_KERNEL_SIZE,
                                          stride=BOTTLENECK_STRIDE,
                                          padding=0,
                                          bias=False, ))
        self.bn = (nn.BatchNorm2d(VISUAL_DIM))
        self.activation = (nn.ReLU(inplace=False))
    def forward(self, x, ):
        return self.activation(self.bn(self.deconv(x)))

class BottleNetPPSplitFedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
                                                   pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        for p in (self.vision_encoder.parameters()):
            p.requires_grad = False
        for p in (self.question_encoder.parameters()):
            p.requires_grad = False
        self.bottleneck_encoder = (BottleNetPPEncoder())
        self.bottleneck_decoder = (BottleNetPPDecoder())
        self.vqa_model = (ServerVQAModel(visual_dim=VISUAL_DIM,
                                         question_dim=QUESTION_DIM,
                                         hidden_dim=SERVER_HIDDEN_DIM,
                                         num_classes=NUM_CLASSES, ))
    def forward(self, images, questions, ):
        device = (images.device)
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z_full = (self.vision_encoder(images))
            z_full = (keep_patch_tokens_only(z_full))
            q = (self.question_encoder(questions, device, ))
        batch_size = (z_full.size(0))
        spatial = (z_full.reshape(batch_size, GRID_SIZE, GRID_SIZE, VISUAL_DIM, ).permute(0, 3, 1, 2, ).contiguous())
        transmitted = (self.bottleneck_encoder(spatial))
        received = (transmitted)
        reconstructed = (self.bottleneck_decoder(received))
        z_reconstructed = (
            reconstructed.permute(0, 2, 3, 1, ).contiguous().reshape(batch_size, NUM_PATCH_TOKENS, VISUAL_DIM, ))
        logits = (self.vqa_model(z_reconstructed, q, ))
        return (logits, transmitted,)

def get_trainable_state(model, ):
    prefixes = (
        "bottleneck_encoder.",
        "bottleneck_decoder.",
        "vqa_model.",)
    state = {}
    for name, value in (model.state_dict().items()):
        if name.startswith(prefixes):
            state[name] = (value.detach().cpu().clone())
    return state
def load_trainable_state(model, state, ):
    current = (model.state_dict())
    for name, value in (state.items()):
        current[name] = (value.to(current[name].device))
    model.load_state_dict(current, strict=True, )

def weighted_fedavg(local_states, sample_counts, ):
    total = float(sum(sample_counts))
    averaged = {}
    for key in (local_states[0].keys()):
        reference = (local_states[0][key])
        # BatchNorm num_batches_tracked.
        if not torch.is_floating_point(reference):
            averaged[key] = (reference.clone())
            continue
        value = torch.zeros_like(reference)
        for state, count in zip(local_states, sample_counts, ):
            weight = (float(count) / total)
            value += (state[key] * weight)
        averaged[key] = value
    return averaged

def build_client_loaders(dataset, client_indices, shuffle, seed, ):
    loaders = {}
    for client_number, client in enumerate(CLIENT_ORDER):
        subset = (DatasetSubset(dataset, client_indices[client], ))
        generator = None
        if shuffle:
            generator = (make_generator(int(seed) + 10000 * client_number))
        loaders[client] = (DataLoader(subset,
                                      batch_size=BATCH_SIZE,
                                      shuffle=shuffle,
                                      num_workers=NUM_WORKERS,
                                      collate_fn=collate_fn,
                                      pin_memory=torch.cuda.is_available(),
                                      drop_last=False,
                                      generator=generator, ))
    return loaders
def build_full_loader(dataset, ):
    return DataLoader(dataset,
                      batch_size=EVAL_BATCH_SIZE,
                      shuffle=False,
                      num_workers=NUM_WORKERS,
                      collate_fn=collate_fn,
                      pin_memory=torch.cuda.is_available(),
                      drop_last=False, )

def train_local_client(global_state, dataloader, device, client_seed, ):
    set_seed(client_seed)
    local_model = (BottleNetPPSplitFedModel().to(device))
    load_trainable_state(local_model, global_state, )
    trainable_parameters = [
        p
        for p in local_model.parameters()
        if p.requires_grad]
    optimizer = (torch.optim.AdamW(trainable_parameters,
                                   lr=LEARNING_RATE,
                                   weight_decay=WEIGHT_DECAY, ))
    criterion = (nn.CrossEntropyLoss())
    local_model.train()
    local_model.vision_encoder.eval()
    local_model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for local_epoch in range(LOCAL_EPOCHS):
        for batch in dataloader:
            images = (batch["image"].to(device, non_blocking=True, ))
            labels = (batch["label"].to(device, non_blocking=True, ))
            questions = (batch["question"])
            (logits, _,) = (local_model(images, questions, ))
            loss = (criterion(logits, labels, ))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = int(labels.size(0))
            total_loss += (float(loss.item()) * batch_size)
            prediction = (logits.argmax(dim=1))
            total_correct += int((prediction == labels).sum().item())
            total_samples += (batch_size)
    state = (get_trainable_state(local_model))
    metrics = {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ), }
    del local_model
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (state, metrics,)

@torch.no_grad()
def evaluate(model, loader, device, ):
    model.eval()
    criterion = (nn.CrossEntropyLoss())
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    yes_correct = 0
    yes_total = 0
    no_correct = 0
    no_total = 0
    for batch in loader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _,) = (model(images, questions, ))
        loss = (criterion(logits, labels, ))
        prediction = (logits.argmax(dim=1))
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((prediction == labels).sum().item())
        total_samples += (batch_size)
        yes_mask = (labels == 1)
        no_mask = (labels == 0)
        yes_total += int(yes_mask.sum().item())
        no_total += int(no_mask.sum().item())
        if yes_mask.any():
            yes_correct += int((prediction[yes_mask] == labels[yes_mask]).sum().item())
        if no_mask.any():
            no_correct += int((prediction[no_mask] == labels[no_mask]).sum().item())
    accuracy = (total_correct / max(total_samples, 1, ))
    yes_accuracy = (yes_correct / yes_total if yes_total > 0 else 0.0)
    no_accuracy = (no_correct / no_total if no_total > 0 else 0.0)
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "YES_accuracy": float(yes_accuracy),
        "NO_accuracy": float(no_accuracy), }
def evaluate_clients(model, dataset, client_indices, device, ):
    loaders = (build_client_loaders(dataset, client_indices, shuffle=False, seed=0, ))
    results = {}
    for client in CLIENT_ORDER:
        results[client] = (evaluate(model, loaders[client], device, ))
    return results
def run_one_seed(seed, train_dataset, train_indices, val_dataset, val_indices, test_dataset, test_indices, device, ):
    print("\n\n" + "#" * 100)
    print(f"PATHVQA BOTTLENET++ "
          f"SPLITFED | SEED {seed}")
    print("#" * 100)
    set_seed(seed)
    global_model = (BottleNetPPSplitFedModel().to(device))
    global_state = (get_trainable_state(global_model))
    train_loaders = (build_client_loaders(train_dataset, train_indices, shuffle=True, seed=seed, ))
    val_loader = (build_full_loader(val_dataset))
    test_loader = (build_full_loader(test_dataset))
    client_train_sizes = {
        client: len(train_indices[client])
        for client in CLIENT_ORDER}
    checkpoint_path = (OUTPUT_DIR / ("bottlenetpp_splitfed_pathvqa_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    history = []
    for round_index in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 90)
        print(f"SEED {seed} | "
              f"GLOBAL ROUND "
              f"{round_index}/"
              f"{NUM_ROUNDS}")
        print("=" * 90)
        local_states = []
        local_counts = []
        local_metrics = {}
        for client_number, client in enumerate(CLIENT_ORDER):
            print(f"\nTraining "
                  f"{client}")
            client_seed = (int(seed) + round_index * 100 + client_number)
            (local_state, metrics,) = (train_local_client(global_state=global_state,
                                                          dataloader=train_loaders[client],
                                                          device=device,
                                                          client_seed=client_seed, ))
            local_states.append(local_state)
            local_counts.append(client_train_sizes[client])
            local_metrics[client] = metrics
            print(f"  Samples        : "
                  f"{client_train_sizes[client]}")
            print(f"  Local loss     : "
                  f"{metrics['loss']:.4f}")
            print(f"  Local accuracy : "
                  f"{metrics['accuracy']:.4f}")
        global_state = (weighted_fedavg(local_states=local_states,
                                        sample_counts=local_counts, ))
        load_trainable_state(global_model, global_state, )
        val_metrics = (evaluate(global_model, val_loader, device, ))
        print("\nGlobal validation:")
        print(f"  Loss              : "
              f"{val_metrics['loss']:.4f}")
        print(f"  Accuracy          : "
              f"{val_metrics['accuracy']:.4f}")
        print(f"  Balanced Accuracy : "
              f"{val_metrics['balanced_accuracy']:.4f}")
        history.append({
            "round": int(round_index),
            "validation_loss": float(val_metrics["loss"]),
            "validation_accuracy": float(val_metrics["accuracy"]),
            "validation_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "client_training": local_metrics, })
        # ----------------------------------------------------
        # PathVQA selection:
        # primary   = validation accuracy
        # tie-break = lower validation loss
        # ----------------------------------------------------
        improved = (val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        tied_better_loss = (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12
                            and
                            val_metrics["loss"] < best_val_loss)
        if (improved or tied_better_loss):
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_index)
            torch.save({
                "dataset": "PathVQA",
                "method": ("BottleNet++-style "
                           "SplitFed"),
                "seed": int(seed),
                "partition_seed": int(PARTITION_SEED),
                "best_round": int(best_round),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "global_trainable_state": global_state,
                "configuration": {
                    "rounds": NUM_ROUNDS,
                    "local_epochs": LOCAL_EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "hidden_dim": SERVER_HIDDEN_DIM,
                    "bottleneck_channels": BOTTLENECK_CHANNELS,
                    "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
                    "compressed_values": BOTTLENECK_VALUES,
                    "visual_kib": VISUAL_KIB_PER_SAMPLE,
                    "total_kib": TOTAL_KIB_PER_SAMPLE, }, },
                str(checkpoint_path), )
            print(f"\n>>> New best global "
                  f"round: {best_round}")
        del local_states
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    checkpoint = torch.load(str(checkpoint_path),
                            map_location="cpu", )
    load_trainable_state(global_model, checkpoint["global_trainable_state"], )
    final_val = (evaluate(global_model, val_loader, device, ))
    final_test = (evaluate(global_model, test_loader, device, ))
    client_test = (evaluate_clients(global_model, test_dataset, test_indices, device, ))
    result = {
        "seed": int(seed),
        "best_round": int(best_round),
        "validation_loss": float(final_val["loss"]),
        "validation_accuracy": float(final_val["accuracy"]),
        "validation_balanced_accuracy": float(final_val["balanced_accuracy"]),
        "test_loss": float(final_test["loss"]),
        "test_accuracy": float(final_test["accuracy"]),
        "test_balanced_accuracy": float(final_test["balanced_accuracy"]),
        "Client-1_test_accuracy": float(client_test["Client-1"]["accuracy"]),
        "Client-2_test_accuracy": float(client_test["Client-2"]["accuracy"]),
        "Client-3_test_accuracy": float(client_test["Client-3"]["accuracy"]),
        "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT),
        "checkpoint": str(checkpoint_path),
        "history": history, }
    print("\n" + "=" * 90)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 90)
    print(f"Best round             : "
          f"{best_round}")
    print(f"Validation Accuracy    : "
          f"{result['validation_accuracy']:.4f}")
    print(f"Test Accuracy          : "
          f"{result['test_accuracy']:.4f}")
    print(f"Client-1 Test Acc.     : "
          f"{result['Client-1_test_accuracy']:.4f}")
    print(f"Client-2 Test Acc.     : "
          f"{result['Client-2_test_accuracy']:.4f}")
    print(f"Client-3 Test Acc.     : "
          f"{result['Client-3_test_accuracy']:.4f}")
    print(f"Visual KiB/sample      : "
          f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample       : "
          f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction       : "
          f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    del global_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    if len(values) > 1:
        std = float(np.std(values, ddof=1, ))
    else:
        std = 0.0
    return (mean, std,)

def build_summary(all_results, ):
    metrics = [
        "validation_accuracy",
        "validation_balanced_accuracy",
        "test_accuracy",
        "test_balanced_accuracy",
        "Client-1_test_accuracy",
        "Client-2_test_accuracy",
        "Client-3_test_accuracy", ]
    summary = {
        "experiment": ("PathVQA BottleNet++-style "
                       "SplitFed 10 seeds"),
        "num_seeds": len(RUN_SEEDS),
        "seeds": RUN_SEEDS,
        "partition_seed": PARTITION_SEED,
        "communication": {
            "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
            "compressed_values": BOTTLENECK_VALUES,
            "visual_kib_per_sample": VISUAL_KIB_PER_SAMPLE,
            "question_kib_per_sample": QUESTION_KIB_PER_SAMPLE,
            "total_kib_per_sample": TOTAL_KIB_PER_SAMPLE,
            "visual_reduction_percent": VISUAL_REDUCTION_PERCENT, },
        "training": {
            "rounds": NUM_ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "hidden_dim": SERVER_HIDDEN_DIM, }, }
    for metric in metrics:
        values = [
            result[metric]
            for result in all_results]
        mean_value, std_value = (mean_std(values))
        summary[metric] = {
            "mean": mean_value,
            "std": std_value,
            "values": values, }
    best_rounds = [
        result["best_round"]
        for result in all_results]
    (best_round_mean, best_round_std,) = (mean_std(best_rounds))
    summary["best_round"] = {
        "mean": best_round_mean,
        "std": best_round_std,
        "values": best_rounds, }
    return summary

def save_summary_csv(all_results, summary, ):
    fields = [
        "seed",
        "best_round",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "test_accuracy",
        "test_balanced_accuracy",
        "Client-1_test_accuracy",
        "Client-2_test_accuracy",
        "Client-3_test_accuracy",
        "visual_KiB",
        "total_KiB",
        "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for result in all_results:
            writer.writerow({
                "seed": result["seed"],
                "best_round": result["best_round"],
                "validation_accuracy": result["validation_accuracy"],
                "validation_balanced_accuracy": result["validation_balanced_accuracy"],
                "test_accuracy": result["test_accuracy"],
                "test_balanced_accuracy": result["test_balanced_accuracy"],
                "Client-1_test_accuracy": result["Client-1_test_accuracy"],
                "Client-2_test_accuracy": result["Client-2_test_accuracy"],
                "Client-3_test_accuracy": result["Client-3_test_accuracy"],
                "visual_KiB": VISUAL_KIB_PER_SAMPLE,
                "total_KiB": TOTAL_KIB_PER_SAMPLE,
                "checkpoint": result["checkpoint"], })
        writer.writerow({})
        writer.writerow({
            "seed": "MEAN",
            "validation_accuracy": summary["validation_accuracy"]["mean"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["mean"],
            "Client-1_test_accuracy": summary["Client-1_test_accuracy"]["mean"],
            "Client-2_test_accuracy": summary["Client-2_test_accuracy"]["mean"],
            "Client-3_test_accuracy": summary["Client-3_test_accuracy"]["mean"],
            "visual_KiB": VISUAL_KIB_PER_SAMPLE,
            "total_KiB": TOTAL_KIB_PER_SAMPLE, })
        writer.writerow({
            "seed": "STD",
            "validation_accuracy": summary["validation_accuracy"]["std"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["std"],
            "Client-1_test_accuracy": summary["Client-1_test_accuracy"]["std"],
            "Client-2_test_accuracy": summary["Client-2_test_accuracy"]["std"],
            "Client-3_test_accuracy": summary["Client-3_test_accuracy"]["std"], })

def main():
    print("\n" + "=" * 110)
    print("PATHVQA BOTTLENET++-STYLE "
          "SPLITFED | 10 SEEDS")
    print("=" * 110)
    print(f"PathVQA root          : "
          f"{PATHVQA_ROOT}")
    print(f"Global rounds         : "
          f"{NUM_ROUNDS}")
    print(f"Local epochs          : "
          f"{LOCAL_EPOCHS}")
    print(f"Batch size            : "
          f"{BATCH_SIZE}")
    print(f"Learning rate         : "
          f"{LEARNING_RATE}")
    print(f"Weight decay          : "
          f"{WEIGHT_DECAY}")
    print(f"Hidden dim            : "
          f"{SERVER_HIDDEN_DIM}")
    print(f"Compressed shape      : "
          f"{BOTTLENECK_CHANNELS}"
          f"x{BOTTLENECK_HEIGHT}"
          f"x{BOTTLENECK_WIDTH}")
    print(f"Compressed values     : "
          f"{BOTTLENECK_VALUES}")
    print(f"Visual KiB/sample     : "
          f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Question KiB/sample   : "
          f"{QUESTION_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample      : "
          f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction      : "
          f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print(f"Seeds                 : "
          f"{RUN_SEEDS}")
    print("=" * 110)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA:", torch.version.cuda, )

    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError(f"PATHVQA_ROOT not found:\n"
                                f"{PATHVQA_ROOT}")
    dataset_dict = (load_from_disk(str(PATHVQA_ROOT)))
    train_dataset = (build_pathvqa_split(dataset_dict, "train", ))
    val_dataset = (build_pathvqa_split(dataset_dict, "validation", ))
    test_dataset = (build_pathvqa_split(dataset_dict, "test", ))
    expected_sizes = {
        "train": 9751,
        "validation": 3125,
        "test": 3362, }
    actual_sizes = {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset), }
    print("\nDataset sizes:")
    for split in ["train", "validation", "test", ]:
        print(f"{split:<11}: "
              f"{actual_sizes[split]}")
        if (actual_sizes[split] != expected_sizes[split]):
            raise RuntimeError(f"Unexpected {split} size. "
                               f"Expected "
                               f"{expected_sizes[split]}, "
                               f"got "
                               f"{actual_sizes[split]}.")

    print("\nBuilding fixed PathVQA "
          "visual-domain partition...")
    set_seed(PARTITION_SEED)
    partition_encoder = (FrozenPartitionEncoder().to(device))
    partition_encoder.eval()
    (train_image_mapping, centroids,) = (fit_train_partition(train_dataset, partition_encoder, device, ))
    (train_indices, train_mapping,) = (
        assign_clients(train_dataset, partition_encoder, centroids, device, fixed_mapping=train_image_mapping, ))
    (val_indices, val_mapping,) = (assign_clients(val_dataset, partition_encoder, centroids, device, ))
    (test_indices, test_mapping,) = (assign_clients(test_dataset, partition_encoder, centroids, device, ))
    print_partition("train", train_dataset, train_indices, )
    print_partition("validation", val_dataset, val_indices, )
    print_partition("test", test_dataset, test_indices, )
    partition_info = {
        "partition_seed": PARTITION_SEED,
        "method": ("Frozen ViT mean-pooled "
                   "image embeddings + L2 "
                   "normalization + K-Means"),
        "train_counts": {
            client: len(train_indices[client])
            for client in CLIENT_ORDER},
        "validation_counts": {
            client: len(val_indices[client])
            for client in CLIENT_ORDER},
        "test_counts": {
            client: len(test_indices[client])
            for client in CLIENT_ORDER},
        "train_image_mapping": train_mapping,
        "validation_image_mapping": val_mapping,
        "test_image_mapping": test_mapping,
        "centroids": centroids.tolist(), }
    with open(PARTITION_JSON, "w", encoding="utf-8", ) as f:
        json.dump(partition_info, f, indent=2, )
    del partition_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    all_results = []
    for run_number, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 110)
        print(f"RUN "
              f"{run_number}/"
              f"{len(RUN_SEEDS)} "
              f"| SEED {seed}")
        print("=" * 110)
        result = (run_one_seed(seed=seed,
                               train_dataset=train_dataset,
                               train_indices=train_indices,
                               val_dataset=val_dataset,
                               val_indices=val_indices,
                               test_dataset=test_dataset,
                               test_indices=test_indices,
                               device=device, ))
        all_results.append(result)
        with open(RESULTS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({
                "completed_runs": len(all_results),
                "target_runs": len(RUN_SEEDS),
                "runs": all_results, }, f, indent=2, )
    summary = (build_summary(all_results))
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    print("\n\n" + "=" * 110)
    print("FINAL PATHVQA BOTTLENET++ "
          "SPLITFED RESULTS")
    print("=" * 110)
    print("\nValidation Accuracy:")
    print(f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * summary['test_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("\nTest Balanced Accuracy:")
    print(f"{100.0 * summary['test_balanced_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['test_balanced_accuracy']['std']:.2f}%")
    print("\nClient Test Accuracies:")
    print(f"Client-1 : "
          f"{100.0 * summary['Client-1_test_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['Client-1_test_accuracy']['std']:.2f}%")
    print(f"Client-2 : "
          f"{100.0 * summary['Client-2_test_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['Client-2_test_accuracy']['std']:.2f}%")
    print(f"Client-3 : "
          f"{100.0 * summary['Client-3_test_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['Client-3_test_accuracy']['std']:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
          f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample  : "
          f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction  : "
          f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\n" + "=" * 78)
    print("PAPER-READY RESULTS")
    print("=" * 78)
    print("BottleNet++ SplitFed Val Acc.  : "
          f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("BottleNet++ SplitFed Test Acc. : "
          f"{100.0 * summary['test_accuracy']['mean']:.2f} "
          f"+/- "
          f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("Visual communication           : "
          f"{VISUAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Total communication            : "
          f"{TOTAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Visual reduction               : "
          f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\nSaved:")
    print(RESULTS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print(PARTITION_JSON)
    print("=" * 110 + "\n")
if __name__ == "__main__":
    main()
