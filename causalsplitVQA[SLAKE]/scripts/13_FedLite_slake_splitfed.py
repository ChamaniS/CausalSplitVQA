# ============================================================
# 7_FedLite_SplitFed_SLAKE_10seeds.py
#
# SLAKE FEDLITE-STYLE SPLITFED BASELINE
# SAME CLIENT PARTITION AS:
#   - CausalSplit-VQA SplitFed
#   - SLAKE FedAvg baseline
#
# Clients:
#   Client 1 = MRI
#   Client 2 = X-Ray
#   Client 3 = Other
#
# Protocol:
#   Global rounds = 8
#   Local epochs  = 5
#   Batch size    = 8
#   LR            = 2e-4
#   Weight decay  = 1e-4
#   Hidden dim    = 384
#   Loss          = CrossEntropyLoss
#
# Multi-seed:
#   42 ... 51
#   mean +/- sample std (ddof=1)
#
# FedLite-style split:
#
#   Image
#     |
#     v
#   Frozen ViT
#     |
#     v
#   Z [B,196,384]
#     |
#     v
#   FedLite quantizer
#     |
#     | sends codebook + assignment indices
#     v
#   Quantized Z [B,196,384]
#     |
#     v
#   Local server copy
#     |
#     v
#   Yes / No
#
#   Question
#     |
#     v
#   Frozen DistilBERT
#     |
#     +-------------------------> server
#
# After local training:
#   weighted FedAvg over trainable server parameters.
#
# IMPORTANT:
#   - ViT is frozen
#   - DistilBERT is frozen
#   - FedLite quantizer has no trainable parameters
#   - only server VQA parameters are trained
#   - FedLite gradient correction is not applicable because
#     the client-side encoder is frozen.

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

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "groundedcf").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "groundedcf").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

from causalsplit.data import SlakeDataset
from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )

SLAKE_ROOT = Path(r"C:\Users\csj5\Projects\Data\Slake\SLAKE")
CLIENT_ORDER = ["MRI", "X-Ray", "Other", ]
EXPECTED_COUNTS = {
    "train": {"MRI": 430, "X-Ray": 179, "Other": 1072, },
    "validate": {"MRI": 101, "X-Ray": 61, "Other": 196, },
    "test": {"MRI": 79, "X-Ray": 55, "Other": 221, }, }
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5

BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
NUM_CLASSES = 2
# ============================================================
# FEDLITE SETTINGS
#
# ViT:
#   Z = [196,384]
#
# flattened:
#   d = 196 * 384 = 75,264
#
# q = 384
# R = 1
# L = 4
#
# ============================================================
FEDLITE_Q = 384
FEDLITE_R = 1
FEDLITE_L = 4
KMEANS_ITERS = 10
BITS_PER_FLOAT = 32
BYTES_PER_FLOAT = 4
QUESTION_DIM = 768
RUN_SEEDS = list(range(42, 52, ))
OUTPUT_DIR = (PROJECT_ROOT / "fedlite_splitfed_slake_modality_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
ALL_RUNS_JSON = (OUTPUT_DIR / "fedlite_splitfed_slake_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "fedlite_splitfed_slake_10seed_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "fedlite_splitfed_slake_10seed_summary.csv")
PARTITION_JSON = (OUTPUT_DIR / "fedlite_splitfed_slake_partition_counts.json")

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
def normalize_image_name(image_name):
    return Path(str(image_name)).name.lower()

def canonical_client_modality(raw_modality, ):
    m = normalize_text(raw_modality)
    if ("mri" in m or m == "mr"):
        return "MRI"
    if ("x-ray" in m or "xray" in m or "x ray" in m or "radiograph" in m):
        return "X-Ray"
    return "Other"

def find_split_json(slake_root, split, ):
    candidates = [Path(slake_root) / f"{split}.json"]
    if split == "validate":
        candidates += [
            Path(slake_root) / "validation.json",
            Path(slake_root) / "val.json", ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find SLAKE JSON for split '{split}'.\n" + "\n".join(str(p) for p in candidates))

def load_raw_slake_metadata(slake_root, split, ):
    json_path = find_split_json(slake_root, split, )
    with open(json_path, "r", encoding="utf-8", ) as f:
        rows = json.load(f)
    if not isinstance(rows, list, ):
        raise RuntimeError(f"Expected list in {json_path}")
    return rows
# ============================================================
# MODALITY RESOLVER
#
# SAME RESOLUTION PRECEDENCE AS PREVIOUS SLAKE CODE:
#
# 1. exact image + question
# 2. unique question-level modality
# 3. unique image-level modality
# 4. fallback Other
# ============================================================
class ModalityResolver:
    def __init__(self, raw_rows, ):
        self.by_image_question = {}
        self.by_question = defaultdict(list)
        self.by_image = defaultdict(list)
        self.raw_modality_counter = Counter()
        for row in raw_rows:
            image_name = normalize_image_name(row.get("img_name", "", ))
            question = normalize_text(row.get("question", "", ))
            modality = str(row.get("modality", "Other", ))
            self.raw_modality_counter[modality] += 1
            key = (image_name, question,)
            self.by_image_question[key] = modality
            if question:
                self.by_question[question].append(modality)
            if image_name:
                self.by_image[image_name].append(modality)
    def resolve(self, img_name, question, ):
        image_name = normalize_image_name(img_name)
        question_norm = normalize_text(question)
        key = (image_name, question_norm,)
        # 1. exact image + question
        if key in self.by_image_question:
            return self.by_image_question[key]
        # 2. unique question mapping
        question_modalities = (self.by_question.get(question_norm, [], ))
        if question_modalities:
            unique_q = set(question_modalities)
            if len(unique_q) == 1:
                return next(iter(unique_q))
        # 3. unique image mapping
        image_modalities = (self.by_image.get(image_name, [], ))
        if image_modalities:
            unique_i = set(image_modalities)
            if len(unique_i) == 1:
                return next(iter(unique_i))
        # 4. fallback
        return "Other"

def collate_fn(batch):
    return {
        "image": torch.stack([x["image"] for x in batch]),
        "question": [x["question"] for x in batch],
        "label": torch.stack([x["label"] for x in batch]).long(),
        "img_name": [str(x.get("img_name", "", )) for x in batch],
        "dataset_index": torch.tensor([int(x["dataset_index"]) for x in batch], dtype=torch.long, ),
        "modality": [str(x.get("modality", "Other", )) for x in batch], }

class ModalityAnnotatedDataset(Dataset):
    def __init__(self, base_dataset, raw_rows, ):
        self.base_dataset = (base_dataset)
        self.resolver = (ModalityResolver(raw_rows))
        self.modalities = []
        self.image_names = []
        self.questions = []
        print("\nResolving SLAKE modalities...")
        for index in range(len(self.base_dataset)):
            sample = (self.base_dataset[index])
            img_name = str(sample.get("img_name", "", ))
            question = str(sample["question"])
            raw_modality = (self.resolver.resolve(img_name, question, ))
            modality = (canonical_client_modality(raw_modality))
            self.modalities.append(modality)
            self.image_names.append(img_name)
            self.questions.append(question)
    def __len__(self):
        return len(self.base_dataset)
    def __getitem__(self, index, ):
        sample = dict(self.base_dataset[index])
        sample["dataset_index"] = int(index)
        sample["modality"] = self.modalities[index]
        if "img_name" not in sample:
            sample["img_name"] = self.image_names[index]
        return sample

class DatasetSubset(Dataset):
    def __init__(self, parent_dataset, indices, ):
        self.parent_dataset = (parent_dataset)
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        return self.parent_dataset[self.indices[index]]

def build_modality_split(split, ):
    base_dataset = SlakeDataset(slake_root=SLAKE_ROOT,
        split=split,
        english_only=True,
        closed_only=True, )
    raw_rows = (load_raw_slake_metadata(SLAKE_ROOT, split, ))
    dataset = (ModalityAnnotatedDataset(base_dataset=base_dataset,
        raw_rows=raw_rows, ))
    client_indices = {
        client: []
        for client in CLIENT_ORDER}
    for index, modality in enumerate(dataset.modalities):
        client_indices[modality].append(index)
    print("\n" + "=" * 70)
    print(f"{split.upper()} MODALITY PARTITION")
    print("=" * 70)
    for client in CLIENT_ORDER:
        count = len(client_indices[client])
        print(f"{client:<8}: "
        f"{count}")
    print(f"{'Total':<8}: "
    f"{len(dataset)}")
    total_partitioned = sum(len(client_indices[client])
                            for client in CLIENT_ORDER)
    if (total_partitioned != len(dataset)):
        raise RuntimeError("Client partition does not cover all samples.")

    if split in EXPECTED_COUNTS:
        for client in CLIENT_ORDER:
            expected = (EXPECTED_COUNTS[split][client])
            actual = len(client_indices[client])
            if actual != expected:
                print(f"WARNING: {split} {client}: "
                f"expected {expected}, "
                f"found {actual}")
    return (dataset, client_indices,)

@torch.no_grad()
def kmeans(x, num_clusters, num_iters=10, ):
    if x.ndim != 2:
        raise ValueError("kmeans expects [N,D]. "
        f"Received {tuple(x.shape)}")
    n = int(x.shape[0])
    if n <= 0:
        raise RuntimeError("Cannot cluster empty tensor.")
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
            raise ValueError(f"q={self.q} must be divisible "
            f"by R={self.r}.")
    @torch.no_grad()
    def forward(self, visual_tokens, ):
        if (visual_tokens.ndim != 3):
            raise ValueError("Expected [B,T,D].")
        (batch_size, num_tokens, feature_dim,) = visual_tokens.shape
        original_shape = (visual_tokens.shape)
        # ----------------------------------------------------
        # Flatten [B,196,384] -> [B,75264]
        # ----------------------------------------------------
        flat = (visual_tokens.reshape(batch_size, -1, ))
        d = int(flat.shape[1])
        if (d % self.q != 0):
            raise ValueError(f"d={d} must be divisible "
            f"by q={self.q}")
        subvector_dim = (d // self.q)
        # ----------------------------------------------------
        # [B,d] -> [B,q,d/q]
        # ----------------------------------------------------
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
            (centroids, assignments,) = kmeans(group_vectors,
                num_clusters=self.l,
                num_iters=self.kmeans_iters, )
            reconstructed = (centroids[assignments])
            reconstructed = (reconstructed.reshape(batch_size, subvectors_per_group, subvector_dim, ))
            quantized_subvectors[:, start:end, :] = reconstructed
            total_centroid_values += (centroids.numel())
            total_codewords += (assignments.numel())
        # ----------------------------------------------------
        # Reconstruct [B,196,384]
        # ----------------------------------------------------
        quantized_flat = (quantized_subvectors.reshape(batch_size, d, ))
        quantized_tokens = (quantized_flat.reshape(original_shape))
        original_visual_bits = (batch_size * d * BITS_PER_FLOAT)
        codebook_bits = (total_centroid_values * BITS_PER_FLOAT)
        bits_per_codeword = max(1,
            int(math.ceil(math.log2(max(self.l, 2, )))), )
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
        stats = {
            "batch_size": int(batch_size),
            "num_tokens": int(num_tokens),
            "feature_dim": int(feature_dim),
            "flat_dim": int(d),
            "q": int(self.q),
            "R": int(self.r),
            "L": int(self.l),
            "subvector_dim": int(subvector_dim),
            "codebook_bits": int(codebook_bits),
            "codeword_bits": int(codeword_bits),
            "compressed_visual_bits": int(compressed_visual_bits),
            "original_visual_bits": int(original_visual_bits),
            "compression_ratio": float(compression_ratio),
            "visual_kib_per_sample": float(visual_kib_per_sample),
            "total_kib_per_sample": float(total_kib_per_sample),
            "visual_reduction_percent": float(visual_reduction_percent),
            "quantization_mse": float(quantization_mse), }
        return (quantized_tokens, stats,)

class FrozenClientEncoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
            pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        self.quantizer = (FedLiteQuantizer(q=FEDLITE_Q,
            r=FEDLITE_R,
            l=FEDLITE_L,
            kmeans_iters=KMEANS_ITERS, ))
        for p in (self.vision_encoder.parameters()):
            p.requires_grad = False
        for p in (self.question_encoder.parameters()):
            p.requires_grad = False
    @torch.no_grad()
    def forward(self, images, questions, ):
        self.vision_encoder.eval()
        self.question_encoder.eval()
        device = (images.device)
        z = (self.vision_encoder(images))
        q = (self.question_encoder(questions, device, ))
        (z_quantized, communication_stats,) = (self.quantizer(z))
        return (z_quantized, q, communication_stats,)

def build_server():
    return ServerVQAModel(visual_dim=384,
        question_dim=QUESTION_DIM,
        hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=NUM_CLASSES, )

class CommunicationMeter:
    def __init__(self, ):
        self.samples = 0
        self.visual_kib_sum = 0.0
        self.total_kib_sum = 0.0
        self.compression_sum = 0.0
        self.quantization_mse_sum = 0.0
    def update(self, stats, ):
        n = int(stats["batch_size"])
        self.samples += n
        self.visual_kib_sum += (stats["visual_kib_per_sample"] * n)
        self.total_kib_sum += (stats["total_kib_per_sample"] * n)
        self.compression_sum += (stats["compression_ratio"] * n)
        self.quantization_mse_sum += (stats["quantization_mse"] * n)
    def averages(self, ):
        n = max(self.samples, 1, )
        visual_kib = (self.visual_kib_sum / n)
        total_kib = (self.total_kib_sum / n)
        compression_ratio = (self.compression_sum / n)
        quantization_mse = (self.quantization_mse_sum / n)
        visual_reduction = (1.0 - visual_kib / 294.0) * 100.0
        return {
            "visual_kib_per_sample": float(visual_kib),
            "total_kib_per_sample": float(total_kib),
            "compression_ratio": float(compression_ratio),
            "visual_reduction_percent": float(visual_reduction),
            "quantization_mse": float(quantization_mse), }

def build_client_loaders(dataset, client_indices, batch_size, shuffle, seed, ):
    loaders = {}
    for client_idx, client in enumerate(CLIENT_ORDER):
        subset = (DatasetSubset(dataset, client_indices[client], ))
        generator = None
        if shuffle:
            generator = (make_generator(int(seed) + 1000 * client_idx))
        loaders[client] = (DataLoader(subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn,
            drop_last=False,
            generator=generator, ))
    return loaders

def train_local_client(global_server, frozen_client, dataloader, device, ):
    local_server = copy.deepcopy(global_server).to(device)
    local_server.train()
    optimizer = (torch.optim.AdamW(local_server.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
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
                (z_quantized, q, communication_stats,) = frozen_client(images, questions, )
            logits = (local_server(z_quantized, q, ))
            loss = (criterion(logits, labels, ))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = (labels.size(0))
            total_loss += (float(loss.item()) * batch_size)
            predictions = (logits.argmax(dim=1))
            total_correct += (int((predictions == labels).sum().item()))
            total_samples += (batch_size)
            communication_meter.update(communication_stats)
    metrics = {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "communication": communication_meter.averages(), }
    return (local_server.state_dict(), metrics,)

def weighted_fedavg(local_states, client_sizes, ):
    total_samples = float(sum(client_sizes))
    if total_samples <= 0:
        raise RuntimeError("No client samples for FedAvg.")
    averaged_state = {}
    keys = (local_states[0].keys())
    for key in keys:
        reference = (local_states[0][key])

        if torch.is_floating_point(reference):
            averaged = (torch.zeros_like(reference))
            for state, size in zip(local_states, client_sizes, ):
                weight = (float(size) / total_samples)
                averaged += (state[key] * weight)
            averaged_state[key] = averaged
        else:
            averaged_state[key] = reference.clone()
    return averaged_state

@torch.no_grad()
def evaluate_server(server, frozen_client, dataloader, device, ):
    server.eval()
    criterion = (nn.CrossEntropyLoss())
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    communication_meter = (CommunicationMeter())
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (z_quantized, q, communication_stats,) = frozen_client(images, questions, )
        logits = (server(z_quantized, q, ))
        loss = (criterion(logits, labels, ))
        batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        predictions = (logits.argmax(dim=1))
        total_correct += (int((predictions == labels).sum().item()))
        total_samples += (batch_size)
        communication_meter.update(communication_stats)
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "communication": communication_meter.averages(), }

def build_full_loader(dataset, ):
    return DataLoader(dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        drop_last=False, )

def evaluate_each_client(server, frozen_client, dataset, client_indices, device, ):
    results = {}
    loaders = (build_client_loaders(dataset=dataset,
        client_indices=client_indices,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        seed=0, ))
    for client in CLIENT_ORDER:
        metrics = (evaluate_server(server, frozen_client, loaders[client], device, ))
        results[client] = metrics
    return results

def run_one_seed(seed, train_dataset, train_indices, val_dataset, val_indices, test_dataset, test_indices, device, ):
    print("\n\n" + "#" * 90)
    print(f"FEDLITE-SPLITFED SLAKE | SEED {seed}")
    print("#" * 90)
    set_seed(seed)
    frozen_client = (FrozenClientEncoder().to(device))
    frozen_client.eval()
    global_server = (build_server().to(device))
    train_loaders = (build_client_loaders(dataset=train_dataset,
        client_indices=train_indices,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed, ))
    val_loader = (build_full_loader(val_dataset))
    test_loader = (build_full_loader(test_dataset))
    client_train_sizes = {
        client: len(train_indices[client])
        for client in CLIENT_ORDER}
    checkpoint_path = (OUTPUT_DIR / (f"fedlite_splitfed_slake_"
                                     f"q{FEDLITE_Q}_"
                                     f"R{FEDLITE_R}_"
                                     f"L{FEDLITE_L}_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = (-1.0)
    best_val_loss = (float("inf"))
    best_round = (-1)
    round_history = []
    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 80)
        print(f"Seed {seed} | "
        f"Global Round "
        f"{round_idx}/{NUM_ROUNDS}")
        print("=" * 80)
        local_states = []
        local_sizes = []
        local_metrics = {}
        for client in CLIENT_ORDER:
            print(f"\nTraining client: "
            f"{client}")
            (local_state, metrics,) = (train_local_client(global_server=global_server,
                frozen_client=frozen_client,
                dataloader=train_loaders[client],
                device=device, ))
            local_states.append(local_state)
            local_sizes.append(client_train_sizes[client])
            local_metrics[client] = metrics
            print(f"  Samples             : "
            f"{client_train_sizes[client]}")
            print(f"  Local loss          : "
            f"{metrics['loss']:.4f}")
            print(f"  Local accuracy      : "
            f"{metrics['accuracy']:.4f}")
            print(f"  Visual KiB/sample   : "
            f"{metrics['communication']['visual_kib_per_sample']:.4f}")
            print(f"  Total KiB/sample    : "
            f"{metrics['communication']['total_kib_per_sample']:.4f}")
        aggregated_state = (weighted_fedavg(local_states, local_sizes, ))
        global_server.load_state_dict(aggregated_state, strict=True, )
        val_metrics = (evaluate_server(global_server, frozen_client, val_loader, device, ))
        print("\nGlobal validation:")
        print(f"  Loss                : "
        f"{val_metrics['loss']:.4f}")
        print(f"  Accuracy            : "
        f"{val_metrics['accuracy']:.4f}")
        print(f"  Visual KiB/sample   : "
        f"{val_metrics['communication']['visual_kib_per_sample']:.4f}")
        print(f"  Total KiB/sample    : "
        f"{val_metrics['communication']['total_kib_per_sample']:.4f}")
        round_history.append({
            "round": int(round_idx),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "client_metrics": local_metrics, })
        improved = False
        if (val_metrics["accuracy"] > best_val_accuracy + 1e-12):
            improved = True
        elif (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12 and val_metrics["loss"] < best_val_loss):
            improved = True
        if improved:
            best_val_accuracy = (float(val_metrics["accuracy"]))
            best_val_loss = (float(val_metrics["loss"]))
            best_round = (int(round_idx))
            torch.save({
                "dataset": "SLAKE",
                "method": "FedLite-style SplitFed",
                "seed": int(seed),
                "best_round": int(best_round),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "global_server_state_dict": global_server.state_dict(),
                "client_order": CLIENT_ORDER,
                "client_train_sizes": client_train_sizes,
                "num_rounds": int(NUM_ROUNDS),
                "local_epochs": int(LOCAL_EPOCHS),
                "batch_size": int(BATCH_SIZE),
                "learning_rate": float(LEARNING_RATE),
                "weight_decay": float(WEIGHT_DECAY),
                "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                "fedlite_q": int(FEDLITE_Q),
                "fedlite_R": int(FEDLITE_R),
                "fedlite_L": int(FEDLITE_L),
                "kmeans_iters": int(KMEANS_ITERS),
            },
                checkpoint_path, )
            print(f"\n*** BEST GLOBAL ROUND "
            f"UPDATED: {best_round} ***")
        # Free local states before next round.
        del local_states
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    checkpoint = (torch.load(checkpoint_path, map_location=device, ))
    global_server.load_state_dict(checkpoint["global_server_state_dict"], strict=True, )
    final_val_metrics = (evaluate_server(global_server, frozen_client, val_loader, device, ))
    test_metrics = (evaluate_server(global_server, frozen_client, test_loader, device, ))
    client_test_results = (evaluate_each_client(server=global_server,
        frozen_client=frozen_client,
        dataset=test_dataset,
        client_indices=test_indices,
        device=device, ))

    result = {
        "seed": int(seed),
        "best_round": int(best_round),
        "val_accuracy": float(final_val_metrics["accuracy"]),
        "val_loss": float(final_val_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_loss": float(test_metrics["loss"]),
        "MRI_test_accuracy": float(client_test_results["MRI"]["accuracy"]),
        "X-Ray_test_accuracy": float(client_test_results["X-Ray"]["accuracy"]),
        "Other_test_accuracy": float(client_test_results["Other"]["accuracy"]),
        "visual_kib_per_sample": float(test_metrics["communication"]["visual_kib_per_sample"]),
        "total_kib_per_sample": float(test_metrics["communication"]["total_kib_per_sample"]),
        "compression_ratio": float(test_metrics["communication"]["compression_ratio"]),
        "visual_reduction_percent": float(test_metrics["communication"]["visual_reduction_percent"]),
        "quantization_mse": float(test_metrics["communication"]["quantization_mse"]),
        "checkpoint": str(checkpoint_path),
        "round_history": round_history, }

    print("\n" + "=" * 80)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 80)
    print(f"Best round              : "
    f"{best_round}")
    print(f"Validation accuracy     : "
    f"{result['val_accuracy']:.4f}")
    print(f"Test accuracy           : "
    f"{result['test_accuracy']:.4f}")
    print(f"MRI test accuracy       : "
    f"{result['MRI_test_accuracy']:.4f}")
    print(f"X-Ray test accuracy     : "
    f"{result['X-Ray_test_accuracy']:.4f}")
    print(f"Other test accuracy     : "
    f"{result['Other_test_accuracy']:.4f}")
    print(f"Visual KiB/sample       : "
    f"{result['visual_kib_per_sample']:.4f}")
    print(f"Total KiB/sample        : "
    f"{result['total_kib_per_sample']:.4f}")
    print(f"Compression ratio       : "
    f"{result['compression_ratio']:.2f}x")
    print(f"Visual reduction        : "
    f"{result['visual_reduction_percent']:.2f}%")
    print("=" * 80)

    del global_server
    del frozen_client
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

def save_summary_csv(summary, ):
    rows = [
        ("Validation Accuracy", summary["val_accuracy_mean"], summary["val_accuracy_std"],),
        ("Test Accuracy", summary["test_accuracy_mean"], summary["test_accuracy_std"],),
        ("MRI Test Accuracy", summary["MRI_test_accuracy_mean"], summary["MRI_test_accuracy_std"],),
        ("X-Ray Test Accuracy", summary["X-Ray_test_accuracy_mean"], summary["X-Ray_test_accuracy_std"],),
        ("Other Test Accuracy", summary["Other_test_accuracy_mean"], summary["Other_test_accuracy_std"],),
        ("Visual KiB/sample", summary["visual_kib_mean"], summary["visual_kib_std"],),
        ("Total KiB/sample", summary["total_kib_mean"], summary["total_kib_std"],),
        ("Visual Reduction %", summary["visual_reduction_mean"], summary["visual_reduction_std"],), ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean", "Sample Std", ])
        writer.writerows(rows)

def main():
    print("\n" + "=" * 95)
    print("SLAKE FEDLITE-STYLE SPLITFED")
    print("=" * 95)
    print(f"Clients             : "
    f"{CLIENT_ORDER}")
    print(f"Rounds              : "
    f"{NUM_ROUNDS}")
    print(f"Local epochs        : "
    f"{LOCAL_EPOCHS}")
    print(f"Batch size          : "
    f"{BATCH_SIZE}")
    print(f"Learning rate       : "
    f"{LEARNING_RATE}")
    print(f"Weight decay        : "
    f"{WEIGHT_DECAY}")
    print(f"FedLite q           : "
    f"{FEDLITE_Q}")
    print(f"FedLite R           : "
    f"{FEDLITE_R}")
    print(f"FedLite L           : "
    f"{FEDLITE_L}")
    print(f"Training seeds      : "
    f"{RUN_SEEDS}")
    print("=" * 95)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )

    (train_dataset, train_indices,) = build_modality_split("train")
    (val_dataset, val_indices,) = build_modality_split("validate")
    (test_dataset, test_indices,) = build_modality_split("test")

    partition_counts = {}
    for (split_name, dataset, indices,) in [
        ("train", train_dataset, train_indices,),
        ("validate", val_dataset, val_indices,),
        ("test", test_dataset, test_indices,), ]:
        partition_counts[split_name] = {
            client: len(indices[client])
            for client in CLIENT_ORDER}
        partition_counts[split_name]["total"] = len(dataset)
    with open(PARTITION_JSON, "w", encoding="utf-8", ) as f:
        json.dump(partition_counts, f, indent=2, )
    print("\nPartition counts saved:")
    print(PARTITION_JSON)

    all_results = []
    for (run_number, seed,) in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 95)
        print(f"RUN "
        f"{run_number}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 95)
        result = (run_one_seed(seed=seed,
            train_dataset=train_dataset,
            train_indices=train_indices,
            val_dataset=val_dataset,
            val_indices=val_indices,
            test_dataset=test_dataset,
            test_indices=test_indices,
            device=device, ))
        all_results.append(result)
        # Save progress after every seed.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results}, f, indent=2, )

    (val_accuracy_mean, val_accuracy_std,) = mean_std([x["val_accuracy"] for x in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([x["test_accuracy"] for x in all_results])
    (MRI_mean, MRI_std,) = mean_std([x["MRI_test_accuracy"] for x in all_results])
    (XRay_mean, XRay_std,) = mean_std([x["X-Ray_test_accuracy"] for x in all_results])
    (Other_mean, Other_std,) = mean_std([x["Other_test_accuracy"] for x in all_results])
    (visual_kib_mean, visual_kib_std,) = mean_std([x["visual_kib_per_sample"] for x in all_results])
    (total_kib_mean, total_kib_std,) = mean_std([x["total_kib_per_sample"] for x in all_results])
    (compression_ratio_mean, compression_ratio_std,) = mean_std([x["compression_ratio"] for x in all_results])
    (visual_reduction_mean, visual_reduction_std,) = mean_std([x["visual_reduction_percent"] for x in all_results])
    (quantization_mse_mean, quantization_mse_std,) = mean_std([x["quantization_mse"] for x in all_results])
    (best_round_mean, best_round_std,) = mean_std([x["best_round"] for x in all_results])
    summary = {
        "num_seeds": len(RUN_SEEDS),
        "seeds": RUN_SEEDS,
        "num_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "fedlite_q": FEDLITE_Q,
        "fedlite_R": FEDLITE_R,
        "fedlite_L": FEDLITE_L,
        "best_round_mean": best_round_mean,
        "best_round_std": best_round_std,
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "MRI_test_accuracy_mean": MRI_mean,
        "MRI_test_accuracy_std": MRI_std,
        "X-Ray_test_accuracy_mean": XRay_mean,
        "X-Ray_test_accuracy_std": XRay_std,
        "Other_test_accuracy_mean": Other_mean,
        "Other_test_accuracy_std": Other_std,
        "visual_kib_mean": visual_kib_mean,
        "visual_kib_std": visual_kib_std,
        "total_kib_mean": total_kib_mean,
        "total_kib_std": total_kib_std,
        "compression_ratio_mean": compression_ratio_mean,
        "compression_ratio_std": compression_ratio_std,
        "visual_reduction_mean": visual_reduction_mean,
        "visual_reduction_std": visual_reduction_std,
        "quantization_mse_mean": quantization_mse_mean,
        "quantization_mse_std": quantization_mse_std, }

    final_output = {
        "experiment": ("SLAKE FedLite-style "
                       "SplitFed 3-client "
                       "modality experiment"),
        "clients": CLIENT_ORDER,
        "partition_counts": partition_counts,
        "configuration": {
            "global_rounds": NUM_ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "server_hidden_dim": SERVER_HIDDEN_DIM,
            "fedlite_q": FEDLITE_Q,
            "fedlite_R": FEDLITE_R,
            "fedlite_L": FEDLITE_L,
            "kmeans_iters": KMEANS_ITERS, },
        "runs": all_results,
        "summary": summary, }
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_summary_csv(summary)

    print("\n\n" + "=" * 95)
    print("FINAL SLAKE FEDLITE-STYLE SPLITFED RESULTS")
    print("=" * 95)
    print("\nTest Accuracy:")
    print(f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("\nClient test accuracies:")
    print(f"MRI   : "
    f"{100.0 * MRI_mean:.2f} "
    f"+/- "
    f"{100.0 * MRI_std:.2f}%")
    print(f"X-Ray : "
    f"{100.0 * XRay_mean:.2f} "
    f"+/- "
    f"{100.0 * XRay_std:.2f}%")
    print(f"Other : "
    f"{100.0 * Other_mean:.2f} "
    f"+/- "
    f"{100.0 * Other_std:.2f}%")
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

    print(f"FedLite-style SplitFed Val Acc.: "
    f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")


    print(f"FedLite-style SplitFed Test Acc.: "
    f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print(f"Visual communication             : "
    f"{visual_kib_mean:.4f} KiB/sample")
    print(f"Total communication              : "
    f"{total_kib_mean:.4f} KiB/sample")
    print(f"Visual reduction                 : "
    f"{visual_reduction_mean:.2f}%")
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print("=" * 95 + "\n")

if __name__ == "__main__":
    main()
