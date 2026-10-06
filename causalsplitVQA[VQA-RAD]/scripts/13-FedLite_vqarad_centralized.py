# ============================================================
# 1_train_fedlite_centralized_vqarad_10seeds.py
#
# CausalSplit-VQA - VQA-RAD
# CENTRALIZED FEDLITE-STYLE SPLIT VQA BASELINE
# 10-SEED EXPERIMENT
#
# IMPORTANT:
#   - Dataset split is FIXED using SPLIT_SEED = 42.
#   - Training seeds are 42..51.
#   - All 10 runs therefore use EXACTLY the same
#     train / validation / test samples.
#
# Dataset:
#   - Closed YES/NO VQA-RAD only
#   - Fixed image-disjoint 70/15/15 split
#
# Model:
#   - Frozen ViT
#   - Frozen DistilBERT
#   - FedLite-style activation compression
#   - Trainable ServerVQAModel
#
# Model selection:
#   - Best validation BALANCED accuracy
#   - Early stopping patience = 7
#
# Final outputs:
#   - Per-seed results
#   - Mean +/- SAMPLE std (ddof=1)
#   - JSON
#   - CSV
#   - One checkpoint per seed
import sys
import json
import math
import csv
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
from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]"
                   r"\causalsplitVQA[VQA-RAD]"
                   r"\89kps-osfstorage-archive")
IMAGE_FOLDER = (VQARAD_ROOT / "VQA_RAD Image Folder")
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json",
                   VQARAD_ROOT / "VQA_RAD Dataset Public", ]
SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BASE_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_SEED, BASE_SEED + NUM_SEEDS, ))
# Seeds:
# 42, 43, 44, 45, 46,47, 48, 49, 50, 51
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
EARLY_STOPPING_PATIENCE = 7
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_WORKERS = 0
# Original representation:
#
#       Z = [196, 384]
#
# Flattened dimension:
#
#       d = 196 * 384
#         = 75,264
#
# FedLite configuration:
#
#       q = 384
#       R = 1
#       L = 4
FEDLITE_Q = 384
FEDLITE_R = 1
FEDLITE_L = 4
KMEANS_ITERS = 10
BYTES_PER_FLOAT = 4
BITS_PER_FLOAT = 32
QUESTION_DIM = 768
OUTPUT_DIR = (PROJECT_ROOT / "fedlite_centralized_vqarad_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON_PATH = (OUTPUT_DIR / (f"fedlite_vqarad_"
                                   f"q{FEDLITE_Q}_"
                                   f"R{FEDLITE_R}_"
                                   f"L{FEDLITE_L}_"
                                   f"10seeds_results.json"))
RESULTS_CSV_PATH = (OUTPUT_DIR / (f"fedlite_vqarad_"
                                  f"q{FEDLITE_Q}_"
                                  f"R{FEDLITE_R}_"
                                  f"L{FEDLITE_L}_"
                                  f"10seeds_results.csv"))
SPLIT_INFO_PATH = (PROJECT_ROOT / "vqarad_single_split_seed42.json")

def set_seed(seed):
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
    a = normalize_text(answer)
    if a in {"no", "n", "false", }:
        return 0
    if a in {"yes", "y", "true", }:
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
    preferred = [p for p in json_files if ("vqa_rad" in p.name.lower() and "public" in p.name.lower())]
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
        raise RuntimeError("No image files found inside:\n"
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
            raise RuntimeError("JSON loaded, but no "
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
        label = answer_to_label(answer)
        # Closed YES/NO only.
        if label is None:
            skipped_open += 1
            continue
        basename = (Path(str(image_name)).name.lower())
        image_path = (image_lookup.get(basename, None, ))
        if image_path is None:
            stem = (Path(basename).stem.lower())
            matching_paths = [p for key, p in image_lookup.items() if (Path(key).stem.lower() == stem)]
            if matching_paths:
                image_path = (matching_paths[0])
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({"image_name": basename,
            "image_path": str(image_path),
            "question": str(question),
            "answer": ("yes" if label == 1 else "no"),
            "label": int(label), })
    print(f"Raw JSON records       : "
    f"{len(rows)}")
    print(f"Closed YES/NO records : "
    f"{len(records)}")
    print(f"Skipped open answers  : "
    f"{skipped_open}")
    print(f"Skipped missing fields: "
    f"{skipped_missing}")
    print(f"Skipped missing images: "
    f"{skipped_missing_image}")
    counts = Counter(row["label"] for row in records)
    print("Answer distribution   : "
    f"NO={counts[0]} | "
    f"YES={counts[1]}")
    return records

def image_disjoint_split(records, ):
    image_to_rows = (defaultdict(list))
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
    train_records = [row for row in records if (row["image_name"] in train_images)]
    val_records = [row for row in records if (row["image_name"] in val_images)]
    test_records = [row for row in records if (row["image_name"] in test_images)]
    print("\nFIXED IMAGE-DISJOINT SPLIT")
    print(f"Split seed         : "
    f"{SPLIT_SEED}")
    print(f"Total images       : "
    f"{num_images}")
    print(f"Train images       : "
    f"{len(train_images)}")
    print(f"Validation images  : "
    f"{len(val_images)}")
    print(f"Test images        : "
    f"{len(test_images)}")
    print("\nQA pairs:")
    print(f"Train              : "
    f"{len(train_records)}")
    print(f"Validation         : "
    f"{len(val_records)}")
    print(f"Test               : "
    f"{len(test_records)}")
    for (split_name, split_records,) in [
        ("Train", train_records,),
        ("Validation", val_records,),
        ("Test", test_records,),
    ]:
        counts = Counter(row["label"] for row in split_records)
        print(f"{split_name:<10} "
        f"NO={counts[0]} | "
        f"YES={counts[1]}")
    split_info = {
        "seed": int(SPLIT_SEED),
        "train_ratio": float(TRAIN_RATIO),
        "val_ratio": float(VAL_RATIO),
        "test_ratio": float(TEST_RATIO),
        "train_images": sorted(train_images),
        "val_images": sorted(val_images),
        "test_images": sorted(test_images), }
    with open(SPLIT_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(split_info, f, indent=2, )
    print("\nExact split saved:")
    print(SPLIT_INFO_PATH)
    return (train_records, val_records, test_records,)

class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = (records)
        self.transform = (transforms.Compose([transforms.Resize((224, 224,)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
                std=[0.229, 0.224, 0.225, ], ), ]))
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index, ):
        row = (self.records[index])
        image = (Image.open(row["image_path"]).convert("RGB"))
        image = (self.transform(image))
        return {
            "image": image,
            "question": row["question"],
            "label": torch.tensor(row["label"], dtype=torch.long, ),
            "answer": row["answer"],
            "img_name": row["image_name"], }

def collate(batch, ):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch])
    return {
        "image": images,
        "question": questions,
        "label": labels, }
# ============================================================
# DETERMINISTIC K-MEANS
# ============================================================
#
# This remains deterministic so that the 10-seed variance
# reflects model training / dropout / sample ordering rather
# than random validation/test K-means initialization.
#
# ============================================================
@torch.no_grad()
def kmeans(x, num_clusters, num_iters=10, ):
    if x.ndim != 2:
        raise ValueError("kmeans expects [N,D], "
        f"received {tuple(x.shape)}")
    n = (x.shape[0])
    if n <= 0:
        raise RuntimeError("Cannot cluster "
                           "an empty tensor.")
    effective_clusters = min(int(num_clusters), int(n), )
    if effective_clusters == 1:
        init_indices = torch.zeros(1, dtype=torch.long, device=x.device, )
    else:
        init_indices = (torch.linspace(0, n - 1, steps=effective_clusters, device=x.device, ).round().long())
    centroids = (x[init_indices].clone())
    # Lloyd iterations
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
            raise ValueError("FedLite requires q "
                             "to be divisible by R. "
            f"Received q={self.q}, "
            f"R={self.r}.")
    @torch.no_grad()
    def forward(self, visual_tokens, ):
        if (visual_tokens.ndim != 3):
            raise ValueError("Expected visual features "
                             "[B,T,D].")
        (batch_size, num_tokens, feature_dim,) = (visual_tokens.shape)
        original_shape = (visual_tokens.shape)
        # ----------------------------------------------------
        # Flatten:
        #
        # [B,196,384]
        # ->
        # [B,75264]
        # ----------------------------------------------------
        flat = (visual_tokens.reshape(batch_size, -1, ))
        d = (flat.shape[1])
        if (d % self.q != 0):
            raise ValueError(f"d={d} must be "
            f"divisible by "
            f"q={self.q}.")
        subvector_dim = (d // self.q)
        # ----------------------------------------------------
        # [B,d]
        # ->
        # [B,q,d/q]
        # ----------------------------------------------------
        subvectors = (flat.reshape(batch_size, self.q, subvector_dim, ))
        quantized_subvectors = (torch.empty_like(subvectors))
        subvectors_per_group = (self.q // self.r)
        total_centroid_values = 0
        total_codewords = 0
        # R groups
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
        # Restore [B,196,384]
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
        visual_reduction_percent = (1.0 - visual_kib_per_sample / full_visual_kib_per_sample) * 100.0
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
            "bits_per_codeword": int(bits_per_codeword),
            "codebook_bits": int(codebook_bits),
            "codeword_bits": int(codeword_bits),
            "compressed_visual_bits": int(compressed_visual_bits),
            "original_visual_bits": int(original_visual_bits),
            "compression_ratio": float(compression_ratio),
            "full_visual_kib_per_sample": float(full_visual_kib_per_sample),
            "visual_kib_per_sample": float(visual_kib_per_sample),
            "question_kib_per_sample": float(question_kib_per_sample),
            "total_kib_per_sample": float(total_kib_per_sample),
            "visual_reduction_percent": float(visual_reduction_percent),
            "quantization_mse": float(quantization_mse), }
        return (quantized_tokens, stats,)

class FedLiteVQA(nn.Module):
    def __init__(self):
        super().__init__()
        # Frozen ViT
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, ))
        # Frozen DistilBERT
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        # FedLite quantizer
        self.fedlite_quantizer = (
            FedLiteQuantizer(q=FEDLITE_Q, r=FEDLITE_R, l=FEDLITE_L, kmeans_iters=(KMEANS_ITERS), ))
        # Same VQA-RAD regularization
        self.visual_dropout = (nn.Dropout(REPRESENTATION_DROPOUT))
        self.question_dropout = (nn.Dropout(REPRESENTATION_DROPOUT))
        # Same VQA-RAD server architecture
        self.vqa_model = (ServerVQAModel(visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=2, ))
    def forward(self, images, questions, return_stats=False, ):
        device = (images.device)
        # Frozen client encoders
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device, ))
            (quantized_visual_tokens, communication_stats,) = (self.fedlite_quantizer(visual_tokens))
        # Server
        quantized_visual_tokens = (self.visual_dropout(quantized_visual_tokens))
        question_embedding = (self.question_dropout(question_embedding))
        logits = (self.vqa_model(quantized_visual_tokens, question_embedding, ))
        if return_stats:
            return (logits, communication_stats,)
        return logits

def compute_class_weights(train_records, device, ):
    counts = Counter(row["label"] for row in train_records)
    total = len(train_records)
    weights = []
    for cls in [0, 1, ]:
        n_cls = (counts[cls])
        if n_cls == 0:
            weights.append(1.0)
        else:
            weights.append(total / (2.0 * n_cls))
    weights = torch.tensor(weights, dtype=torch.float32, device=device, )
    return weights

def calculate_balanced_accuracy(labels, predictions, ):
    labels = np.asarray(labels, dtype=np.int64, )
    predictions = np.asarray(predictions, dtype=np.int64, )
    recalls = []
    for cls in [0, 1, ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            continue
        recalls.append(float((predictions[mask] == cls).mean()))
    if len(recalls) == 0:
        return 0.0
    return float(np.mean(recalls))
def calculate_class_accuracy(labels, predictions, ):
    labels = np.asarray(labels, dtype=np.int64, )
    predictions = np.asarray(predictions, dtype=np.int64, )
    output = {}
    for (cls, name,) in [
        (0, "NO",),
        (1, "YES",),
    ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            output[name] = None
        else:
            output[name] = float((predictions[mask] == cls).mean())
    return output

class CommunicationMeter:
    def __init__(self):
        self.samples = 0
        self.visual_kib_sum = 0.0
        self.total_kib_sum = 0.0
        self.compression_weighted_sum = 0.0
        self.quantization_mse_weighted_sum = 0.0
    def update(self, stats, ):
        batch_size = int(stats["batch_size"])
        self.samples += (batch_size)
        self.visual_kib_sum += (stats["visual_kib_per_sample"] * batch_size)
        self.total_kib_sum += (stats["total_kib_per_sample"] * batch_size)
        self.compression_weighted_sum += (stats["compression_ratio"] * batch_size)
        self.quantization_mse_weighted_sum += (stats["quantization_mse"] * batch_size)
    def averages(self):
        denominator = max(self.samples, 1, )
        visual_kib = (self.visual_kib_sum / denominator)
        total_kib = (self.total_kib_sum / denominator)
        compression = (self.compression_weighted_sum / denominator)
        quantization_mse = (self.quantization_mse_weighted_sum / denominator)
        visual_reduction = (1.0 - visual_kib / 294.0) * 100.0
        return {
            "visual_kib_per_sample": float(visual_kib),
            "total_kib_per_sample": float(total_kib),
            "compression_ratio": float(compression),
            "visual_reduction_percent": float(visual_reduction),
            "quantization_mse": float(quantization_mse), }

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    communication_meter = (CommunicationMeter())
    for batch in dataloader:
        images = (batch["image"].to(device))
        labels = (batch["label"].to(device))
        questions = (batch["question"])
        (logits, communication_stats,) = model(images, questions, return_stats=True, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
            max_norm=5.0, )
        optimizer.step()
        batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        predictions = (logits.argmax(dim=1))
        total_correct += int((predictions == labels).sum().item())
        total_samples += (batch_size)
        communication_meter.update(communication_stats)
    return (
        total_loss / max(total_samples, 1, ),
        total_correct / max(total_samples, 1, ),
        communication_meter.averages(),)

@torch.no_grad()
def evaluate(model, dataloader, criterion, device, ):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    predictions_all = []
    communication_meter = (CommunicationMeter())
    for batch in dataloader:
        images = (batch["image"].to(device))
        labels = (batch["label"].to(device))
        questions = (batch["question"])
        (logits, communication_stats,) = model(images, questions, return_stats=True, )
        loss = criterion(logits, labels, )
        predictions = (logits.argmax(dim=1))
        batch_size = (labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_samples += (batch_size)
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(predictions.detach().cpu().tolist())
        communication_meter.update(communication_stats)
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    predictions_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == predictions_np).mean())
    balanced_accuracy = (calculate_balanced_accuracy(labels_np, predictions_np, ))
    class_accuracy = (calculate_class_accuracy(labels_np, predictions_np, ))
    return (
        total_loss / max(total_samples, 1, ),
        accuracy,
        balanced_accuracy,
        class_accuracy,
        communication_meter.averages(),)

def build_loaders(train_dataset, val_dataset, test_dataset, seed, ):
    # Only training order changes with RUN SEED.
    train_loader = DataLoader(train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
        drop_last=False,
        generator=make_generator(seed), )
    # Validation order fixed.
    val_loader = DataLoader(val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
        drop_last=False, )
    test_loader = DataLoader(test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
        drop_last=False, )
    return (train_loader, val_loader, test_loader,)

def print_configuration():
    d = (196 * 384)
    if (d % FEDLITE_Q != 0):
        raise ValueError(f"d={d} must be divisible "
        f"by q={FEDLITE_Q}")
    if (FEDLITE_Q % FEDLITE_R != 0):
        raise ValueError(f"q={FEDLITE_Q} must be "
        f"divisible by R={FEDLITE_R}")
    print("\n" + "=" * 90)
    print("VQA-RAD CENTRALIZED FEDLITE "
          "10-SEED EXPERIMENT")
    print("=" * 90)
    print(f"Fixed dataset split seed : "
    f"{SPLIT_SEED}")
    print(f"Training seeds           : "
    f"{RUN_SEEDS}")
    print(f"Number of runs           : "
    f"{NUM_SEEDS}")
    print(f"Maximum epochs/run       : "
    f"{NUM_EPOCHS}")
    print(f"Early stopping patience  : "
    f"{EARLY_STOPPING_PATIENCE}")
    print(f"Batch size               : "
    f"{BATCH_SIZE}")
    print(f"Learning rate            : "
    f"{LEARNING_RATE}")
    print(f"Weight decay             : "
    f"{WEIGHT_DECAY}")
    print(f"Server hidden dim        : "
    f"{SERVER_HIDDEN_DIM}")
    print(f"Representation dropout   : "
    f"{REPRESENTATION_DROPOUT}")
    print(f"FedLite q                : "
    f"{FEDLITE_Q}")
    print(f"FedLite R                : "
    f"{FEDLITE_R}")
    print(f"FedLite L                : "
    f"{FEDLITE_L}")
    print(f"K-means iterations       : "
    f"{KMEANS_ITERS}")
    print("=" * 90)

def run_one_seed(seed, train_records, train_dataset, val_dataset, test_dataset, device, ):
    print("\n\n" + "#" * 90)
    print(f"TRAINING SEED {seed}")
    print("#" * 90)
    set_seed(seed)
    (train_loader, val_loader, test_loader,) = build_loaders(train_dataset, val_dataset, test_dataset, seed, )
    model = (FedLiteVQA().to(device))
    for p in (model.vision_encoder.parameters()):
        p.requires_grad = False
    for p in (model.question_encoder.parameters()):
        p.requires_grad = False
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    class_weights = (compute_class_weights(train_records, device, ))
    criterion = (nn.CrossEntropyLoss(weight=class_weights))
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
    checkpoint_path = (OUTPUT_DIR / (f"fedlite_vqarad_"
                                     f"q{FEDLITE_Q}_"
                                     f"R{FEDLITE_R}_"
                                     f"L{FEDLITE_L}_"
                                     f"seed{seed}_best.pth"))
    best_val_balanced_accuracy = (-1.0)
    best_val_accuracy = (-1.0)
    best_epoch = (-1)
    epochs_without_improvement = (0)
    for epoch in range(1, NUM_EPOCHS + 1, ):
        (train_loss, train_accuracy, train_comm,) = train_one_epoch(model, train_loader, optimizer, criterion, device, )
        (val_loss, val_accuracy, val_balanced_accuracy, val_class_accuracy, val_comm,) = evaluate(model, val_loader,
            criterion, device, )
        print(f"\n[Seed {seed}] "
        f"Epoch {epoch}/"
        f"{NUM_EPOCHS}")
        print(f"  Train loss          : "
        f"{train_loss:.4f}")
        print(f"  Train accuracy      : "
        f"{train_accuracy:.4f}")
        print(f"  Val loss            : "
        f"{val_loss:.4f}")
        print(f"  Val accuracy        : "
        f"{val_accuracy:.4f}")
        print(f"  Val balanced acc    : "
        f"{val_balanced_accuracy:.4f}")
        print("  Val NO accuracy     : " + (
            f"{val_class_accuracy['NO']:.4f}" if (val_class_accuracy["NO"] is not None) else "N/A"))
        print("  Val YES accuracy    : " + (
            f"{val_class_accuracy['YES']:.4f}" if (val_class_accuracy["YES"] is not None) else "N/A"))
        print(f"  Visual KiB/sample   : "
        f"{val_comm['visual_kib_per_sample']:.4f}")
        print(f"  Total KiB/sample    : "
        f"{val_comm['total_kib_per_sample']:.4f}")
        print(f"  Compression ratio   : "
        f"{val_comm['compression_ratio']:.2f}x")
        print(f"  Visual reduction    : "
        f"{val_comm['visual_reduction_percent']:.2f}%")
        print(f"  Quantization MSE    : "
        f"{val_comm['quantization_mse']:.6f}")
        if (val_balanced_accuracy > best_val_balanced_accuracy + 1e-6):
            best_val_balanced_accuracy = (float(val_balanced_accuracy))
            best_val_accuracy = (float(val_accuracy))
            best_epoch = (int(epoch))
            epochs_without_improvement = (0)
            torch.save({
                "dataset": "VQA-RAD",
                "method": "FedLite-style",
                "setting": "centralized_split",
                "training_seed": int(seed),
                "split_seed": int(SPLIT_SEED),
                "split": "single_image_disjoint_seed42",
                "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_balanced_accuracy": float(best_val_balanced_accuracy),
                "model_state_dict": model.state_dict(),
                "class_weights": class_weights.detach().cpu().tolist(),
                "num_epochs": int(NUM_EPOCHS),
                "batch_size": int(BATCH_SIZE),
                "learning_rate": float(LEARNING_RATE),
                "weight_decay": float(WEIGHT_DECAY),
                "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                "representation_dropout": float(REPRESENTATION_DROPOUT),
                "fedlite_q": int(FEDLITE_Q),
                "fedlite_R": int(FEDLITE_R),
                "fedlite_L": int(FEDLITE_L),
                "kmeans_iters": int(KMEANS_ITERS), },
                str(checkpoint_path), )
            print("  Best model saved!")
        else:
            epochs_without_improvement += (1)
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print("No validation balanced-accuracy "
                  "improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break
    checkpoint = torch.load(str(checkpoint_path),
        map_location=device, )
    model.load_state_dict(checkpoint["model_state_dict"],
        strict=True, )
    (test_loss, test_accuracy, test_balanced_accuracy, test_class_accuracy, test_comm,) = evaluate(model, test_loader,
        criterion, device, )
    result = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_val_accuracy),
        "best_val_balanced_accuracy": float(best_val_balanced_accuracy),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_balanced_accuracy": float(test_balanced_accuracy),
        "test_NO_accuracy": (None if (test_class_accuracy["NO"] is None) else float(test_class_accuracy["NO"])),
        "test_YES_accuracy": (None if (test_class_accuracy["YES"] is None) else float(test_class_accuracy["YES"])),
        "compression_ratio": float(test_comm["compression_ratio"]),
        "visual_kib_per_sample": float(test_comm["visual_kib_per_sample"]),
        "total_kib_per_sample": float(test_comm["total_kib_per_sample"]),
        "visual_reduction_percent": float(test_comm["visual_reduction_percent"]),
        "quantization_mse": float(test_comm["quantization_mse"]),
        "checkpoint": str(checkpoint_path), }
    print("\n" + "=" * 75)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 75)
    print(f"Best epoch               : "
    f"{best_epoch}")
    print(f"Best Val Accuracy        : "
    f"{best_val_accuracy:.4f}")
    print(f"Best Val Balanced Acc    : "
    f"{best_val_balanced_accuracy:.4f}")
    print(f"Test Accuracy            : "
    f"{test_accuracy:.4f}")
    print(f"Test Balanced Accuracy   : "
    f"{test_balanced_accuracy:.4f}")
    print(f"Test NO Accuracy         : "
    f"{test_class_accuracy['NO']:.4f}")
    print(f"Test YES Accuracy        : "
    f"{test_class_accuracy['YES']:.4f}")
    print(f"Visual KiB/sample        : "
    f"{test_comm['visual_kib_per_sample']:.4f}")
    print(f"Total KiB/sample         : "
    f"{test_comm['total_kib_per_sample']:.4f}")
    print(f"Compression Ratio        : "
    f"{test_comm['compression_ratio']:.2f}x")
    print("=" * 75)

    del optimizer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values, ):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    if len(values) > 1:
        std = float(np.std(values, ddof=1, ))
    else:
        std = 0.0
    return (mean, std,)

def mean_std_optional(values, ):
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return (None, None,)
    return mean_std(clean)

def save_csv(results, summary, ):
    fieldnames = [
        "seed",
        "best_epoch",
        "best_val_accuracy",
        "best_val_balanced_accuracy",
        "test_loss",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_NO_accuracy",
        "test_YES_accuracy",
        "compression_ratio",
        "visual_kib_per_sample",
        "total_kib_per_sample",
        "visual_reduction_percent",
        "quantization_mse",
        "checkpoint", ]
    with open(RESULTS_CSV_PATH, "w", newline="", encoding="utf-8", ) as f:
        writer = (csv.DictWriter(f, fieldnames=fieldnames, ))
        writer.writeheader()
        for result in results:
            writer.writerow(result)
        # Blank line
        writer.writerow({})
        writer.writerow({
            "seed": "MEAN",
            "best_epoch": summary["best_epoch_mean"],
            "best_val_accuracy": summary["val_accuracy_mean"],
            "best_val_balanced_accuracy": summary["val_balanced_accuracy_mean"],
            "test_loss": summary["test_loss_mean"],
            "test_accuracy": summary["test_accuracy_mean"],
            "test_balanced_accuracy": summary["test_balanced_accuracy_mean"],
            "test_NO_accuracy": summary["test_NO_accuracy_mean"],
            "test_YES_accuracy": summary["test_YES_accuracy_mean"],
            "compression_ratio": summary["compression_ratio_mean"],
            "visual_kib_per_sample": summary["visual_kib_mean"],
            "total_kib_per_sample": summary["total_kib_mean"],
            "visual_reduction_percent": summary["visual_reduction_mean"],
            "quantization_mse": summary["quantization_mse_mean"], })
        writer.writerow({
            "seed": "STD",
            "best_epoch": summary["best_epoch_std"],
            "best_val_accuracy": summary["val_accuracy_std"],
            "best_val_balanced_accuracy": summary["val_balanced_accuracy_std"],
            "test_loss": summary["test_loss_std"],
            "test_accuracy": summary["test_accuracy_std"],
            "test_balanced_accuracy": summary["test_balanced_accuracy_std"],
            "test_NO_accuracy": summary["test_NO_accuracy_std"],
            "test_YES_accuracy": summary["test_YES_accuracy_std"],
            "compression_ratio": summary["compression_ratio_std"],
            "visual_kib_per_sample": summary["visual_kib_std"],
            "total_kib_per_sample": summary["total_kib_std"],
            "visual_reduction_percent": summary["visual_reduction_std"],
            "quantization_mse": summary["quantization_mse_std"], })
def main():
    print_configuration()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError("VQARAD_ROOT not found:\n"
        f"{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError("Image folder not found:\n"
        f"{IMAGE_FOLDER}")
    records = (load_closed_vqarad_records())
    (train_records, val_records, test_records,) = image_disjoint_split(records)
    train_dataset = (VQARadDataset(train_records))
    val_dataset = (VQARadDataset(val_records))
    test_dataset = (VQARadDataset(test_records))

    all_results = []
    for (run_index, seed,) in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 95)
        print(f"RUN "
        f"{run_index}/"
        f"{NUM_SEEDS} "
        f"| TRAINING SEED = "
        f"{seed}")
        print(f"FIXED DATASET SPLIT SEED = "
        f"{SPLIT_SEED}")
        print("=" * 95)
        result = run_one_seed(
            seed=seed,
            train_records=train_records,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            device=device, )
        all_results.append(result)
        with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
            json.dump({"completed_runs": all_results}, f, indent=2, )
    (best_epoch_mean, best_epoch_std,) = mean_std([r["best_epoch"] for r in all_results])
    (val_accuracy_mean, val_accuracy_std,) = mean_std([r["best_val_accuracy"] for r in all_results])
    (val_balanced_accuracy_mean, val_balanced_accuracy_std,) = mean_std(
        [r["best_val_balanced_accuracy"] for r in all_results])
    (test_loss_mean, test_loss_std,) = mean_std([r["test_loss"] for r in all_results])
    (test_accuracy_mean, test_accuracy_std,) = mean_std([r["test_accuracy"] for r in all_results])
    (test_balanced_accuracy_mean, test_balanced_accuracy_std,) = mean_std(
        [r["test_balanced_accuracy"] for r in all_results])
    (test_NO_accuracy_mean, test_NO_accuracy_std,) = mean_std_optional([r["test_NO_accuracy"] for r in all_results])
    (test_YES_accuracy_mean, test_YES_accuracy_std,) = mean_std_optional([r["test_YES_accuracy"] for r in all_results])
    (compression_ratio_mean, compression_ratio_std,) = mean_std([r["compression_ratio"] for r in all_results])
    (visual_kib_mean, visual_kib_std,) = mean_std([r["visual_kib_per_sample"] for r in all_results])
    (total_kib_mean, total_kib_std,) = mean_std([r["total_kib_per_sample"] for r in all_results])
    (visual_reduction_mean, visual_reduction_std,) = mean_std([r["visual_reduction_percent"] for r in all_results])
    (quantization_mse_mean, quantization_mse_std,) = mean_std([r["quantization_mse"] for r in all_results])

    summary = {
        "num_seeds": int(NUM_SEEDS),
        "training_seeds": [int(seed) for seed in RUN_SEEDS],
        "split_seed": int(SPLIT_SEED),
        "best_epoch_mean": best_epoch_mean,
        "best_epoch_std": best_epoch_std,
        "val_accuracy_mean": val_accuracy_mean,
        "val_accuracy_std": val_accuracy_std,
        "val_balanced_accuracy_mean": val_balanced_accuracy_mean,
        "val_balanced_accuracy_std": val_balanced_accuracy_std,
        "test_loss_mean": test_loss_mean,
        "test_loss_std": test_loss_std,
        "test_accuracy_mean": test_accuracy_mean,
        "test_accuracy_std": test_accuracy_std,
        "test_balanced_accuracy_mean": test_balanced_accuracy_mean,
        "test_balanced_accuracy_std": test_balanced_accuracy_std,
        "test_NO_accuracy_mean": test_NO_accuracy_mean,
        "test_NO_accuracy_std": test_NO_accuracy_std,
        "test_YES_accuracy_mean": test_YES_accuracy_mean,
        "test_YES_accuracy_std": test_YES_accuracy_std,
        "compression_ratio_mean": compression_ratio_mean,
        "compression_ratio_std": compression_ratio_std,
        "visual_kib_mean": visual_kib_mean,
        "visual_kib_std": visual_kib_std,
        "total_kib_mean": total_kib_mean,
        "total_kib_std": total_kib_std,
        "visual_reduction_mean": visual_reduction_mean,
        "visual_reduction_std": visual_reduction_std,
        "quantization_mse_mean": quantization_mse_mean,
        "quantization_mse_std": quantization_mse_std, }

    final_output = {
        "experiment": ("VQA-RAD centralized "
                       "FedLite-style "
                       "10-seed experiment"),
        "dataset_protocol": {
            "split": "fixed_image_disjoint",
            "split_seed": int(SPLIT_SEED),
            "train_ratio": float(TRAIN_RATIO),
            "val_ratio": float(VAL_RATIO),
            "test_ratio": float(TEST_RATIO), },
        "configuration": {
            "fedlite_q": int(FEDLITE_Q),
            "fedlite_R": int(FEDLITE_R),
            "fedlite_L": int(FEDLITE_L),
            "kmeans_iters": int(KMEANS_ITERS),
            "batch_size": int(BATCH_SIZE),
            "maximum_epochs": int(NUM_EPOCHS),
            "learning_rate": float(LEARNING_RATE),
            "weight_decay": float(WEIGHT_DECAY),
            "early_stopping_patience": int(EARLY_STOPPING_PATIENCE),
            "server_hidden_dim": int(SERVER_HIDDEN_DIM),
            "representation_dropout": float(REPRESENTATION_DROPOUT), },
        "runs": all_results,
        "summary": summary, }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8", ) as f:
        json.dump(final_output, f, indent=2, )
    save_csv(all_results, summary, )

    print("\n\n" + "=" * 120)
    print("VQA-RAD FEDLITE CENTRALIZED "
          "10-SEED RESULTS")
    print("=" * 120)
    print(f"{'Seed':<8}"
    f"{'Epoch':<8}"
    f"{'Val Acc':<12}"
    f"{'Val Bal':<12}"
    f"{'Test Acc':<12}"
    f"{'Test Bal':<12}"
    f"{'NO Acc':<12}"
    f"{'YES Acc':<12}"
    f"{'Visual KiB':<14}"
    f"{'Total KiB':<14}")
    print("-" * 120)
    for result in all_results:
        no_acc = (result["test_NO_accuracy"])
        yes_acc = (result["test_YES_accuracy"])
        print(f"{result['seed']:<8}"
        f"{result['best_epoch']:<8}"
        f"{result['best_val_accuracy']:<12.4f}"
        f"{result['best_val_balanced_accuracy']:<12.4f}"
        f"{result['test_accuracy']:<12.4f}"
        f"{result['test_balanced_accuracy']:<12.4f}"
        f"{no_acc:<12.4f}"
        f"{yes_acc:<12.4f}"
        f"{result['visual_kib_per_sample']:<14.4f}"
        f"{result['total_kib_per_sample']:<14.4f}")
    print("-" * 120)

    print("\nFINAL MEAN +/- SAMPLE STD "
          "(ddof=1)")
    print("\nValidation:")
    print(f"Accuracy            : "
    f"{val_accuracy_mean:.4f} "
    f"+/- "
    f"{val_accuracy_std:.4f}")
    print(f"Balanced Accuracy   : "
    f"{val_balanced_accuracy_mean:.4f} "
    f"+/- "
    f"{val_balanced_accuracy_std:.4f}")
    print("\nTest:")
    print(f"Accuracy            : "
    f"{test_accuracy_mean:.4f} "
    f"+/- "
    f"{test_accuracy_std:.4f}")
    print(f"Balanced Accuracy   : "
    f"{test_balanced_accuracy_mean:.4f} "
    f"+/- "
    f"{test_balanced_accuracy_std:.4f}")
    print(f"NO Accuracy         : "
    f"{test_NO_accuracy_mean:.4f} "
    f"+/- "
    f"{test_NO_accuracy_std:.4f}")
    print(f"YES Accuracy        : "
    f"{test_YES_accuracy_mean:.4f} "
    f"+/- "
    f"{test_YES_accuracy_std:.4f}")
    print(f"Test Loss           : "
    f"{test_loss_mean:.4f} "
    f"+/- "
    f"{test_loss_std:.4f}")
    print("\nCommunication:")
    print(f"Compression Ratio   : "
    f"{compression_ratio_mean:.2f}x "
    f"+/- "
    f"{compression_ratio_std:.2f}")
    print(f"Visual KiB/sample   : "
    f"{visual_kib_mean:.4f} "
    f"+/- "
    f"{visual_kib_std:.4f}")
    print(f"Total KiB/sample    : "
    f"{total_kib_mean:.4f} "
    f"+/- "
    f"{total_kib_std:.4f}")
    print(f"Visual Reduction    : "
    f"{visual_reduction_mean:.2f}% "
    f"+/- "
    f"{visual_reduction_std:.2f}")
    print(f"Quantization MSE    : "
    f"{quantization_mse_mean:.6f} "
    f"+/- "
    f"{quantization_mse_std:.6f}")
    print("\n" + "=" * 70)
    print("PAPER-READY RESULTS")
    print("=" * 70)
    print("Validation Accuracy        : "
    f"{100.0 * val_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_accuracy_std:.2f}%")
    print("Validation Balanced Acc.   : "
    f"{100.0 * val_balanced_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * val_balanced_accuracy_std:.2f}%")
    print("Test Accuracy              : "
    f"{100.0 * test_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_accuracy_std:.2f}%")
    print("Test Balanced Accuracy     : "
    f"{100.0 * test_balanced_accuracy_mean:.2f} "
    f"+/- "
    f"{100.0 * test_balanced_accuracy_std:.2f}%")
    print("\nFedLite configuration:")
    print(f"q={FEDLITE_Q}, "
    f"R={FEDLITE_R}, "
    f"L={FEDLITE_L}")
    print(f"Visual communication      : "
    f"{visual_kib_mean:.4f} KiB/sample")
    print(f"Total communication       : "
    f"{total_kib_mean:.4f} KiB/sample")
    print(f"Visual reduction          : "
    f"{visual_reduction_mean:.2f}%")
    print("\nSaved JSON:")
    print(RESULTS_JSON_PATH)
    print("\nSaved CSV:")
    print(RESULTS_CSV_PATH)
    print("=" * 120 + "\n")

if __name__ == "__main__":
    main()
