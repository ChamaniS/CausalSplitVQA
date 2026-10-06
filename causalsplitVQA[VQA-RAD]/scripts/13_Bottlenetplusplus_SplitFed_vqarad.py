# ============================================================
# 8_BottleNetPP_SplitFed_VQARAD_10seeds.py
#
# VQA-RAD BOTTLENET++-STYLE SPLITFED
#
# SAME DATASET SPLIT + SAME CLIENT PARTITIONS AS THE
# PREVIOUS VQA-RAD CAUSALSPLIT / FEDLITE SPLITFED EXPERIMENTS.
#
# ------------------------------------------------------------
# Dataset:
#   Closed YES / NO VQA-RAD
#
# Fixed image-disjoint split:
#   seed = 42
#
# Expected dataset sizes:
#   Train      = 817
#   Validation = 177
#   Test       = 199
#
# Client partition:
#   deterministic uniform-random
#
# Expected counts:
#
#              Train   Validation   Test
#   C1          273        59        67
#   C2          272        59        66
#   C3          272        59        66
#
# Partition seed = 42
#
# train       -> 42 + 0
# validation  -> 42 + 1000
# test        -> 42 + 2000
#
# ------------------------------------------------------------
# SplitFed:
#
#   Global rounds = 8
#   Local epochs  = 5
#   Weighted FedAvg
#
# ------------------------------------------------------------
# BOTTLENET++:
#
# CLIENT:
#
# Image
#   |
# Frozen ViT-S/16
#   |
# Z_full [B,196,384]
#   |
# reshape
#   v
# [B,384,14,14]
#   |
# Conv2d(384 -> 31, kernel=2, stride=2)
# BatchNorm
# Sigmoid
#   |
#   v
# [B,31,7,7]
#
#       >>> SPLIT POINT <<<
#
# Transmit:
#     BottleNet++ activation [B,31,7,7]
#     question embedding q [B,768]
#
# SERVER:
#
# [B,31,7,7]
#   |
# ConvTranspose2d(31 -> 384, kernel=2, stride=2)
# BatchNorm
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
# YES / NO
#
# ------------------------------------------------------------
# COMMUNICATION:
#
# BottleNet++ visual:
#   31 * 7 * 7 = 1519 float32 values
#
#   1519 * 4 / 1024
#   = 5.93359375 KiB/sample
#
# Question:
#   768 * 4 / 1024
#   = 3.00 KiB/sample
#
# Total:
#   = 8.93359375 KiB/sample
#
# CausalSplit-VQA K=4:
#   visual = 6.00 KiB
#   total  = 9.00 KiB
#
# Therefore BottleNet++ is approximately communication-matched.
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
import sys
import json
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
JSON_CANDIDATES = [
    VQARAD_ROOT / "VQA_RAD Dataset Public.json",
    VQARAD_ROOT / "VQA_RAD Dataset Public", ]
SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CLIENT_PARTITION_SEED = 42
CLIENT_ORDER = ["C1", "C2", "C3", ]
EXPECTED_CLIENT_COUNTS = {
    "train": {"C1": 273, "C2": 272, "C3": 272, },
    "validation": {"C1": 59, "C2": 59, "C3": 59, },
    "test": {"C1": 67, "C2": 66, "C3": 66, }, }
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_CLASSES = 2
GRID_SIZE = 14
NUM_PATCH_TOKENS = 196
VISUAL_DIM = 384
QUESTION_DIM = 768
BYTES_PER_FLOAT = 4
# ============================================================
# BOTTLENET++ CONFIGURATION
# ============================================================
#
# Communication-matched approximately to:
#
#   CausalSplit-VQA K=4
#   4 x 384 float32
#   = 6.00 KiB
#
# BottleNet++:
#
#   31 x 7 x 7
#   = 1519 float32
#   = 5.9336 KiB
#
# ============================================================
BOTTLENECK_CHANNELS = 31
BOTTLENECK_KERNEL_SIZE = 2
BOTTLENECK_STRIDE = 2
BOTTLENECK_HEIGHT = 7
BOTTLENECK_WIDTH = 7
BOTTLENECK_VALUES = (BOTTLENECK_CHANNELS * BOTTLENECK_HEIGHT * BOTTLENECK_WIDTH)
# ============================================================
# COMMUNICATION
# ============================================================
VISUAL_KIB_PER_SAMPLE = (BOTTLENECK_VALUES * BYTES_PER_FLOAT / 1024.0)
QUESTION_KIB_PER_SAMPLE = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
TOTAL_KIB_PER_SAMPLE = (VISUAL_KIB_PER_SAMPLE + QUESTION_KIB_PER_SAMPLE)
FULL_VISUAL_KIB_PER_SAMPLE = (NUM_PATCH_TOKENS * VISUAL_DIM * BYTES_PER_FLOAT / 1024.0)
VISUAL_REDUCTION_PERCENT = (1.0 - VISUAL_KIB_PER_SAMPLE / FULL_VISUAL_KIB_PER_SAMPLE) * 100.0
# ============================================================
# MULTI-SEED
# ============================================================
RUN_SEEDS = list(range(42, 52, ))
# ============================================================
# OUTPUT
# ============================================================
OUTPUT_DIR = (PROJECT_ROOT / "bottlenetpp_splitfed_vqarad_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_JSON = (OUTPUT_DIR / "bottlenetpp_splitfed_vqarad_all_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "bottlenetpp_splitfed_vqarad_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "bottlenetpp_splitfed_vqarad_summary.csv")
SPLIT_INFO_PATH = (OUTPUT_DIR / "vqarad_fixed_split_seed42.json")
PARTITION_INFO_PATH = (OUTPUT_DIR / "vqarad_uniform_random_client_partition.json")
# ============================================================
# REPRODUCIBILITY
# ============================================================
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
# ============================================================
# TEXT HELPERS
# ============================================================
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
# ============================================================
# FIND VQA-RAD JSON
# ============================================================
def find_vqarad_json():
    for path in JSON_CANDIDATES:
        if path.exists():
            return path
    json_files = list(VQARAD_ROOT.glob("*.json"))
    preferred = [
        path
        for path in json_files
        if ("vqa_rad" in path.name.lower() and "public" in path.name.lower())]
    if preferred:
        return preferred[0]
    if len(json_files) == 1:
        return json_files[0]
    raise FileNotFoundError("Could not find VQA-RAD JSON inside:\n"
    f"{VQARAD_ROOT}")
# ============================================================
# IMAGE LOOKUP
# ============================================================
def build_image_lookup():
    valid_extensions = {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", }
    lookup = {}
    for path in IMAGE_FOLDER.rglob("*"):
        if (path.is_file() and path.suffix.lower() in valid_extensions):
            lookup[path.name.lower()] = path
    if not lookup:
        raise RuntimeError("No VQA-RAD images found in:\n"
        f"{IMAGE_FOLDER}")
    return lookup
# ============================================================
# LOAD CLOSED YES/NO VQA-RAD
# ============================================================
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
        label = answer_to_label(answer)
        if label is None:
            skipped_open += 1
            continue
        basename = (Path(str(image_name)).name.lower())
        image_path = (image_lookup.get(basename, None, ))
        if image_path is None:
            stem = (Path(basename).stem.lower())
            candidates = [
                path
                for key, path in image_lookup.items()
                if (Path(key).stem.lower() == stem)]
            if candidates:
                image_path = (candidates[0])
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({
            "image_name": basename,
            "image_path": str(image_path),
            "question": str(question),
            "answer": ("yes" if label == 1 else "no"),
            "label": int(label), })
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
# ============================================================
# FIXED IMAGE-DISJOINT SPLIT
# ============================================================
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
    train_records = [
        row
        for row in records
        if row["image_name"] in train_images]
    val_records = [
        row
        for row in records
        if row["image_name"] in val_images]
    test_records = [
        row
        for row in records
        if row["image_name"] in test_images]
    print("\n" + "=" * 75)
    print("FIXED IMAGE-DISJOINT VQA-RAD SPLIT")
    print("=" * 75)
    print(f"Train      : "
    f"{len(train_records)}")
    print(f"Validation : "
    f"{len(val_records)}")
    print(f"Test       : "
    f"{len(test_records)}")
    expected = {
        "train": 817,
        "validation": 177,
        "test": 199, }
    actual = {
        "train": len(train_records),
        "validation": len(val_records),
        "test": len(test_records), }
    for split_name in expected:
        if (actual[split_name] != expected[split_name]):
            print(f"WARNING: {split_name} "
            f"expected "
            f"{expected[split_name]}, "
            f"found "
            f"{actual[split_name]}")
    split_info = {
        "split_seed": SPLIT_SEED,
        "train_images": sorted(train_images),
        "validation_images": sorted(val_images),
        "test_images": sorted(test_images),
        "train_size": len(train_records),
        "validation_size": len(val_records),
        "test_size": len(test_records), }
    with open(SPLIT_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(split_info, f, indent=2, )
    return (train_records, val_records, test_records,)
# ============================================================
# DATASET
# ============================================================
class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = list(records)
        self.transform = (transforms.Compose([
            transforms.Resize((224, 224,)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
                std=[0.229, 0.224, 0.225, ], ), ]))
    def __len__(self, ):
        return len(self.records)
    def __getitem__(self, index, ):
        row = (self.records[index])
        image = (Image.open(row["image_path"]).convert("RGB"))
        image = (self.transform(image))
        return {
            "image": image,
            "question": row["question"],
            "label": torch.tensor(row["label"], dtype=torch.long, ),
            "image_name": row["image_name"],
            "dataset_index": int(index), }
# ============================================================
# COLLATE
# ============================================================
def collate_fn(batch, ):
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "dataset_index": torch.tensor([sample["dataset_index"] for sample in batch], dtype=torch.long, ), }
# ============================================================
# SUBSET
# ============================================================
class DatasetSubset(Dataset):
    def __init__(self, parent, indices, ):
        self.parent = (parent)
        self.indices = list(indices)
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        return self.parent[self.indices[index]]
# ============================================================
# SAME UNIFORM-RANDOM CLIENT PARTITION
# ============================================================
def build_uniform_random_client_partition(num_samples, split, ):
    split_offsets = {
        "train": 0,
        "validation": 1000,
        "test": 2000, }
    rng = np.random.RandomState(CLIENT_PARTITION_SEED + split_offsets[split])
    shuffled = np.arange(int(num_samples))
    rng.shuffle(shuffled)
    chunks = np.array_split(shuffled, len(CLIENT_ORDER), )
    client_indices = {
        client: sorted(int(index) for index in chunk.tolist())
        for client, chunk in zip(CLIENT_ORDER, chunks, )}
    # Verify no overlap / full coverage.
    all_indices = []
    for client in CLIENT_ORDER:
        all_indices.extend(client_indices[client])
    if (len(all_indices) != num_samples):
        raise RuntimeError("Incomplete client partition.")
    if (len(set(all_indices)) != num_samples):
        raise RuntimeError("Client partition overlap detected.")
    print("\n" + "=" * 65)
    print(f"{split.upper()} "
    f"CLIENT PARTITION")
    print("=" * 65)
    for client in CLIENT_ORDER:
        actual = len(client_indices[client])
        expected = (EXPECTED_CLIENT_COUNTS[split][client])
        print(f"{client}: "
        f"{actual}")
        if actual != expected:
            print(f"WARNING: expected "
            f"{expected}")
    return client_indices
# ============================================================
# PATCH TOKENS
# ============================================================
def keep_patch_tokens_only(z, ):
    if z.ndim != 3:
        raise RuntimeError(f"Expected [B,N,D], "
        f"got {tuple(z.shape)}")
    if z.size(1) == 196:
        return z
    if z.size(1) == 197:
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196/197 ViT tokens, "
    f"got {z.size(1)}")
# ============================================================
# BOTTLENET++ ENCODER
# ============================================================
class BottleNetPPEncoder(nn.Module):
    def __init__(self, ):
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
# ============================================================
# BOTTLENET++ DECODER
# ============================================================
class BottleNetPPDecoder(nn.Module):
    def __init__(self, ):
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
# ============================================================
# COMPLETE BOTTLENET++ SPLITFED MODEL
# ============================================================
class BottleNetPPSplitFedModel(nn.Module):
    def __init__(self, ):
        super().__init__()
        # ----------------------------------------------------
        # FROZEN CLIENT ENCODERS
        # ----------------------------------------------------
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
            pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False
        # ----------------------------------------------------
        # TRAINABLE BOTTLENET++
        # ----------------------------------------------------
        self.bottleneck_encoder = (BottleNetPPEncoder())
        self.bottleneck_decoder = (BottleNetPPDecoder())
        # ----------------------------------------------------
        # VQA-RAD REGULARIZATION
        # ----------------------------------------------------
        self.visual_dropout = (nn.Dropout(REPRESENTATION_DROPOUT))
        self.question_dropout = (nn.Dropout(REPRESENTATION_DROPOUT))
        # ----------------------------------------------------
        # TRAINABLE SERVER
        # ----------------------------------------------------
        self.vqa_model = (ServerVQAModel(visual_dim=VISUAL_DIM,
            question_dim=QUESTION_DIM,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, ))
    def forward(self, images, questions, ):
        device = (images.device)
        # Frozen feature extraction.
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z_full = (self.vision_encoder(images))
            z_full = (keep_patch_tokens_only(z_full))
            q = (self.question_encoder(questions, device, ))
        batch_size = (z_full.size(0))
        # ----------------------------------------------------
        # ViT sequence -> spatial feature map
        # ----------------------------------------------------
        spatial = (z_full.reshape(batch_size, GRID_SIZE, GRID_SIZE, VISUAL_DIM, ).permute(0, 3, 1, 2, ).contiguous())
        # ----------------------------------------------------
        # CLIENT-SIDE BOTTLENET++ ENCODER
        #
        # This is the visual tensor transmitted at split point.
        # ----------------------------------------------------
        compressed = (self.bottleneck_encoder(spatial))
        # Reliable identity communication channel:
        transmitted = (compressed)
        # ----------------------------------------------------
        # SERVER-SIDE DECODER
        # ----------------------------------------------------
        reconstructed_map = (self.bottleneck_decoder(transmitted))
        z_reconstructed = (
            reconstructed_map.permute(0, 2, 3, 1, ).contiguous().reshape(batch_size, NUM_PATCH_TOKENS, VISUAL_DIM, ))
        z_reconstructed = (self.visual_dropout(z_reconstructed))
        q = (self.question_dropout(q))
        logits = (self.vqa_model(z_reconstructed, q, ))
        return (logits, compressed,)
# ============================================================
# FEDERATED TRAINABLE STATE
#
# Frozen ViT / DistilBERT are excluded.
# ============================================================
def get_trainable_state(model, ):
    allowed_prefixes = (
        "bottleneck_encoder.",
        "bottleneck_decoder.",
        "vqa_model.",)
    state = {}
    for name, tensor in (model.state_dict().items()):
        if name.startswith(allowed_prefixes):
            state[name] = (tensor.detach().cpu().clone())
    return state
def load_trainable_state(model, trainable_state, ):
    model_state = (model.state_dict())
    for name, tensor in (trainable_state.items()):
        model_state[name] = (tensor.to(model_state[name].device))
    model.load_state_dict(model_state, strict=True, )
# ============================================================
# WEIGHTED FEDAVG
# ============================================================
def weighted_fedavg(local_states, sample_counts, ):
    if not local_states:
        raise RuntimeError("No local states supplied.")
    total_samples = float(sum(sample_counts))
    averaged = {}
    for key in (local_states[0].keys()):
        reference = (local_states[0][key])
        # BatchNorm num_batches_tracked is integer.
        if not torch.is_floating_point(reference):
            averaged[key] = (reference.clone())
            continue
        value = torch.zeros_like(reference)
        for state, count in zip(local_states, sample_counts, ):
            weight = (float(count) / total_samples)
            value += (state[key] * weight)
        averaged[key] = value
    return averaged
# ============================================================
# DATALOADERS
# ============================================================
def build_client_loaders(dataset, client_indices, shuffle, seed, ):
    loaders = {}
    for client_number, client in enumerate(CLIENT_ORDER):
        subset = (DatasetSubset(dataset, client_indices[client], ))
        generator = None
        if shuffle:
            generator = (make_generator(int(seed) + client_number * 10000))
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
# ============================================================
# BALANCED ACCURACY
# ============================================================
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
# ============================================================
# TRAIN ONE LOCAL CLIENT
# ============================================================
def train_local_client(global_trainable_state, dataloader, device, client_seed, ):
    set_seed(client_seed)
    local_model = (BottleNetPPSplitFedModel().to(device))
    load_trainable_state(local_model, global_trainable_state, )
    trainable_parameters = [
        parameter
        for parameter in local_model.parameters()
        if parameter.requires_grad]
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
    # Same CE treatment as the previous VQA-RAD SplitFed
    # communication baselines.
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
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=5.0, )
            optimizer.step()
            batch_size = int(labels.size(0))
            total_loss += (float(loss.item()) * batch_size)
            predictions = (logits.argmax(dim=1))
            total_correct += int((predictions == labels).sum().item())
            total_samples += (batch_size)
    local_state = (get_trainable_state(local_model))
    metrics = {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ), }
    del local_model
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (local_state, metrics,)
# ============================================================
# EVALUATION
# ============================================================
@torch.no_grad()
def evaluate(model, dataloader, device, ):
    model.eval()
    criterion = (nn.CrossEntropyLoss())
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    predictions_all = []
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _,) = (model(images, questions, ))
        loss = (criterion(logits, labels, ))
        predictions = (logits.argmax(dim=1))
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_samples += (batch_size)
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(predictions.detach().cpu().tolist())
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    predictions_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == predictions_np).mean())
    balanced_accuracy = (calculate_balanced_accuracy(labels_np, predictions_np, ))
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy), }
# ============================================================
# PER-CLIENT EVALUATION
# ============================================================
def evaluate_clients(model, dataset, client_indices, device, ):
    loaders = (build_client_loaders(dataset=dataset,
        client_indices=client_indices,
        shuffle=False,
        seed=0, ))
    results = {}
    for client in CLIENT_ORDER:
        results[client] = (evaluate(model=model,
            dataloader=loaders[client],
            device=device, ))
    return results
# ============================================================
# RUN ONE SEED
# ============================================================
def run_one_seed(seed, train_dataset, train_indices, val_dataset, val_indices, test_dataset, test_indices, device, ):
    print("\n\n" + "#" * 95)
    print(f"VQA-RAD BOTTLENET++ "
    f"SPLITFED | SEED {seed}")
    print("#" * 95)
    set_seed(seed)
    # ========================================================
    # INITIAL GLOBAL MODEL
    # ========================================================
    global_model = (BottleNetPPSplitFedModel().to(device))
    global_trainable_state = (get_trainable_state(global_model))
    train_loaders = (build_client_loaders(dataset=train_dataset,
        client_indices=train_indices,
        shuffle=True,
        seed=seed, ))
    val_loader = (build_full_loader(val_dataset))
    test_loader = (build_full_loader(test_dataset))
    client_train_sizes = {
        client: len(train_indices[client])
        for client in CLIENT_ORDER}
    # ========================================================
    # CHECKPOINT
    # ========================================================
    checkpoint_path = (OUTPUT_DIR / ("bottlenetpp_splitfed_vqarad_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    history = []
    # ========================================================
    # GLOBAL ROUNDS
    # ========================================================
    for round_index in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 85)
        print(f"SEED {seed} | "
        f"ROUND "
        f"{round_index}/"
        f"{NUM_ROUNDS}")
        print("=" * 85)
        local_states = []
        local_counts = []
        local_metrics = {}
        # ====================================================
        # LOCAL CLIENT TRAINING
        # ====================================================
        for client_number, client in enumerate(CLIENT_ORDER):
            print(f"\nClient {client}")
            client_seed = (int(seed) + round_index * 100 + client_number)
            (local_state, metrics,) = (train_local_client(global_trainable_state=global_trainable_state,
                dataloader=train_loaders[client],
                device=device,
                client_seed=client_seed, ))
            local_states.append(local_state)
            local_counts.append(client_train_sizes[client])
            local_metrics[client] = (metrics)
            print(f"  Samples        : "
            f"{client_train_sizes[client]}")
            print(f"  Local loss     : "
            f"{metrics['loss']:.4f}")
            print(f"  Local accuracy : "
            f"{metrics['accuracy']:.4f}")
        # ====================================================
        # WEIGHTED FEDAVG
        # ====================================================
        global_trainable_state = (weighted_fedavg(local_states=local_states,
            sample_counts=local_counts, ))
        load_trainable_state(global_model, global_trainable_state, )
        # ====================================================
        # VALIDATION
        # ====================================================
        val_metrics = (evaluate(model=global_model,
            dataloader=val_loader,
            device=device, ))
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
        # ====================================================
        # SAME SPLITFED SELECTION RULE AS YOUR FEDLITE RUN:
        #
        # primary   = validation accuracy
        # tie-break = lower validation loss
        # ====================================================
        improved = (val_metrics["accuracy"] > best_val_accuracy + 1e-8)
        tied_better_loss = (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-8
                            and
                            val_metrics["loss"] < best_val_loss)
        if (improved or tied_better_loss):
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_index)
            torch.save({
                "dataset": "VQA-RAD",
                "method": ("BottleNet++-style "
                           "SplitFed"),
                "seed": int(seed),
                "split_seed": int(SPLIT_SEED),
                "client_partition_seed": int(CLIENT_PARTITION_SEED),
                "best_round": int(best_round),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "global_trainable_state": global_trainable_state,
                "configuration": {
                    "num_rounds": int(NUM_ROUNDS),
                    "local_epochs": int(LOCAL_EPOCHS),
                    "batch_size": int(BATCH_SIZE),
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                    "representation_dropout": float(REPRESENTATION_DROPOUT),
                    "bottleneck_channels": int(BOTTLENECK_CHANNELS),
                    "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
                    "compressed_values": int(BOTTLENECK_VALUES),
                    "visual_kib": float(VISUAL_KIB_PER_SAMPLE),
                    "total_kib": float(TOTAL_KIB_PER_SAMPLE), }, },
                str(checkpoint_path), )
            print(f"\n>>> Best global round "
            f"updated: {best_round}")
        del local_states
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # ========================================================
    # LOAD BEST GLOBAL STATE
    # ========================================================
    checkpoint = (torch.load(str(checkpoint_path), map_location="cpu", ))
    load_trainable_state(global_model, checkpoint["global_trainable_state"], )
    # ========================================================
    # FINAL VALIDATION
    # ========================================================
    final_val = (evaluate(model=global_model,
        dataloader=val_loader,
        device=device, ))
    # ========================================================
    # FINAL TEST
    # ========================================================
    final_test = (evaluate(model=global_model,
        dataloader=test_loader,
        device=device, ))
    # ========================================================
    # PER-CLIENT TEST
    # ========================================================
    client_test = (evaluate_clients(model=global_model,
        dataset=test_dataset,
        client_indices=test_indices,
        device=device, ))
    result = {
        "seed": int(seed),
        "best_round": int(best_round),
        "validation_loss": float(final_val["loss"]),
        "validation_accuracy": float(final_val["accuracy"]),
        "validation_balanced_accuracy": float(final_val["balanced_accuracy"]),
        "test_loss": float(final_test["loss"]),
        "test_accuracy": float(final_test["accuracy"]),
        "test_balanced_accuracy": float(final_test["balanced_accuracy"]),
        "C1_test_accuracy": float(client_test["C1"]["accuracy"]),
        "C2_test_accuracy": float(client_test["C2"]["accuracy"]),
        "C3_test_accuracy": float(client_test["C3"]["accuracy"]),
        "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT),
        "checkpoint": str(checkpoint_path),
        "history": history, }
    print("\n" + "=" * 85)
    print(f"SEED {seed} FINAL RESULT")
    print("=" * 85)
    print(f"Best round             : "
    f"{best_round}")
    print(f"Validation Accuracy    : "
    f"{result['validation_accuracy']:.4f}")
    print(f"Validation Bal. Acc.   : "
    f"{result['validation_balanced_accuracy']:.4f}")
    print(f"Test Accuracy          : "
    f"{result['test_accuracy']:.4f}")
    print(f"Test Balanced Acc.     : "
    f"{result['test_balanced_accuracy']:.4f}")
    print(f"C1 Test Accuracy       : "
    f"{result['C1_test_accuracy']:.4f}")
    print(f"C2 Test Accuracy       : "
    f"{result['C2_test_accuracy']:.4f}")
    print(f"C3 Test Accuracy       : "
    f"{result['C3_test_accuracy']:.4f}")
    print(f"Visual KiB/sample      : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample       : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print(f"Visual reduction       : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    del global_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
# ============================================================
# MEAN +/- SAMPLE STD
# ============================================================
def mean_std(values, ):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    if len(values) > 1:
        std = float(np.std(values, ddof=1, ))
    else:
        std = 0.0
    return (mean, std,)
# ============================================================
# BUILD SUMMARY
# ============================================================
def build_summary(all_results, ):
    metrics = [
        "validation_accuracy",
        "validation_balanced_accuracy",
        "test_accuracy",
        "test_balanced_accuracy",
        "C1_test_accuracy",
        "C2_test_accuracy",
        "C3_test_accuracy", ]
    summary = {
        "experiment": ("VQA-RAD BottleNet++-style "
                       "SplitFed 10-seed experiment"),
        "seeds": RUN_SEEDS,
        "num_seeds": len(RUN_SEEDS),
        "split_seed": SPLIT_SEED,
        "client_partition_seed": CLIENT_PARTITION_SEED,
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
            "hidden_dim": SERVER_HIDDEN_DIM,
            "dropout": REPRESENTATION_DROPOUT, }, }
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
    best_round_mean, best_round_std = (mean_std(best_rounds))
    summary["best_round"] = {
        "mean": best_round_mean,
        "std": best_round_std,
        "values": best_rounds, }
    return summary
# ============================================================
# CSV
# ============================================================
def save_summary_csv(all_results, summary, ):
    fields = [
        "seed",
        "best_round",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "test_accuracy",
        "test_balanced_accuracy",
        "C1_test_accuracy",
        "C2_test_accuracy",
        "C3_test_accuracy",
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
                "C1_test_accuracy": result["C1_test_accuracy"],
                "C2_test_accuracy": result["C2_test_accuracy"],
                "C3_test_accuracy": result["C3_test_accuracy"],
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
            "C1_test_accuracy": summary["C1_test_accuracy"]["mean"],
            "C2_test_accuracy": summary["C2_test_accuracy"]["mean"],
            "C3_test_accuracy": summary["C3_test_accuracy"]["mean"],
            "visual_KiB": VISUAL_KIB_PER_SAMPLE,
            "total_KiB": TOTAL_KIB_PER_SAMPLE, })
        writer.writerow({
            "seed": "STD",
            "validation_accuracy": summary["validation_accuracy"]["std"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["std"],
            "C1_test_accuracy": summary["C1_test_accuracy"]["std"],
            "C2_test_accuracy": summary["C2_test_accuracy"]["std"],
            "C3_test_accuracy": summary["C3_test_accuracy"]["std"], })
# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 105)
    print("VQA-RAD BOTTLENET++-STYLE "
          "SPLITFED | 10 SEEDS")
    print("=" * 105)
    print(f"Split seed            : "
    f"{SPLIT_SEED}")
    print(f"Partition seed        : "
    f"{CLIENT_PARTITION_SEED}")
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
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Question KiB/sample   : "
    f"{QUESTION_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample      : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print(f"Visual reduction      : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print(f"Training seeds        : "
    f"{RUN_SEEDS}")
    print("=" * 105)
    # ========================================================
    # DEVICE
    # ========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA:", torch.version.cuda, )
    # ========================================================
    # DATA
    # ========================================================
    records = (load_closed_vqarad_records())
    (train_records, val_records, test_records,) = (image_disjoint_split(records))
    train_dataset = (VQARadDataset(train_records))
    val_dataset = (VQARadDataset(val_records))
    test_dataset = (VQARadDataset(test_records))
    # ========================================================
    # FIXED CLIENT PARTITIONS
    # ========================================================
    train_indices = (build_uniform_random_client_partition(num_samples=len(train_dataset),
        split="train", ))
    val_indices = (build_uniform_random_client_partition(num_samples=len(val_dataset),
        split="validation", ))
    test_indices = (build_uniform_random_client_partition(num_samples=len(test_dataset),
        split="test", ))
    partition_info = {
        "partition_seed": CLIENT_PARTITION_SEED,
        "strategy": "deterministic_uniform_random",
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices, }
    with open(PARTITION_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(partition_info, f, indent=2, )
    # ========================================================
    # 10 TRAINING SEEDS
    # ========================================================
    all_results = []
    for run_number, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 105)
        print(f"RUN "
        f"{run_number}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 105)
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
                "runs": all_results,
            }, f, indent=2, )
    # ========================================================
    # SUMMARY
    # ========================================================
    summary = (build_summary(all_results))
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    save_summary_csv(all_results, summary, )
    # ========================================================
    # FINAL PRINT
    # ========================================================
    print("\n\n" + "=" * 105)
    print("FINAL VQA-RAD BOTTLENET++ "
          "SPLITFED RESULTS")
    print("=" * 105)
    print("\nValidation Accuracy:")
    print(f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("\nValidation Balanced Accuracy:")
    print(f"{100.0 * summary['validation_balanced_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_balanced_accuracy']['std']:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * summary['test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("\nTest Balanced Accuracy:")
    print(f"{100.0 * summary['test_balanced_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_balanced_accuracy']['std']:.2f}%")
    print("\nClient Test Accuracy:")
    print(f"C1 : "
    f"{100.0 * summary['C1_test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['C1_test_accuracy']['std']:.2f}%")
    print(f"C2 : "
    f"{100.0 * summary['C2_test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['C2_test_accuracy']['std']:.2f}%")
    print(f"C3 : "
    f"{100.0 * summary['C3_test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['C3_test_accuracy']['std']:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f}")
    print(f"Total KiB/sample  : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f}")
    print(f"Visual reduction  : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\n" + "=" * 75)
    print("PAPER-READY RESULTS")
    print("=" * 75)
    print("BottleNet++ SplitFed Val Acc.  : "
    f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("BottleNet++ SplitFed Test Acc. : "
    f"{100.0 * summary['test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("Visual communication           : "
    f"{VISUAL_KIB_PER_SAMPLE:.4f} KiB/sample")
    print("Total communication            : "
    f"{TOTAL_KIB_PER_SAMPLE:.4f} KiB/sample")
    print("Visual reduction               : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\nSaved:")
    print(RESULTS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print(PARTITION_INFO_PATH)
    print("=" * 105 + "\n")
# ============================================================
# ENTRY
# ============================================================
if __name__ == "__main__":
    main()
