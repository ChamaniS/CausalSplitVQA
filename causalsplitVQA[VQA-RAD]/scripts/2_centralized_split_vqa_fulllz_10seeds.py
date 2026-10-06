# ============================================================
# 2_centralized_split_vqa_fullZ_VQARAD_10SEEDS.py
#
# CausalSplit-VQA Baseline
# VQA-RAD CENTRALIZED SPLIT VQA WITH FULL Z | 10 SEEDS
#
# PURPOSE
# -------
# This is the "Centralized Split VQA" baseline for the final table.
#
# It intentionally DOES NOT use:
#   - Stage 2 grounding
#   - Stage 3 counterfactual analysis
#   - Stage 4 MCSR
#   - Stage 5 sufficiency/necessity verification
#   - Z_min
#   - SplitFed / FedAvg
#
# PIPELINE
# --------
#
#   CLIENT SIDE
#   -----------
#   Image ----------------> Frozen ViT ----------> Z_full [B,196,384]
#   Question -------------> Frozen DistilBERT ---> q      [B,768]
#
#                              SPLIT POINT
#                                  |
#                                  | transmit FULL Z + q
#                                  v
#
#   SERVER SIDE
#   -----------
#   Z_full + q -----------> Trainable ServerVQAModel ---> Yes/No
#
#
# IMPORTANT FAIRNESS
# ------------------
# * Uses the SAME fixed VQA-RAD image-disjoint split as the centralized
#   baseline: split seed = 42.
# * Uses the SAME ServerVQAModel architecture as the normal centralized
#   Full-Z baseline.
# * Uses weighted CE, hidden_dim=192, dropout=0.20, AdamW, LR=1e-4,
#   weight decay=5e-4, and early stopping by validation balanced accuracy.
# * Ten training seeds are used: 42..51.
# * The frozen client representation Z_full and q are precomputed ONCE.
#
# COMMUNICATION
# -------------
# Full Z:
#   196 x 384 float32 = 75,264 values
#   75,264 x 4 bytes = 301,056 bytes = 294.00 KiB
#
# q:
#   768 float32 = 3,072 bytes = 3.00 KiB
#
# Total split payload:
#   297.00 KiB/sample
#
# NOTE:
# This baseline is expected to be very close to the ordinary centralized
# Full-Z VQA result because the model computation is the same; the only
# difference is that we explicitly place a client/server split boundary
# between the frozen encoders and the trainable server.
# ============================================================
import sys
import json
import csv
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

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = (VQARAD_ROOT / "VQA_RAD Image Folder")
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]
SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BASE_RUN_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_RUN_SEED, BASE_RUN_SEED + NUM_SEEDS, ))

FEATURE_BATCH_SIZE = 8
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 7
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_WORKERS = 0
NUM_CLASSES = 2
BYTES_PER_FLOAT = 4

OUTPUT_DIR = (PROJECT_ROOT / "step2_centralized_split_vqa_fullZ_vqarad_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
SPLIT_INFO_PATH = (OUTPUT_DIR / "vqarad_fixed_image_disjoint_split_seed42.json")
ALL_RUNS_JSON = (OUTPUT_DIR / "centralized_split_fullZ_vqarad_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "centralized_split_fullZ_vqarad_10seed_mean_std.json")
SUMMARY_CSV = (OUTPUT_DIR / "centralized_split_fullZ_vqarad_10seed_mean_std.csv")

def set_global_seed(seed, ):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def normalize_text(text, ):
    return " ".join(str(text).strip().lower().split())

def answer_to_label(answer, ):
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
    raise FileNotFoundError(f"Could not find the VQA-RAD JSON inside:\n{VQARAD_ROOT}")

def build_image_lookup():
    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", }
    lookup = {}
    for path in IMAGE_FOLDER.rglob("*"):
        if (path.is_file() and path.suffix.lower() in valid_extensions):
            lookup[path.name.lower()] = path
    if not lookup:
        raise RuntimeError(f"No image files found inside:\n{IMAGE_FOLDER}")
    return lookup


def load_closed_vqarad_records():
    json_path = find_vqarad_json()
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
            raise RuntimeError("JSON loaded, but no record list was found.")
    else:
        raise RuntimeError("Unexpected VQA-RAD JSON structure.")
    image_lookup = build_image_lookup()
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
        basename = Path(str(image_name)).name.lower()
        image_path = image_lookup.get(basename, None, )
        if image_path is None:
            stem = Path(basename).stem.lower()
            matching_paths = [p for key, p in image_lookup.items() if Path(key).stem.lower() == stem]
            if matching_paths:
                image_path = matching_paths[0]
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({"image_name": basename, "image_path": str(image_path), "question": str(question),
            "answer": "yes" if label == 1 else "no", "label": int(label), })
    print(f"Raw JSON records       : {len(rows)}")
    print(f"Closed YES/NO records : {len(records)}")
    print(f"Skipped open answers  : {skipped_open}")
    print(f"Skipped missing fields: {skipped_missing}")
    print(f"Skipped missing images: {skipped_missing_image}")
    counts = Counter(row["label"] for row in records)
    print(f"Answer distribution   : "
    f"NO={counts[0]} | YES={counts[1]}")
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
    train_images = set(unique_images[:
                                     num_train])
    val_images = set(unique_images[num_train:
                                   num_train + num_val])
    test_images = set(unique_images[num_train + num_val:])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [row for row in records if row["image_name"] in train_images]
    val_records = [row for row in records if row["image_name"] in val_images]
    test_records = [row for row in records if row["image_name"] in test_images]
    print("\nFIXED IMAGE-DISJOINT SPLIT")
    print(f"Split seed        : {SPLIT_SEED}")
    print(f"Total images      : {num_images}")
    print(f"Train images      : {len(train_images)}")
    print(f"Validation images : {len(val_images)}")
    print(f"Test images       : {len(test_images)}")
    print("\nQA pairs:")
    print(f"Train      : {len(train_records)}")
    print(f"Validation : {len(val_records)}")
    print(f"Test       : {len(test_records)}")
    for split_name, split_records in [("Train", train_records,), ("Validation", val_records,),
        ("Test", test_records,), ]:
        counts = Counter(row["label"] for row in split_records)
        print(f"{split_name:<10} "
        f"NO={counts[0]} | YES={counts[1]}")
    split_info = {"split_seed": int(SPLIT_SEED), "train_ratio": float(TRAIN_RATIO), "val_ratio": float(VAL_RATIO),
        "test_ratio": float(TEST_RATIO), "train_images": sorted(train_images), "val_images": sorted(val_images),
        "test_images": sorted(test_images), }
    with open(SPLIT_INFO_PATH, "w", encoding="utf-8", ) as f:
        json.dump(split_info, f, indent=2, )
    print("\nExact fixed split saved:")
    print(SPLIT_INFO_PATH)
    return (train_records, val_records, test_records,)


class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = records
        self.transform = transforms.Compose([transforms.Resize((224, 224,)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], ), ])

    def __len__(self, ):
        return len(self.records)

    def __getitem__(self, index, ):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)
        return {"image": image, "question": row["question"], "label": torch.tensor(row["label"], dtype=torch.long, ),
            "answer": row["answer"], "img_name": row["image_name"], "dataset_index": int(index), }


def raw_collate(batch, ):
    return {"image": torch.stack([x["image"] for x in batch]), "question": [x["question"] for x in batch],
        "label": torch.stack([x["label"] for x in batch]).long(), "img_name": [x["img_name"] for x in batch],
        "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }


# ============================================================
# CLIENT SIDE
# ============================================================
class SplitVQAClient(nn.Module):
    """
    Client contains ONLY frozen encoders.
    Output crossing split point:
        Z_full : [B,196,384]
        q      : [B,768]
    """

    def __init__(self, ):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, images, questions, ):
        device = images.device
        z_full = self.vision_encoder(images)
        q = self.question_encoder(questions, device, )
        return (z_full, q,)


class CachedSplitDataset(Dataset):
    def __init__(self, z_full, q, labels, img_names, questions, dataset_indices, ):
        self.z_full = z_full
        self.q = q
        self.labels = labels
        self.img_names = list(img_names)
        self.questions = list(questions)
        self.dataset_indices = list(dataset_indices)

    def __len__(self, ):
        return int(self.labels.size(0))

    def __getitem__(self, index, ):
        return {"z_full": self.z_full[index], "q": self.q[index], "label": self.labels[index],
            "img_name": self.img_names[index], "question": self.questions[index],
            "dataset_index": int(self.dataset_indices[index]), }


def cached_collate(batch, ):
    return {"z_full": torch.stack([x["z_full"] for x in batch]), "q": torch.stack([x["q"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(), "img_name": [x["img_name"] for x in batch],
        "question": [x["question"] for x in batch],
        "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }


@torch.no_grad()
def precompute_split(split_name, raw_dataset, client, device, ):
    loader = DataLoader(raw_dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=raw_collate, )
    z_all = []
    q_all = []
    labels_all = []
    img_names_all = []
    questions_all = []
    dataset_indices_all = []
    print("\n" + "=" * 105)
    print(f"PRECOMPUTING FULL-Z SPLIT ACTIVATIONS | "
    f"{split_name.upper()}")
    print("=" * 105)
    client.eval()
    total_seen = 0
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1)
        questions = batch["question"]
        (z_full, q,) = client(images, questions, )
        z_all.append(z_full.detach().cpu())
        q_all.append(q.detach().cpu())
        labels_all.append(labels.detach().cpu())
        for b in range(len(questions)):
            img_names_all.append(str(batch["img_name"][b]))
            questions_all.append(str(questions[b]))
            dataset_indices_all.append(int(batch["dataset_index"][b]))
        total_seen += len(questions)
        if (batch_idx + 1) % 25 == 0:
            print(f"  {total_seen}/"
            f"{len(raw_dataset)}")
    cached = CachedSplitDataset(z_full=torch.cat(z_all, dim=0, ), q=torch.cat(q_all, dim=0, ),
        labels=torch.cat(labels_all, dim=0, ), img_names=img_names_all, questions=questions_all,
        dataset_indices=dataset_indices_all, )
    print(f"{split_name.upper()} samples : "
    f"{len(cached)}")
    print("Z_full shape :", list(cached.z_full.shape[1:]), )
    print("q shape      :", list(cached.q.shape[1:]), )
    return cached


# ============================================================
# SERVER SIDE
# ============================================================
class SplitVQAServer(nn.Module):
    """
    Server receives full Z and q across the split point.
    We intentionally use the SAME ServerVQAModel as the supplied
    centralized VQA baseline.
    """

    def __init__(self, visual_dim, question_dim, ):
        super().__init__()
        # Same representation dropout used by the VQA-RAD baseline.
        self.visual_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.question_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.vqa_model = ServerVQAModel(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, )

    def forward(self, z_full, q, ):
        z_full = self.visual_dropout(z_full)
        q = self.question_dropout(q)
        return self.vqa_model(z_full, q, )


def compute_class_weights(train_records, device, ):
    counts = Counter(row["label"] for row in train_records)
    total = len(train_records)
    weights = []
    for cls in [0, 1, ]:
        n_cls = counts[cls]
        if n_cls == 0:
            weights.append(1.0)
        else:
            weights.append(total / (2.0 * n_cls))
    weights = torch.tensor(weights, dtype=torch.float32, device=device, )
    print("\nClass weights:")
    print(f"NO  : {weights[0].item():.4f}")
    print(f"YES : {weights[1].item():.4f}")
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
    for cls, name in [(0, "NO",), (1, "YES",), ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            output[name] = None
        else:
            output[name] = float((predictions[mask] == cls).mean())
    return output


def train_one_epoch(server, loader, optimizer, criterion, device, ):
    server.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        z_full = batch["z_full"].to(device)
        q = batch["q"].to(device)
        labels = batch["label"].to(device)
        logits = server(z_full, q, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(server.parameters(), max_norm=5.0, )
        optimizer.step()
        pred = logits.argmax(dim=-1)
        bs = labels.size(0)
        total_loss += (float(loss.item()) * bs)
        total_correct += int((pred == labels).sum().item())
        total_samples += bs
    return {"loss": total_loss / max(total_samples, 1, ), "accuracy": total_correct / max(total_samples, 1, ), }


@torch.no_grad()
def evaluate(server, loader, criterion, device, ):
    server.eval()
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    predictions_all = []
    for batch in loader:
        z_full = batch["z_full"].to(device)
        q = batch["q"].to(device)
        labels = batch["label"].to(device)
        logits = server(z_full, q, )
        loss = criterion(logits, labels, )
        pred = logits.argmax(dim=-1)
        bs = labels.size(0)
        total_loss += (float(loss.item()) * bs)
        total_samples += bs
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(pred.detach().cpu().tolist())
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    predictions_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == predictions_np).mean())
    balanced_accuracy = calculate_balanced_accuracy(labels_np, predictions_np, )
    class_accuracy = calculate_class_accuracy(labels_np, predictions_np, )
    return {"loss": total_loss / max(total_samples, 1, ), "accuracy": accuracy, "balanced_accuracy": balanced_accuracy,
        "NO_accuracy": class_accuracy["NO"], "YES_accuracy": class_accuracy["YES"], }


def communication_profile(num_visual_tokens, visual_dim, question_dim, ):
    visual_values = (int(num_visual_tokens) * int(visual_dim))
    visual_bytes = (visual_values * BYTES_PER_FLOAT)
    question_values = int(question_dim)
    question_bytes = (question_values * BYTES_PER_FLOAT)
    total_bytes = (visual_bytes + question_bytes)
    return {"num_transmitted_visual_tokens": int(num_visual_tokens), "visual_dim": int(visual_dim),
        "question_dim": int(question_dim), "visual_values_per_sample": int(visual_values),
        "visual_payload_bytes_per_sample": int(visual_bytes),
        "visual_payload_kib_per_sample": float(visual_bytes / 1024.0),
        "question_payload_bytes_per_sample": int(question_bytes),
        "question_payload_kib_per_sample": float(question_bytes / 1024.0),
        "total_payload_bytes_per_sample": int(total_bytes),
        "total_payload_kib_per_sample": float(total_bytes / 1024.0), }


def mean_std(values, ):
    arr = np.asarray(values, dtype=np.float64, )
    if arr.size == 0:
        return (float("nan"), float("nan"),)
    if arr.size == 1:
        return (float(arr[0]), 0.0,)
    return (float(arr.mean()), float(arr.std(ddof=1)),)


def run_one_seed(run_seed, train_cached, val_cached, test_cached, train_records, visual_dim, question_dim, device, ):
    run_seed = int(run_seed)
    print("\n" + "#" * 110)
    print(f"CENTRALIZED SPLIT VQA | "
    f"FULL Z | VQA-RAD | "
    f"RUN SEED={run_seed}")
    print("#" * 110)
    set_global_seed(run_seed)
    seed_dir = (OUTPUT_DIR / f"seed_{run_seed}")
    seed_dir.mkdir(parents=True, exist_ok=True, )
    checkpoint_path = (seed_dir / "centralized_split_fullZ_best.pth")
    history_path = (seed_dir / "training_history.json")
    train_generator = torch.Generator()
    train_generator.manual_seed(run_seed + 100000)
    train_loader = DataLoader(train_cached, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=cached_collate, generator=train_generator, )
    val_loader = DataLoader(val_cached, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate, )
    test_loader = DataLoader(test_cached, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate, )
    # Re-seed immediately before server construction.
    set_global_seed(run_seed)
    server = (SplitVQAServer(visual_dim=visual_dim, question_dim=question_dim, ).to(device))
    trainable_parameters = [p for p in server.parameters() if p.requires_grad]
    print("Trainable server parameters:", f"{sum(p.numel() for p in trainable_parameters):,}")
    class_weights = compute_class_weights(train_records, device, )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    best_val_balanced_accuracy = -1.0
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = train_one_epoch(server=server, loader=train_loader, optimizer=optimizer, criterion=criterion,
            device=device, )
        val_metrics = evaluate(server=server, loader=val_loader, criterion=criterion, device=device, )
        print(f"Seed {run_seed} | "
        f"Epoch "
        f"{epoch:02d}/"
        f"{NUM_EPOCHS:02d} | "
        f"Train loss="
        f"{train_metrics['loss']:.4f} | "
        f"Train acc="
        f"{train_metrics['accuracy']:.4f} | "
        f"Val loss="
        f"{val_metrics['loss']:.4f} | "
        f"Val acc="
        f"{val_metrics['accuracy']:.4f} | "
        f"Val bal acc="
        f"{val_metrics['balanced_accuracy']:.4f}")
        history.append({"epoch": int(epoch), "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]), "validation": val_metrics, })
        # Match the original VQA-RAD baseline:
        # primary selection = validation balanced accuracy.
        improved = (val_metrics["balanced_accuracy"] > best_val_balanced_accuracy + 1e-6)
        tied_balanced = (abs(val_metrics["balanced_accuracy"] - best_val_balanced_accuracy) <= 1e-6)
        better_accuracy_tie = (tied_balanced and val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        exact_accuracy_tie_better_loss = (
                tied_balanced and abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12 and val_metrics[
            "loss"] < best_val_loss)
        if (improved or better_accuracy_tie or exact_accuracy_tie_better_loss):
            best_val_balanced_accuracy = float(val_metrics["balanced_accuracy"])
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"experiment": "centralized_split_vqa_fullZ", "dataset": "VQA-RAD", "run_seed": int(run_seed),
                "split_seed": int(SPLIT_SEED), "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_balanced_accuracy": float(best_val_balanced_accuracy), "best_val_loss": float(best_val_loss),
                "server_state_dict": server.state_dict(), "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                "representation_dropout": float(REPRESENTATION_DROPOUT),
                "communication": communication_profile(num_visual_tokens=train_cached.z_full.shape[1],
                    visual_dim=visual_dim, question_dim=question_dim, ), }, str(checkpoint_path), )
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print(f"Early stopping after "
            f"{EARLY_STOPPING_PATIENCE} epochs "
            f"without validation balanced-accuracy improvement.")
            break
    with open(history_path, "w", encoding="utf-8", ) as f:
        json.dump(history, f, indent=2, )
    best_checkpoint = torch.load(str(checkpoint_path), map_location=device, )
    server.load_state_dict(best_checkpoint["server_state_dict"], strict=True, )
    final_val = evaluate(server=server, loader=val_loader, criterion=criterion, device=device, )
    final_test = evaluate(server=server, loader=test_loader, criterion=criterion, device=device, )
    print("\n" + "=" * 90)
    print(f"FINAL | CENTRALIZED SPLIT VQA | "
    f"VQA-RAD | SEED={run_seed}")
    print("=" * 90)
    print(f"Best epoch              : "
    f"{best_epoch}")
    print(f"Validation accuracy     : "
    f"{final_val['accuracy']:.4f}")
    print(f"Validation balanced acc : "
    f"{final_val['balanced_accuracy']:.4f}")
    print(f"Test accuracy           : "
    f"{final_test['accuracy']:.4f}")
    print(f"Test balanced acc       : "
    f"{final_test['balanced_accuracy']:.4f}")
    print("=" * 90)
    result = {"run_seed": int(run_seed), "best_epoch": int(best_epoch), "validation": final_val, "test": final_test,
        "checkpoint": str(checkpoint_path), "history": str(history_path), }
    del (server, optimizer, criterion,)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def aggregate_runs(all_runs, communication, ):
    summary = {"experiment": "VQA-RAD_Centralized_Split_VQA_FullZ_10seeds", "dataset": "VQA-RAD", "setting": "Split",
        "representation_sent": "Full Z + q", "num_runs": int(len(all_runs)),
        "run_seeds": [int(r["run_seed"]) for r in all_runs],
        "std_definition": "sample standard deviation across 10 run seeds, ddof=1", "communication": communication,
        "validation": {}, "test": {}, }
    metrics = ["loss", "accuracy", "balanced_accuracy", "NO_accuracy", "YES_accuracy", ]
    for split_name in ["validation", "test", ]:
        for metric in metrics:
            values = [r[split_name][metric] for r in all_runs if r[split_name][metric] is not None]
            mean_value, std_value = mean_std(values)
            summary[split_name][metric] = {"mean": float(mean_value), "std": float(std_value),
                "values": [float(v) for v in values], }
    best_epochs = [int(r["best_epoch"]) for r in all_runs]
    best_epoch_mean, best_epoch_std = mean_std(best_epochs)
    summary["best_epoch"] = {"mean": float(best_epoch_mean), "std": float(best_epoch_std), "values": best_epochs, }
    return summary


def save_summary_csv(all_runs, summary, ):
    fields = ["run_seed", "best_epoch", "val_accuracy", "val_balanced_accuracy", "val_NO_accuracy", "val_YES_accuracy",
        "val_loss", "test_accuracy", "test_balanced_accuracy", "test_NO_accuracy", "test_YES_accuracy", "test_loss",
        "visual_tokens", "visual_KiB", "total_KiB", "checkpoint", ]
    comm = summary["communication"]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for run in all_runs:
            writer.writerow({"run_seed": run["run_seed"], "best_epoch": run["best_epoch"],
                "val_accuracy": run["validation"]["accuracy"],
                "val_balanced_accuracy": run["validation"]["balanced_accuracy"],
                "val_NO_accuracy": run["validation"]["NO_accuracy"],
                "val_YES_accuracy": run["validation"]["YES_accuracy"], "val_loss": run["validation"]["loss"],
                "test_accuracy": run["test"]["accuracy"], "test_balanced_accuracy": run["test"]["balanced_accuracy"],
                "test_NO_accuracy": run["test"]["NO_accuracy"], "test_YES_accuracy": run["test"]["YES_accuracy"],
                "test_loss": run["test"]["loss"], "visual_tokens": comm["num_transmitted_visual_tokens"],
                "visual_KiB": comm["visual_payload_kib_per_sample"], "total_KiB": comm["total_payload_kib_per_sample"],
                "checkpoint": run["checkpoint"], })
        writer.writerow({})
        writer.writerow({"run_seed": "MEAN", "best_epoch": summary["best_epoch"]["mean"],
            "val_accuracy": summary["validation"]["accuracy"]["mean"],
            "val_balanced_accuracy": summary["validation"]["balanced_accuracy"]["mean"],
            "val_NO_accuracy": summary["validation"]["NO_accuracy"]["mean"],
            "val_YES_accuracy": summary["validation"]["YES_accuracy"]["mean"],
            "val_loss": summary["validation"]["loss"]["mean"], "test_accuracy": summary["test"]["accuracy"]["mean"],
            "test_balanced_accuracy": summary["test"]["balanced_accuracy"]["mean"],
            "test_NO_accuracy": summary["test"]["NO_accuracy"]["mean"],
            "test_YES_accuracy": summary["test"]["YES_accuracy"]["mean"], "test_loss": summary["test"]["loss"]["mean"],
            "visual_tokens": comm["num_transmitted_visual_tokens"], "visual_KiB": comm["visual_payload_kib_per_sample"],
            "total_KiB": comm["total_payload_kib_per_sample"], })
        writer.writerow({"run_seed": "STD", "best_epoch": summary["best_epoch"]["std"],
            "val_accuracy": summary["validation"]["accuracy"]["std"],
            "val_balanced_accuracy": summary["validation"]["balanced_accuracy"]["std"],
            "val_NO_accuracy": summary["validation"]["NO_accuracy"]["std"],
            "val_YES_accuracy": summary["validation"]["YES_accuracy"]["std"],
            "val_loss": summary["validation"]["loss"]["std"], "test_accuracy": summary["test"]["accuracy"]["std"],
            "test_balanced_accuracy": summary["test"]["balanced_accuracy"]["std"],
            "test_NO_accuracy": summary["test"]["NO_accuracy"]["std"],
            "test_YES_accuracy": summary["test"]["YES_accuracy"]["std"], "test_loss": summary["test"]["loss"]["std"], })


def print_summary(summary, ):
    v = summary["validation"]
    t = summary["test"]
    c = summary["communication"]
    print("\n" + "=" * 120)
    print("FINAL VQA-RAD CENTRALIZED SPLIT VQA | "
          "FULL Z | 10 SEEDS | MEAN +/- SAMPLE STD")
    print("=" * 120)
    print("\nSplit-point representation:")
    print(f"  Visual tokens        : "
    f"{c['num_transmitted_visual_tokens']}")
    print(f"  Visual payload       : "
    f"{c['visual_payload_kib_per_sample']:.2f} KiB/sample")
    print(f"  Question payload     : "
    f"{c['question_payload_kib_per_sample']:.2f} KiB/sample")
    print(f"  Total split payload  : "
    f"{c['total_payload_kib_per_sample']:.2f} KiB/sample")
    print("\nValidation:")
    print(f"  Accuracy             : "
    f"{100.0 * v['accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * v['accuracy']['std']:.2f}%")
    print(f"  Balanced accuracy    : "
    f"{100.0 * v['balanced_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * v['balanced_accuracy']['std']:.2f}%")
    print("\nTest:")
    print(f"  Accuracy             : "
    f"{100.0 * t['accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * t['accuracy']['std']:.2f}%")
    print(f"  Balanced accuracy    : "
    f"{100.0 * t['balanced_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * t['balanced_accuracy']['std']:.2f}%")
    print("\nIndividual test accuracies:")
    for seed, value in zip(summary["run_seeds"], t["accuracy"]["values"], ):
        print(f"  Seed {seed}: "
        f"{100.0 * value:.2f}%")
    print("=" * 120)


def main():
    print("\n" + "=" * 120)
    print("CAUSALSPLIT-VQA BASELINE | "
          "VQA-RAD CENTRALIZED SPLIT VQA | "
          "FULL Z | 10 SEEDS")
    print("=" * 120)
    print("PyTorch version:", torch.__version__, )
    print("Fixed split seed:", SPLIT_SEED, )
    print("Training seeds:", RUN_SEEDS, )
    print("NO Stage 2/3/4/5. NO Z_min. NO SplitFed.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"IMAGE_FOLDER not found:\n{IMAGE_FOLDER}")

    records = load_closed_vqarad_records()
    (train_records, val_records, test_records,) = image_disjoint_split(records)
    train_raw = VQARadDataset(train_records)
    val_raw = VQARadDataset(val_records)
    test_raw = VQARadDataset(test_records)

    print("\nLoading frozen split-learning client "
          "(ViT + DistilBERT only)...")
    client = (SplitVQAClient().to(device))
    client.eval()
    visual_dim = int(client.vision_encoder.dim)
    question_dim = int(client.question_encoder.dim)
    print("Visual dim   :", visual_dim, )
    print("Question dim :", question_dim, )

    # CACHE FULL Z + q ONCE
    train_cached = precompute_split(split_name="train", raw_dataset=train_raw, client=client, device=device, )
    val_cached = precompute_split(split_name="validation", raw_dataset=val_raw, client=client, device=device, )
    test_cached = precompute_split(split_name="test", raw_dataset=test_raw, client=client, device=device, )
    num_visual_tokens = int(train_cached.z_full.shape[1])
    communication = communication_profile(num_visual_tokens=num_visual_tokens, visual_dim=visual_dim,
        question_dim=question_dim, )
    print("\n" + "=" * 100)
    print("SPLIT-POINT COMMUNICATION")
    print("=" * 100)
    print("Z_full shape             :", list(train_cached.z_full.shape[1:]), )
    print("Transmitted visual tokens:", communication["num_transmitted_visual_tokens"], )
    print(f"Visual payload           : "
    f"{communication['visual_payload_kib_per_sample']:.2f} KiB/sample")
    print(f"Question payload         : "
    f"{communication['question_payload_kib_per_sample']:.2f} KiB/sample")
    print(f"Total split payload      : "
    f"{communication['total_payload_kib_per_sample']:.2f} KiB/sample")
    print("=" * 100)
    # Client is no longer needed after caching.
    del client
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 10 SERVER TRAINING RUNS
    all_runs = []
    for run_number, run_seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n" + "=" * 120)
        print(f"RUN "
        f"{run_number}/"
        f"{NUM_SEEDS} | "
        f"SEED={run_seed}")
        print("=" * 120)
        result = run_one_seed(run_seed=run_seed, train_cached=train_cached, val_cached=val_cached,
            test_cached=test_cached, train_records=train_records, visual_dim=visual_dim, question_dim=question_dim,
            device=device, )
        all_runs.append(result)
        # Save progress after each seed.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({"experiment": "VQA-RAD_Centralized_Split_VQA_FullZ_10seeds", "target_num_runs": int(NUM_SEEDS),
                "completed_runs": int(len(all_runs)), "fixed_split_seed": int(SPLIT_SEED),
                "run_seeds": [int(x) for x in RUN_SEEDS], "communication": communication, "runs": all_runs, }, f,
                indent=2, )
    summary = aggregate_runs(all_runs=all_runs, communication=communication, )
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    save_summary_csv(all_runs, summary, )
    print_summary(summary)
    print("\nSaved outputs:")
    print("  Fixed split    :", SPLIT_INFO_PATH, )
    print("  All runs JSON  :", ALL_RUNS_JSON, )
    print("  Mean/std JSON  :", SUMMARY_JSON, )
    print("  Mean/std CSV   :", SUMMARY_CSV, )
    print("\nFor your final table, use:")
    print("  Method        : Centralized Split VQA")
    print("  Setting       : Split")
    print(f"  Tokens        : {communication['num_transmitted_visual_tokens']}")
    print("  Representation: Full Z")
    print(f"  Visual KiB    : {communication['visual_payload_kib_per_sample']:.2f}")
    print(f"  Total KiB     : {communication['total_payload_kib_per_sample']:.2f}")

if __name__ == "__main__":
    main()
