# ============================================================
# 1_train_baseline.py
#
# CausalSplit-VQA - VQA-RAD Single-Split Baseline
#
# Purpose:
#   Use ONE fixed, reproducible, IMAGE-DISJOINT train/val/test split
#   for all VQA-RAD experiments, so the protocol remains consistent
#   across baseline, grounding, MCSR, centralized training, and SplitFed.
#
# Main settings:
#   - Closed YES/NO VQA-RAD only
#   - Fixed seed = 42
#   - 70% train / 15% validation / 15% test by UNIQUE IMAGE
#   - Frozen ViT
#   - Frozen DistilBERT
#   - Regularized trainable server VQA
#   - Weighted cross-entropy
#   - Early stopping on validation balanced accuracy
#
# IMPORTANT:
#   Use this SAME split logic and SEED=42 in every later VQA-RAD stage.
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
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json",
                   VQARAD_ROOT / "VQA_RAD Dataset Public", ]

SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(42, 52))
MULTISEED_OUTPUT_DIR = (PROJECT_ROOT / "step1_centralized_vqa_vqarad_10seeds")
MULTISEED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = (MULTISEED_OUTPUT_DIR / "centralized_vqa_vqarad_all_seed_results.json")
SUMMARY_JSON = (MULTISEED_OUTPUT_DIR / "centralized_vqa_vqarad_10seed_mean_std.json")
SUMMARY_CSV = (MULTISEED_OUTPUT_DIR / "centralized_vqa_vqarad_10seed_mean_std.csv")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
EARLY_STOPPING_PATIENCE = 7
# Must be divisible by the internal attention-head count.
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_WORKERS = 0
MODEL_SAVE_PATH = (PROJECT_ROOT / "vqarad_baseline_best_single_split.pth")
SPLIT_INFO_PATH = (PROJECT_ROOT / "vqarad_single_split_seed42.json")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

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
        # Keep only closed YES/NO questions.
        if label is None:
            skipped_open += 1
            continue
        basename = Path(str(image_name)).name.lower()
        image_path = image_lookup.get(basename, None, )
        # Fallback if JSON omits/changes extension.
        if image_path is None:
            stem = Path(basename).stem.lower()
            matching_paths = [p for key, p in image_lookup.items() if Path(key).stem.lower() == stem]
            if matching_paths:
                image_path = matching_paths[0]
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({"image_name": basename,
            "image_path": str(image_path),
            "question": str(question),
            "answer": "yes" if label == 1 else "no",
            "label": int(label), })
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
    rng = random.Random(SEED)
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
    print(f"Seed              : {SEED}")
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
    # Save the exact image lists.
    split_info = {"seed": int(SEED),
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
        self.records = records
        self.transform = transforms.Compose([transforms.Resize((224, 224,)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], ), ])
    def __len__(self, ):
        return len(self.records)
    def __getitem__(self, index, ):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)
        return {"image": image,
            "question": row["question"],
            "label": torch.tensor(row["label"], dtype=torch.long, ),
            "answer": row["answer"],
            "img_name": row["image_name"], }

def collate(batch, ):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch])
    return {"image": images,
        "question": questions,
        "label": labels, }

class BaselineVQA(nn.Module):
    def __init__(self, ):
        super().__init__()
        # Frozen visual encoder.
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        # Frozen question encoder.
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        # Regularization before server VQA.
        self.visual_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.question_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        # Trainable server VQA.
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM, num_classes=2, )
    def forward(self, images, questions, ):
        device = images.device
        with torch.no_grad():
            visual_tokens = self.vision_encoder(images)
            question_embedding = self.question_encoder(questions, device, )
        visual_tokens = self.visual_dropout(visual_tokens)
        question_embedding = self.question_dropout(question_embedding)
        logits = self.vqa_model(visual_tokens, question_embedding, )
        return logits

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

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    # Frozen encoders must stay in eval mode.
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        questions = batch["question"]
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=5.0, )
        optimizer.step()
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        predictions = logits.argmax(dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_samples += batch_size
    return (total_loss / max(total_samples, 1, ),
            total_correct / max(total_samples, 1, ),)

@torch.no_grad()
def evaluate(model, dataloader, criterion, device, ):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    predictions_all = []
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        questions = batch["question"]
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        predictions = logits.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        total_samples += batch_size
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(predictions.detach().cpu().tolist())
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    predictions_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == predictions_np).mean())
    balanced_accuracy = calculate_balanced_accuracy(labels_np, predictions_np, )
    class_accuracy = calculate_class_accuracy(labels_np, predictions_np, )
    return (total_loss / max(total_samples, 1, ),
            accuracy,
            balanced_accuracy,
            class_accuracy,)

def set_run_seed(seed):
    """Set all stochastic training RNGs for one run."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
def mean_std(values):
    """Arithmetic mean and sample standard deviation (ddof=1)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))
def run_one_seed(run_seed, train_records, val_records, test_records, train_dataset, val_dataset, test_dataset,
        device, ):
    """
    Train the SAME centralized Full-Z VQA baseline for one training seed.
    IMPORTANT:
    - The train/val/test records are already fixed using SEED=42.
    - run_seed changes only model initialization, dropout, and data shuffling.
    - Best model is selected by validation balanced accuracy, exactly as in
      the original VQA-RAD baseline.
    """
    run_seed = int(run_seed)
    print("\n" + "#" * 100)
    print(f"VQA-RAD CENTRALIZED FULL-Z VQA | "
    f"TRAINING SEED={run_seed} | FIXED SPLIT SEED={SEED}")
    print("#" * 100)
    set_run_seed(run_seed)
    seed_dir = (MULTISEED_OUTPUT_DIR / f"seed_{run_seed}")
    seed_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = (seed_dir / "vqarad_baseline_best.pth")
    history_path = (seed_dir / "training_history.json")
    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------
    # Same datasets for all seeds. Training order is different because
    # the global torch RNG was set to run_seed immediately above.
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    # Reset once more immediately before construction so each seed has
    # a reproducible server-head initialization.
    set_run_seed(run_seed)
    print("\nBuilding VQA-RAD baseline...")
    model = BaselineVQA().to(device)
    for p in model.vision_encoder.parameters():
        p.requires_grad = False
    for p in model.question_encoder.parameters():
        p.requires_grad = False
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_parameters)
    print(f"Total parameters     : {total_parameters:,}")
    print(f"Trainable parameters : {trainable_count:,}")
    # --------------------------------------------------------
    # Weighted CE - identical to original baseline
    # --------------------------------------------------------
    class_weights = compute_class_weights(train_records, device, )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------
    best_val_balanced_accuracy = -1.0
    best_val_accuracy = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    print("\nStarting training...\n")
    for epoch in range(1, NUM_EPOCHS + 1, ):
        (train_loss, train_accuracy,) = train_one_epoch(model, train_loader, optimizer, criterion, device, )
        (val_loss, val_accuracy, val_balanced_accuracy, val_class_accuracy,) = evaluate(model, val_loader, criterion,
            device, )
        print(f"Seed {run_seed} | Epoch {epoch}/{NUM_EPOCHS}")
        print(f"  Train loss          : {train_loss:.4f}")
        print(f"  Train accuracy      : {train_accuracy:.4f}")
        print(f"  Val loss            : {val_loss:.4f}")
        print(f"  Val accuracy        : {val_accuracy:.4f}")
        print(f"  Val balanced acc    : {val_balanced_accuracy:.4f}")
        print("  Val NO accuracy     : " + (
            f"{val_class_accuracy['NO']:.4f}" if val_class_accuracy["NO"] is not None else "N/A"))
        print("  Val YES accuracy    : " + (
            f"{val_class_accuracy['YES']:.4f}" if val_class_accuracy["YES"] is not None else "N/A"))
        print("-" * 55)
        history.append({"epoch": int(epoch), "train_loss": float(train_loss), "train_accuracy": float(train_accuracy),
            "validation_loss": float(val_loss), "validation_accuracy": float(val_accuracy),
            "validation_balanced_accuracy": float(val_balanced_accuracy), "validation_class_accuracy": {
                "NO": (float(val_class_accuracy["NO"]) if val_class_accuracy["NO"] is not None else None),
                "YES": (float(val_class_accuracy["YES"]) if val_class_accuracy["YES"] is not None else None), }, })
        # ----------------------------------------------------
        # Save best by validation balanced accuracy.
        # This is kept exactly consistent with the original code.
        # ----------------------------------------------------
        if (val_balanced_accuracy > best_val_balanced_accuracy + 1e-6):
            best_val_balanced_accuracy = float(val_balanced_accuracy)
            best_val_accuracy = float(val_accuracy)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"dataset": "VQA-RAD",
                "task": "closed_yes_no",
                "split": "single_image_disjoint_seed42",
                "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_balanced_accuracy": float(best_val_balanced_accuracy),
                "model_state_dict": model.state_dict(),
                "class_weights": class_weights.detach().cpu().tolist(),
                # Keep split seed and training seed distinct.
                "split_seed": int(SEED),
                "run_seed": int(run_seed),
                "server_hidden_dim": int(SERVER_HIDDEN_DIM),
                "representation_dropout": float(REPRESENTATION_DROPOUT), }, str(model_save_path), )
            print("Best model saved!")
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print("No validation balanced-accuracy improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break
    with open(history_path, "w", encoding="utf-8", ) as f:
        json.dump(history, f, indent=2, )
    # --------------------------------------------------------
    # Load best checkpoint and evaluate it on BOTH val and test.
    # --------------------------------------------------------
    checkpoint = torch.load(str(model_save_path), map_location=device, )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, )
    (val_loss, val_accuracy, val_balanced_accuracy, val_class_accuracy,) = evaluate(model, val_loader, criterion,
        device, )
    (test_loss, test_accuracy, test_balanced_accuracy, test_class_accuracy,) = evaluate(model, test_loader, criterion,
        device, )
    print("\n" + "=" * 90)
    print(f"FINAL VQA-RAD CENTRALIZED FULL-Z | SEED={run_seed}")
    print("=" * 90)
    print(f"Best epoch              : {best_epoch}")
    print(f"Validation accuracy     : {val_accuracy:.4f}")
    print(f"Validation balanced acc : {val_balanced_accuracy:.4f}")
    print(f"Test accuracy           : {test_accuracy:.4f}")
    print(f"Test balanced accuracy  : {test_balanced_accuracy:.4f}")
    print("=" * 90)
    result = {"run_seed": int(run_seed),
        "split_seed": int(SEED),
        "best_epoch": int(best_epoch),
        "validation": {"loss": float(val_loss),
            "accuracy": float(val_accuracy),
            "balanced_accuracy": float(val_balanced_accuracy),
            "NO_accuracy": (float(val_class_accuracy["NO"]) if val_class_accuracy["NO"] is not None else None),
            "YES_accuracy": (float(val_class_accuracy["YES"]) if val_class_accuracy["YES"] is not None else None), },
        "test": {"loss": float(test_loss),
            "accuracy": float(test_accuracy),
            "balanced_accuracy": float(test_balanced_accuracy),
            "NO_accuracy": (float(test_class_accuracy["NO"]) if test_class_accuracy["NO"] is not None else None),
            "YES_accuracy": (float(test_class_accuracy["YES"]) if test_class_accuracy["YES"] is not None else None), },
        "checkpoint": str(model_save_path),
        "history": str(history_path), }
    del model, optimizer, criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def aggregate_runs(all_runs, ):
    summary = {"experiment": "VQA-RAD_centralized_full_Z_VQA_10seeds",
        "dataset": "VQA-RAD",
        "setting": "Centralized",
        "representation": "Full Z",
        "fixed_split_seed": int(SEED),
        "num_runs": int(len(all_runs)),
        "run_seeds": [int(run["run_seed"]) for run in all_runs],
        "std_definition": "sample standard deviation across training seeds, ddof=1",
        "validation": {},
        "test": {}, }
    for split_name in ["validation", "test", ]:
        for metric in ["loss", "accuracy", "balanced_accuracy", "NO_accuracy", "YES_accuracy", ]:
            values = [run[split_name][metric] for run in all_runs if run[split_name][metric] is not None]
            m, s = mean_std(values)
            summary[split_name][metric] = {"mean": float(m),
                "std": float(s),
                "values": [float(x) for x in values], }
    epoch_values = [int(run["best_epoch"]) for run in all_runs]
    m, s = mean_std(epoch_values)
    summary["best_epoch"] = {"mean": float(m),
        "std": float(s),
        "values": epoch_values, }
    return summary
def save_summary_csv(all_runs, summary, ):
    fields = ["run_seed", "best_epoch", "val_loss", "val_accuracy", "val_balanced_accuracy", "val_NO_accuracy",
        "val_YES_accuracy", "test_loss", "test_accuracy", "test_balanced_accuracy", "test_NO_accuracy",
        "test_YES_accuracy", "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for run in all_runs:
            writer.writerow({"run_seed": run["run_seed"],
                "best_epoch": run["best_epoch"],
                "val_loss": run["validation"]["loss"],
                "val_accuracy": run["validation"]["accuracy"],
                "val_balanced_accuracy": run["validation"]["balanced_accuracy"],
                "val_NO_accuracy": run["validation"]["NO_accuracy"],
                "val_YES_accuracy": run["validation"]["YES_accuracy"],
                "test_loss": run["test"]["loss"],
                "test_accuracy": run["test"]["accuracy"],
                "test_balanced_accuracy": run["test"]["balanced_accuracy"],
                "test_NO_accuracy": run["test"]["NO_accuracy"],
                "test_YES_accuracy": run["test"]["YES_accuracy"],
                "checkpoint": run["checkpoint"], })
        writer.writerow({})
        for label, key in [("MEAN", "mean"), ("STD", "std"), ]:
            writer.writerow({"run_seed": label,
                "best_epoch": summary["best_epoch"][key],
                "val_loss": summary["validation"]["loss"][key],
                "val_accuracy": summary["validation"]["accuracy"][key],
                "val_balanced_accuracy": summary["validation"]["balanced_accuracy"][key],
                "val_NO_accuracy": summary["validation"]["NO_accuracy"][key],
                "val_YES_accuracy": summary["validation"]["YES_accuracy"][key],
                "test_loss": summary["test"]["loss"][key],
                "test_accuracy": summary["test"]["accuracy"][key],
                "test_balanced_accuracy": summary["test"]["balanced_accuracy"][key],
                "test_NO_accuracy": summary["test"]["NO_accuracy"][key],
                "test_YES_accuracy": summary["test"]["YES_accuracy"][key], })
def print_summary(summary, ):
    v = summary["validation"]
    t = summary["test"]
    print("\n" + "=" * 115)
    print("FINAL VQA-RAD CENTRALIZED FULL-Z VQA | "
          "10 SEEDS | MEAN +/- SAMPLE STD")
    print("=" * 115)
    print(f"Fixed image-disjoint split seed : {SEED}")
    print(f"Training seeds                  : {RUN_SEEDS}")
    print("\nVALIDATION")
    print(f"Accuracy          : "
    f"{100.0 * v['accuracy']['mean']:.2f} +/- "
    f"{100.0 * v['accuracy']['std']:.2f}%")
    print(f"Balanced accuracy : "
    f"{100.0 * v['balanced_accuracy']['mean']:.2f} +/- "
    f"{100.0 * v['balanced_accuracy']['std']:.2f}%")
    print(f"NO accuracy       : "
    f"{100.0 * v['NO_accuracy']['mean']:.2f} +/- "
    f"{100.0 * v['NO_accuracy']['std']:.2f}%")
    print(f"YES accuracy      : "
    f"{100.0 * v['YES_accuracy']['mean']:.2f} +/- "
    f"{100.0 * v['YES_accuracy']['std']:.2f}%")
    print(f"Loss              : "
    f"{v['loss']['mean']:.4f} +/- "
    f"{v['loss']['std']:.4f}")
    print("\nTEST")
    print(f"Accuracy          : "
    f"{100.0 * t['accuracy']['mean']:.2f} +/- "
    f"{100.0 * t['accuracy']['std']:.2f}%")
    print(f"Balanced accuracy : "
    f"{100.0 * t['balanced_accuracy']['mean']:.2f} +/- "
    f"{100.0 * t['balanced_accuracy']['std']:.2f}%")
    print(f"NO accuracy       : "
    f"{100.0 * t['NO_accuracy']['mean']:.2f} +/- "
    f"{100.0 * t['NO_accuracy']['std']:.2f}%")
    print(f"YES accuracy      : "
    f"{100.0 * t['YES_accuracy']['mean']:.2f} +/- "
    f"{100.0 * t['YES_accuracy']['std']:.2f}%")
    print(f"Loss              : "
    f"{t['loss']['mean']:.4f} +/- "
    f"{t['loss']['std']:.4f}")
    print("\nIndividual test accuracies:")
    for run_seed, value in zip(summary["run_seeds"], t["accuracy"]["values"], ):
        print(f"  Seed {run_seed}: "
        f"{100.0 * value:.2f}%")
    print("=" * 115)

def main():
    print("\n" + "=" * 115)
    print("CAUSALSPLIT-VQA | VQA-RAD CENTRALIZED FULL-Z VQA | "
          "10-SEED EXPERIMENT")
    print("=" * 115)
    print("PyTorch version:", torch.__version__, )
    print("Fixed image-disjoint split seed:", SEED, )
    print("Training seeds:", RUN_SEEDS, )
    print("Reporting: mean +/- sample standard deviation (ddof=1)")
    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"Image folder not found:\n{IMAGE_FOLDER}")
    # Critical fairness point:
    # Load and split ONCE using the original fixed SEED=42.
    records = load_closed_vqarad_records()
    (train_records, val_records, test_records,) = image_disjoint_split(records)
    train_dataset = VQARadDataset(train_records)
    val_dataset = VQARadDataset(val_records)
    test_dataset = VQARadDataset(test_records)
    print("\nDataset sizes:")
    print("  Train      :", len(train_dataset), )
    print("  Validation :", len(val_dataset), )
    print("  Test       :", len(test_dataset), )
    # --------------------------------------------------------
    # TEN TRAINING RUNS
    # --------------------------------------------------------
    all_runs = []
    for run_number, run_seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n" + "=" * 115)
        print(f"RUN {run_number}/{NUM_SEEDS} | "
        f"TRAINING SEED={run_seed} | "
        f"FIXED SPLIT SEED={SEED}")
        print("=" * 115)
        result = run_one_seed(run_seed=run_seed,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            device=device, )
        all_runs.append(result)
        # Save progress after every completed run.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({"experiment": "VQA-RAD_centralized_full_Z_VQA_10seeds",
                "fixed_split_seed": int(SEED),
                "target_num_runs": int(NUM_SEEDS),
                "completed_runs": int(len(all_runs)),
                "run_seeds": [int(x) for x in RUN_SEEDS],
                "runs": all_runs, }, f, indent=2, )
    summary = aggregate_runs(all_runs)
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    save_summary_csv(all_runs, summary, )
    print_summary(summary)
    print("\nSaved outputs:")
    print("  All runs JSON :", ALL_RUNS_JSON, )
    print("  Summary JSON  :", SUMMARY_JSON, )
    print("  Summary CSV   :", SUMMARY_CSV, )
    print("\nFor the final paper table, use:")
    print("  Validation Accuracy mean +/- std")
    print("  Test Accuracy mean +/- std")
if __name__ == "__main__":
    main()
