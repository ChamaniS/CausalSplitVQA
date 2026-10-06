# ============================================================
# 1_train_baseline_vqarad_5fold.py
#
# CausalSplit-VQA - VQA-RAD 5-Fold Image-Disjoint Baseline
#
# Purpose:
#   Evaluate the regularized VQA-RAD baseline more reliably using
#   5-fold IMAGE-DISJOINT cross-validation.
#
# For each fold:
#   - 1 fold = held-out TEST images
#   - remaining 4 folds = training pool
#   - a fixed 15% of the training-pool images becomes validation
#   - train only the server VQA model
#   - keep ViT + DistilBERT frozen
#   - early stop using validation balanced accuracy
#
# Final output:
#   - per-fold best epoch
#   - per-fold validation accuracy / balanced accuracy
#   - per-fold test accuracy / balanced accuracy / class accuracy
#   - mean ± std over 5 test folds
#
# IMPORTANT:
#   Update VQARAD_ROOT below if needed.
# ============================================================
import sys
import json
import math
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
NUM_FOLDS = 5
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
EARLY_STOPPING_PATIENCE = 6
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
# Within each training pool, reserve 15% of images for validation.
INNER_VAL_RATIO = 0.15
NUM_WORKERS = 0
OUTPUT_DIR = (PROJECT_ROOT / "vqarad_5fold_baseline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
SUMMARY_JSON = (OUTPUT_DIR / "vqarad_5fold_summary.json")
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
    raise FileNotFoundError(f"Could not find VQA-RAD JSON inside:\n{VQARAD_ROOT}")
def build_image_lookup():
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", }
    lookup = {}
    for path in IMAGE_FOLDER.rglob("*"):
        if (path.is_file() and path.suffix.lower() in valid_exts):
            lookup[path.name.lower()] = path
    if not lookup:
        raise RuntimeError(f"No images found inside:\n{IMAGE_FOLDER}")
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
            matches = [p for key, p in image_lookup.items() if Path(key).stem.lower() == stem]
            if matches:
                image_path = matches[0]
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
            "label": torch.tensor(row["label"], dtype=torch.long, ), }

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
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        self.visual_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.question_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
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

def compute_balanced_accuracy(labels, predictions, ):
    labels = np.asarray(labels, dtype=np.int64, )
    predictions = np.asarray(predictions, dtype=np.int64, )
    recalls = []
    for cls in [0, 1, ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            continue
        recall = float((predictions[mask] == cls).mean())
        recalls.append(recall)
    if len(recalls) == 0:
        return 0.0
    return float(np.mean(recalls))
def class_accuracy_dict(labels, predictions, ):
    labels = np.asarray(labels, dtype=np.int64, )
    predictions = np.asarray(predictions, dtype=np.int64, )
    result = {}
    for cls, name in [(0, "NO",), (1, "YES",), ]:
        mask = (labels == cls)
        if mask.sum() == 0:
            result[name] = None
        else:
            result[name] = float((predictions[mask] == cls).mean())
    return result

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
    return torch.tensor(weights, dtype=torch.float32, device=device, )

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    # Keep frozen encoders deterministic.
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        questions = batch["question"]
        labels = batch["label"].to(device)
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
        questions = batch["question"]
        labels = batch["label"].to(device)
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        predictions = logits.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        total_samples += batch_size
        labels_all.extend(labels.detach().cpu().tolist())
        predictions_all.extend(predictions.detach().cpu().tolist())
    labels_np = np.asarray(labels_all, dtype=np.int64, )
    preds_np = np.asarray(predictions_all, dtype=np.int64, )
    accuracy = float((labels_np == preds_np).mean())
    balanced_accuracy = compute_balanced_accuracy(labels_np, preds_np, )
    class_acc = class_accuracy_dict(labels_np, preds_np, )
    return (total_loss / max(total_samples, 1, ),
            accuracy,
            balanced_accuracy,
            class_acc,)

def build_image_folds(records, ):
    image_to_rows = defaultdict(list)
    for row in records:
        image_to_rows[row["image_name"]].append(row)
    unique_images = sorted(image_to_rows.keys())
    rng = random.Random(SEED)
    rng.shuffle(unique_images)
    folds = [[] for _ in range(NUM_FOLDS)]
    # Round-robin assignment gives approximately equal fold sizes.
    for index, image_name in enumerate(unique_images):
        fold_index = (index % NUM_FOLDS)
        folds[fold_index].append(image_name)
    print("\n5 image-level folds:")
    for fold_index, fold_images in enumerate(folds, start=1, ):
        fold_records = [row for row in records if row["image_name"] in set(fold_images)]
        counts = Counter(row["label"] for row in fold_records)
        print(f"  Fold {fold_index}: "
        f"images={len(fold_images)} | "
        f"QA={len(fold_records)} | "
        f"NO={counts[0]} | YES={counts[1]}")
    return (folds, image_to_rows,)

def make_fold_records(fold_index, folds, image_to_rows, ):
    test_images = set(folds[fold_index])
    train_pool_images = []
    for other_fold_index, fold_images in enumerate(folds):
        if other_fold_index == fold_index:
            continue
        train_pool_images.extend(fold_images)
    # Deterministic fold-specific validation split.
    rng = random.Random(SEED + 1000 + fold_index)
    train_pool_images = list(train_pool_images)
    rng.shuffle(train_pool_images)
    n_val_images = max(1, int(round(INNER_VAL_RATIO * len(train_pool_images))), )
    val_images = set(train_pool_images[:
                                       n_val_images])
    train_images = set(train_pool_images[n_val_images:])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    def collect(image_set, ):
        rows = []
        for image_name in image_set:
            rows.extend(image_to_rows[image_name])
        return rows
    train_records = collect(train_images)
    val_records = collect(val_images)
    test_records = collect(test_images)
    return (train_records, val_records, test_records, train_images, val_images, test_images,)

def run_fold(fold_index, folds, image_to_rows, device, ):
    fold_number = (fold_index + 1)
    print("\n" + "=" * 90)
    print(f"FOLD {fold_number}/{NUM_FOLDS}")
    print("=" * 90)
    (train_records, val_records, test_records, train_images, val_images, test_images,) = make_fold_records(fold_index,
        folds, image_to_rows, )
    print(f"Train images      : {len(train_images)}")
    print(f"Validation images : {len(val_images)}")
    print(f"Test images       : {len(test_images)}")
    print(f"Train QA          : {len(train_records)}")
    print(f"Validation QA     : {len(val_records)}")
    print(f"Test QA           : {len(test_records)}")
    for split_name, split_records in [("Train", train_records,), ("Validation", val_records,),
        ("Test", test_records,), ]:
        counts = Counter(row["label"] for row in split_records)
        print(f"{split_name:<10} "
        f"NO={counts[0]} | YES={counts[1]}")
    train_dataset = VQARadDataset(train_records)
    val_dataset = VQARadDataset(val_records)
    test_dataset = VQARadDataset(test_records)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    model = BaselineVQA().to(device)
    for p in model.vision_encoder.parameters():
        p.requires_grad = False
    for p in model.question_encoder.parameters():
        p.requires_grad = False
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    class_weights = compute_class_weights(train_records, device, )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    checkpoint_path = (OUTPUT_DIR / f"vqarad_baseline_fold_{fold_number}.pth")
    best_val_balanced_accuracy = -1.0
    best_val_accuracy = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, optimizer, criterion, device, )
        (val_loss, val_accuracy, val_balanced_accuracy, val_class_acc,) = evaluate(model, val_loader, criterion,
            device, )
        print(f"\nFold {fold_number} | Epoch {epoch}/{NUM_EPOCHS}")
        print(f"  Train loss         : {train_loss:.4f}")
        print(f"  Train accuracy     : {train_accuracy:.4f}")
        print(f"  Val loss           : {val_loss:.4f}")
        print(f"  Val accuracy       : {val_accuracy:.4f}")
        print(f"  Val balanced acc   : {val_balanced_accuracy:.4f}")
        print("  Val NO accuracy    : " + (f"{val_class_acc['NO']:.4f}" if val_class_acc["NO"] is not None else "N/A"))
        print(
            "  Val YES accuracy   : " + (f"{val_class_acc['YES']:.4f}" if val_class_acc["YES"] is not None else "N/A"))
        if (val_balanced_accuracy > best_val_balanced_accuracy + 1e-6):
            best_val_balanced_accuracy = float(val_balanced_accuracy)
            best_val_accuracy = float(val_accuracy)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"dataset": "VQA-RAD",
                "fold": int(fold_number),
                "best_epoch": int(best_epoch),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_balanced_accuracy": float(best_val_balanced_accuracy),
                "model_state_dict": model.state_dict(),
                "class_weights": class_weights.detach().cpu().tolist(),
                "train_images": sorted(train_images),
                "val_images": sorted(val_images),
                "test_images": sorted(test_images), }, str(checkpoint_path), )
            print("  Best fold checkpoint saved.")
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print(f"No validation balanced-accuracy improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break

    best_checkpoint = torch.load(str(checkpoint_path), map_location=device, )
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True, )

    (test_loss, test_accuracy, test_balanced_accuracy, test_class_acc,) = evaluate(model, test_loader, criterion,
        device, )
    print("\n" + "-" * 90)
    print(f"FOLD {fold_number} FINAL RESULT")
    print("-" * 90)
    print(f"Best epoch            : {best_epoch}")
    print(f"Best val accuracy     : {best_val_accuracy:.4f}")
    print(f"Best val balanced acc : {best_val_balanced_accuracy:.4f}")
    print(f"Test loss             : {test_loss:.4f}")
    print(f"Test accuracy         : {test_accuracy:.4f}")
    print(f"Test balanced acc     : {test_balanced_accuracy:.4f}")
    print("Test NO accuracy      : " + (f"{test_class_acc['NO']:.4f}" if test_class_acc["NO"] is not None else "N/A"))
    print("Test YES accuracy     : " + (f"{test_class_acc['YES']:.4f}" if test_class_acc["YES"] is not None else "N/A"))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"fold": int(fold_number),
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_val_accuracy),
        "best_val_balanced_accuracy": float(best_val_balanced_accuracy),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_balanced_accuracy": float(test_balanced_accuracy),
        "test_no_accuracy": (float(test_class_acc["NO"]) if test_class_acc["NO"] is not None else None),
        "test_yes_accuracy": (float(test_class_acc["YES"]) if test_class_acc["YES"] is not None else None),
        "checkpoint": str(checkpoint_path),
        "num_train_qa": int(len(train_records)),
        "num_val_qa": int(len(val_records)),
        "num_test_qa": int(len(test_records)), }

def mean_std(values, ):
    array = np.asarray(values, dtype=np.float64, )
    return (float(array.mean()), float(array.std(ddof=1) if len(array) > 1 else 0.0),)

def main():
    print("\n" + "=" * 95)
    print("CAUSALSPLIT-VQA - VQA-RAD 5-FOLD IMAGE-DISJOINT BASELINE")
    print("=" * 95)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"Image folder not found:\n{IMAGE_FOLDER}")
    records = load_closed_vqarad_records()
    (folds, image_to_rows,) = build_image_folds(records)
    all_fold_results = []
    for fold_index in range(NUM_FOLDS):
        fold_result = run_fold(fold_index=fold_index, folds=folds, image_to_rows=image_to_rows, device=device, )
        all_fold_results.append(fold_result)
    test_accuracies = [row["test_accuracy"] for row in all_fold_results]
    test_balanced_accuracies = [row["test_balanced_accuracy"] for row in all_fold_results]
    no_accuracies = [row["test_no_accuracy"] for row in all_fold_results if row["test_no_accuracy"] is not None]
    yes_accuracies = [row["test_yes_accuracy"] for row in all_fold_results if row["test_yes_accuracy"] is not None]
    accuracy_mean, accuracy_std = mean_std(test_accuracies)
    balanced_mean, balanced_std = mean_std(test_balanced_accuracies)
    no_mean, no_std = mean_std(no_accuracies)
    yes_mean, yes_std = mean_std(yes_accuracies)
    summary = {"dataset": "VQA-RAD",
        "num_folds": int(NUM_FOLDS),
        "seed": int(SEED),
        "fold_results": all_fold_results,
        "mean_test_accuracy": accuracy_mean,
        "std_test_accuracy": accuracy_std,
        "mean_test_balanced_accuracy": balanced_mean,
        "std_test_balanced_accuracy": balanced_std,
        "mean_test_no_accuracy": no_mean,
        "std_test_no_accuracy": no_std,
        "mean_test_yes_accuracy": yes_mean,
        "std_test_yes_accuracy": yes_std, }
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    print("\n" + "=" * 95)
    print("FINAL 5-FOLD VQA-RAD BASELINE SUMMARY")
    print("=" * 95)
    for row in all_fold_results:
        print(f"Fold {row['fold']}: "
        f"Acc={row['test_accuracy']:.4f} | "
        f"BalAcc={row['test_balanced_accuracy']:.4f} | "
        f"NO={row['test_no_accuracy']:.4f} | "
        f"YES={row['test_yes_accuracy']:.4f}")
    print("\nOverall:")
    print(f"Test accuracy          : "
    f"{accuracy_mean:.4f} ± {accuracy_std:.4f}")
    print(f"Test balanced accuracy : "
    f"{balanced_mean:.4f} ± {balanced_std:.4f}")
    print(f"Test NO accuracy       : "
    f"{no_mean:.4f} ± {no_std:.4f}")
    print(f"Test YES accuracy      : "
    f"{yes_mean:.4f} ± {yes_std:.4f}")
    print("\nSummary saved:")
    print(SUMMARY_JSON)
    print("=" * 95 + "\n")

if __name__ == "__main__":
    main()
