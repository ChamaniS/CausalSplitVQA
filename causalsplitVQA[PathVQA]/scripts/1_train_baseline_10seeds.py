import sys
import json
import csv
import random
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

PATHVQA_ROOT = r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset"
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
EARLY_STOPPING_PATIENCE = 8
BASE_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_SEED, BASE_SEED + NUM_SEEDS))
OUTPUT_DIR = PROJECT_ROOT / "step1_centralized_vqa_pathvqa_10seeds"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = OUTPUT_DIR / "centralized_vqa_pathvqa_all_seed_results.json"
SUMMARY_JSON = OUTPUT_DIR / "centralized_vqa_pathvqa_10seed_mean_std.json"
SUMMARY_CSV = OUTPUT_DIR / "centralized_vqa_pathvqa_10seed_mean_std.csv"


def set_global_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], ), ])

class PathVQADataset(Dataset):
    """PathVQA binary Yes/No subset using official splits."""
    def __init__(self, pathvqa_root, split, transform=None):
        super().__init__()
        self.pathvqa_root = pathvqa_root
        self.split = split
        self.transform = transform
        print(f"\nLoading PathVQA split: {split}")
        dataset_dict = load_from_disk(pathvqa_root)
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
            f"Available splits: {list(dataset_dict.keys())}")
        self.dataset = dataset_dict[split]
        print(f"Original {split} QA pairs: {len(self.dataset):,}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for idx in range(len(self.dataset)):
            answer = self.normalize_answer(self.dataset[idx]["answer"])
            if answer == "yes":
                self.indices.append(idx)
                self.labels.append(1)
                yes_count += 1
            elif answer == "no":
                self.indices.append(idx)
                self.labels.append(0)
                no_count += 1
        print(f"Yes/No {split} QA pairs: {len(self.indices):,}")
        print(f"  YES: {yes_count:,}")
        print(f"  NO : {no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No samples found in split '{split}'.")
    @staticmethod
    def normalize_answer(answer):
        if answer is None:
            return None
        answer = str(answer).strip().lower()
        answer = answer.strip(" .,!?:;\"'")
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        original_index = self.indices[index]
        sample = self.dataset[original_index]
        image = sample["image"].convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        question = str(sample["question"]).strip()
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return {"image": image, "question": question, "label": label, }
#

def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]), }

class BaselineVQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.question_encoder.parameters():
            p.requires_grad = False
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=384, num_classes=2, )
    def forward(self, images, questions):
        device = images.device
        with torch.no_grad():
            visual_tokens = self.vision_encoder(images)
            question_embedding = self.question_encoder(questions, device)
        return self.vqa_model(visual_tokens, question_embedding)


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        questions = batch["question"]
        logits = model(images, questions)
        loss = criterion(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        predictions = torch.argmax(logits, dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_samples += bs
    return (total_loss / max(total_samples, 1), total_correct / max(total_samples, 1),)

@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    yes_correct = 0
    yes_total = 0
    no_correct = 0
    no_total = 0
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        questions = batch["question"]
        logits = model(images, questions)
        loss = criterion(logits, labels)
        predictions = torch.argmax(logits, dim=1)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((predictions == labels).sum().item())
        total_samples += bs
        yes_mask = labels == 1
        no_mask = labels == 0
        yes_total += int(yes_mask.sum().item())
        no_total += int(no_mask.sum().item())
        if yes_mask.any():
            yes_correct += int((predictions[yes_mask] == labels[yes_mask]).sum().item())
        if no_mask.any():
            no_correct += int((predictions[no_mask] == labels[no_mask]).sum().item())
    loss_value = total_loss / max(total_samples, 1)
    accuracy = total_correct / max(total_samples, 1)
    yes_accuracy = yes_correct / yes_total if yes_total > 0 else 0.0
    no_accuracy = no_correct / no_total if no_total > 0 else 0.0
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {"loss": float(loss_value), "accuracy": float(accuracy), "YES_accuracy": float(yes_accuracy),
        "NO_accuracy": float(no_accuracy), "balanced_accuracy": float(balanced_accuracy), }

def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def run_one_seed(seed, train_dataset, val_dataset, test_dataset, device):
    print("\n" + "#" * 105)
    print(f"PATHVQA CENTRALIZED FULL-Z VQA | SEED={seed}")
    print("#" * 105)
    set_global_seed(seed)
    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = seed_dir / "baseline_best_pathvqa_10seeds.pth"
    history_path = seed_dir / "training_history.json"
    train_generator = torch.Generator()
    train_generator.manual_seed(int(seed) + 100000)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(), collate_fn=collate, generator=train_generator, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(), collate_fn=collate, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(), collate_fn=collate, )
    set_global_seed(seed)
    model = BaselineVQA().to(device)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in trainable_parameters)
    print(f"Total parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters   : {total_params - trainable_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, )
        val_metrics = evaluate(model, val_loader, criterion, device, )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]
        print(f"Seed {seed} | Epoch {epoch:03d}/{NUM_EPOCHS:03d} | "
        f"Train loss={train_loss:.4f} | "
        f"Train acc={train_acc:.4f} | "
        f"Val loss={val_loss:.4f} | "
        f"Val acc={val_acc:.4f} | "
        f"Val bal={val_metrics['balanced_accuracy']:.4f}")
        history.append({"epoch": int(epoch), "train_loss": float(train_loss), "train_accuracy": float(train_acc),
            "validation_loss": float(val_metrics["loss"]), "validation_accuracy": float(val_metrics["accuracy"]),
            "validation_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "validation_YES_accuracy": float(val_metrics["YES_accuracy"]),
            "validation_NO_accuracy": float(val_metrics["NO_accuracy"]), })
        improved = val_acc > best_val_accuracy + 1e-12
        tied_better_loss = (abs(val_acc - best_val_accuracy) <= 1e-12 and val_loss < best_val_loss)
        if improved or tied_better_loss:
            best_val_accuracy = float(val_acc)
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"seed": int(seed), "best_epoch": best_epoch, "best_val_accuracy": best_val_accuracy,
                "best_val_loss": best_val_loss, "model_state_dict": model.state_dict(), "dataset": "PathVQA",
                "task": "binary_yes_no", "label_mapping": {"no": 0, "yes": 1},
                "model_config": {"vision_encoder": "vit_small_patch16_224",
                    "question_encoder": "distilbert-base-uncased", "hidden_dim": 384, "num_classes": 2, }, },
                str(model_save_path), )
        else:
            epochs_without_improvement += 1
        print(f"  Best val acc={best_val_accuracy:.4f} "
        f"(epoch {best_epoch}) | "
        f"early stop {epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}")
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping for seed {seed} at epoch {epoch}.")
            break
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    best_checkpoint = torch.load(str(model_save_path), map_location=device, )
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True, )
    final_val = evaluate(model, val_loader, criterion, device, )
    test = evaluate(model, test_loader, criterion, device, )
    print("\n" + "=" * 85)
    print(f"FINAL | PATHVQA | SEED={seed}")
    print("=" * 85)
    print(f"Best epoch             : {best_epoch}")
    print(f"Validation accuracy    : {final_val['accuracy']:.4f}")
    print(f"Validation balanced acc: {final_val['balanced_accuracy']:.4f}")
    print(f"Test accuracy          : {test['accuracy']:.4f}")
    print(f"Test balanced acc      : {test['balanced_accuracy']:.4f}")
    print(f"Test YES accuracy      : {test['YES_accuracy']:.4f}")
    print(f"Test NO accuracy       : {test['NO_accuracy']:.4f}")
    print(f"Validation loss        : {final_val['loss']:.4f}")
    print(f"Test loss              : {test['loss']:.4f}")
    print("=" * 85)
    result = {"seed": int(seed), "best_epoch": int(best_epoch), "validation_loss": float(final_val["loss"]),
        "validation_accuracy": float(final_val["accuracy"]),
        "validation_balanced_accuracy": float(final_val["balanced_accuracy"]),
        "validation_YES_accuracy": float(final_val["YES_accuracy"]),
        "validation_NO_accuracy": float(final_val["NO_accuracy"]), "test_loss": float(test["loss"]),
        "test_accuracy": float(test["accuracy"]), "test_balanced_accuracy": float(test["balanced_accuracy"]),
        "test_YES_accuracy": float(test["YES_accuracy"]), "test_NO_accuracy": float(test["NO_accuracy"]),
        "checkpoint": str(model_save_path), "history": str(history_path), }
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def build_summary(all_runs):
    metric_names = ["validation_accuracy", "validation_balanced_accuracy", "validation_YES_accuracy",
        "validation_NO_accuracy", "test_accuracy", "test_balanced_accuracy", "test_YES_accuracy", "test_NO_accuracy",
        "validation_loss", "test_loss", ]
    summary = {"experiment": "PathVQA_centralized_full_Z_VQA_10seeds", "dataset": "PathVQA", "task": "binary_yes_no",
        "setting": "Centralized", "representation": "Full Z", "num_runs": NUM_SEEDS, "seeds": RUN_SEEDS,
        "dataset_sizes": {"train": 9751, "validation": 3125, "test": 3362, },
        "training": {"max_epochs": NUM_EPOCHS, "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, },
        "std_definition": "sample standard deviation across seeds, ddof=1", }
    for metric_name in metric_names:
        values = [run[metric_name] for run in all_runs]
        mean_value, std_value = mean_std(values)
        summary[metric_name] = {"mean": mean_value, "std": std_value, "values": values, }
    best_epochs = [run["best_epoch"] for run in all_runs]
    best_epoch_mean, best_epoch_std = mean_std(best_epochs)
    summary["best_epoch"] = {"mean": best_epoch_mean, "std": best_epoch_std, "values": best_epochs, }
    return summary

def save_summary_csv(runs, summary):
    fields = ["seed", "best_epoch", "validation_accuracy", "validation_balanced_accuracy", "validation_YES_accuracy",
        "validation_NO_accuracy", "test_accuracy", "test_balanced_accuracy", "test_YES_accuracy", "test_NO_accuracy",
        "validation_loss", "test_loss", "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({field: run.get(field, "") for field in fields})
        writer.writerow({})
        writer.writerow({"seed": "MEAN", "validation_accuracy": summary["validation_accuracy"]["mean"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["mean"],
            "validation_YES_accuracy": summary["validation_YES_accuracy"]["mean"],
            "validation_NO_accuracy": summary["validation_NO_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["mean"],
            "test_YES_accuracy": summary["test_YES_accuracy"]["mean"],
            "test_NO_accuracy": summary["test_NO_accuracy"]["mean"],
            "validation_loss": summary["validation_loss"]["mean"], "test_loss": summary["test_loss"]["mean"], })
        writer.writerow({"seed": "STD", "validation_accuracy": summary["validation_accuracy"]["std"],
            "validation_balanced_accuracy": summary["validation_balanced_accuracy"]["std"],
            "validation_YES_accuracy": summary["validation_YES_accuracy"]["std"],
            "validation_NO_accuracy": summary["validation_NO_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"],
            "test_balanced_accuracy": summary["test_balanced_accuracy"]["std"],
            "test_YES_accuracy": summary["test_YES_accuracy"]["std"],
            "test_NO_accuracy": summary["test_NO_accuracy"]["std"],
            "validation_loss": summary["validation_loss"]["std"], "test_loss": summary["test_loss"]["std"], })

def main():
    print("\n" + "=" * 115)
    print("CAUSALSPLIT-VQA | PATHVQA CENTRALIZED FULL-Z VQA | 10 SEEDS")
    print("=" * 115)
    print("PyTorch version:", torch.__version__)
    print("Seeds:", RUN_SEEDS)
    print("Reporting: mean +/- sample standard deviation (ddof=1)")
    print(f"Maximum epochs: {NUM_EPOCHS}")
    print(f"Early-stopping patience: {EARLY_STOPPING_PATIENCE}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA version:", torch.version.cuda)
    print("\nLoading PathVQA datasets...")
    train_dataset = PathVQADataset(pathvqa_root=PATHVQA_ROOT, split="train", transform=IMAGE_TRANSFORM, )
    val_dataset = PathVQADataset(pathvqa_root=PATHVQA_ROOT, split="validation", transform=IMAGE_TRANSFORM, )
    test_dataset = PathVQADataset(pathvqa_root=PATHVQA_ROOT, split="test", transform=IMAGE_TRANSFORM, )
    print("\nFinal Yes/No subset sizes:")
    print("Train samples     :", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Test samples      :", len(test_dataset))
    expected_sizes = (9751, 3125, 3362)
    actual_sizes = (len(train_dataset), len(val_dataset), len(test_dataset),)
    if actual_sizes != expected_sizes:
        raise RuntimeError("Unexpected PathVQA Yes/No subset sizes. "
        f"Expected {expected_sizes}, but got {actual_sizes}.")
    all_runs = []
    for run_idx, seed in enumerate(RUN_SEEDS, start=1):
        print("\n" + "=" * 115)
        print(f"RUN {run_idx}/{NUM_SEEDS} | SEED={seed}")
        print("=" * 115)
        result = run_one_seed(seed=seed, train_dataset=train_dataset, val_dataset=val_dataset,
            test_dataset=test_dataset, device=device, )
        all_runs.append(result)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8") as f:
            json.dump({"experiment": "PathVQA_centralized_full_Z_VQA_10seeds", "completed_runs": len(all_runs),
                "target_num_runs": NUM_SEEDS, "seeds": RUN_SEEDS, "runs": all_runs, }, f, indent=2, )
    summary = build_summary(all_runs)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_summary_csv(all_runs, summary)
    print("\n" + "=" * 115)
    print("FINAL PATHVQA CENTRALIZED FULL-Z VQA | 10 SEEDS")
    print("=" * 115)
    print(f"Validation Accuracy         : "f"{100.0 * summary['validation_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print(f"Validation Balanced Acc.    : "f"{100.0 * summary['validation_balanced_accuracy']['std']:.2f}%")
    print(f"Test Accuracy               : "f"{100.0 * summary['test_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print(f"Test Balanced Accuracy      : "f"{100.0 * summary['test_balanced_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['test_balanced_accuracy']['std']:.2f}%")
    print(f"Test YES Accuracy           : " f"{100.0 * summary['test_YES_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['test_YES_accuracy']['std']:.2f}%")
    print(f"Test NO Accuracy            : "f"{100.0 * summary['test_NO_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['test_NO_accuracy']['std']:.2f}%")
    print(f"Validation Loss             : "f"{summary['validation_loss']['mean']:.4f} +/- "f"{summary['validation_loss']['std']:.4f}")
    print(f"Test Loss                   : "f"{summary['test_loss']['mean']:.4f} +/- "f"{summary['test_loss']['std']:.4f}")
    print("\nPer-seed results:")
    for run in all_runs:
        print(f"  Seed {run['seed']} | "
        f"best epoch={run['best_epoch']:02d} | "
        f"val={100.0 * run['validation_accuracy']:.2f}% | "
        f"test={100.0 * run['test_accuracy']:.2f}% | "
        f"test bal={100.0 * run['test_balanced_accuracy']:.2f}%")
    print("\nRecommended paper reporting:")
    print(f"  Validation Accuracy = "f"{100.0 * summary['validation_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print(f"  Test Accuracy       = "f"{100.0 * summary['test_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("\nSaved outputs:")
    print("  All runs JSON :", ALL_RUNS_JSON)
    print("  Summary JSON  :", SUMMARY_JSON)
    print("  Summary CSV   :", SUMMARY_CSV)
    print("=" * 115 + "\n")

if __name__ == "__main__":
    main()
