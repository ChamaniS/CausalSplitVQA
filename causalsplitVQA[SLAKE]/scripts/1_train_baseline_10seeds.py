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
from torch.utils.data import DataLoader
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

SLAKE_ROOT = r"C:\Users\csj5\Projects\Data\Slake\SLAKE"
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
BASE_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_SEED, BASE_SEED + NUM_SEEDS))
OUTPUT_DIR = PROJECT_ROOT / "step1_centralized_vqa_slake_10seeds"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = OUTPUT_DIR / "centralized_vqa_slake_all_seed_results.json"
SUMMARY_JSON = OUTPUT_DIR / "centralized_vqa_slake_10seed_mean_std.json"
SUMMARY_CSV = OUTPUT_DIR / "centralized_vqa_slake_10seed_mean_std.csv"


def set_global_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
            "question": [sample["question"] for sample in batch],
            "label": torch.stack([sample["label"] for sample in batch]), }


# ============================================================
# CENTRALIZED FULL-Z VQA
# ============================================================
class BaselineVQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True)
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                                        hidden_dim=384, num_classes=2)

    def forward(self, images, questions):
        device = images.device
        with torch.no_grad():
            visual_tokens = self.vision_encoder(images)
            question_embedding = self.question_encoder(questions, device)
        return self.vqa_model(visual_tokens, question_embedding)


# ============================================================
# TRAIN / EVALUATE
# ============================================================
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        questions = batch["question"]
        logits = model(images, questions)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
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
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        questions = batch["question"]
        logits = model(images, questions)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        predictions = torch.argmax(logits, dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_samples += bs
    return (total_loss / max(total_samples, 1), total_correct / max(total_samples, 1),)


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


# ============================================================
# ONE SEED
# ============================================================
def run_one_seed(seed, train_dataset, val_dataset, test_dataset, device):
    print("\n" + "#" * 100)
    print(f"SLAKE CENTRALIZED FULL-Z VQA | SEED={seed}")
    print("#" * 100)
    set_global_seed(seed)
    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = seed_dir / "baseline_best.pth"
    history_path = seed_dir / "training_history.json"
    train_generator = torch.Generator()
    train_generator.manual_seed(int(seed) + 100000)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate, generator=train_generator, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    # Seed is set before construction so the trainable VQA head
    # receives a different reproducible initialization each run.
    set_global_seed(seed)
    model = BaselineVQA().to(device)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    print(f"Total parameters: "f"{sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: "f"{sum(p.numel() for p in trainable_parameters):,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Seed {seed} | Epoch {epoch:03d}/{NUM_EPOCHS:03d} | "
        f"Train loss={train_loss:.4f} | "
        f"Train acc={train_acc:.4f} | "
        f"Val loss={val_loss:.4f} | "
        f"Val acc={val_acc:.4f}")

        history.append({"epoch": int(epoch), "train_loss": float(train_loss), "train_accuracy": float(train_acc),
            "validation_loss": float(val_loss), "validation_accuracy": float(val_acc), })

        improved = val_acc > best_val_accuracy + 1e-12
        tied_better_loss = (abs(val_acc - best_val_accuracy) <= 1e-12 and val_loss < best_val_loss)

        if improved or tied_better_loss:
            best_val_accuracy = float(val_acc)
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)

            torch.save({"seed": int(seed), "best_epoch": best_epoch, "best_val_accuracy": best_val_accuracy,
                "best_val_loss": best_val_loss, "model_state_dict": model.state_dict(), }, str(model_save_path))

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    best_checkpoint = torch.load(str(model_save_path), map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)

    final_val_loss, final_val_accuracy = evaluate(model, val_loader, criterion, device)
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)

    print("\n" + "=" * 80)
    print(f"FINAL | SEED={seed}")
    print("=" * 80)
    print(f"Best epoch          : {best_epoch}")
    print(f"Validation accuracy : {final_val_accuracy:.4f}")
    print(f"Test accuracy       : {test_accuracy:.4f}")
    print(f"Validation loss     : {final_val_loss:.4f}")
    print(f"Test loss           : {test_loss:.4f}")
    print("=" * 80)

    result = {"seed": int(seed), "best_epoch": int(best_epoch), "validation_loss": float(final_val_loss),
        "validation_accuracy": float(final_val_accuracy), "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy), "checkpoint": str(model_save_path), "history": str(history_path), }
    del model, optimizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# ============================================================
# CSV
# ============================================================
def save_summary_csv(runs, summary):
    fields = ["seed", "best_epoch", "validation_accuracy", "test_accuracy", "validation_loss", "test_loss",
        "checkpoint", ]

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({"seed": run["seed"], "best_epoch": run["best_epoch"],
                "validation_accuracy": run["validation_accuracy"], "test_accuracy": run["test_accuracy"],
                "validation_loss": run["validation_loss"], "test_loss": run["test_loss"],
                "checkpoint": run["checkpoint"], })
        writer.writerow({})
        writer.writerow({"seed": "MEAN", "validation_accuracy": summary["validation_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"], "validation_loss": summary["validation_loss"]["mean"],
            "test_loss": summary["test_loss"]["mean"], })
        writer.writerow({"seed": "STD", "validation_accuracy": summary["validation_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"], "validation_loss": summary["validation_loss"]["std"],
            "test_loss": summary["test_loss"]["std"], })


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA | SLAKE CENTRALIZED FULL-Z VQA | 10 SEEDS")
    print("=" * 110)
    print("PyTorch version:", torch.__version__)
    print("Seeds:", RUN_SEEDS)
    print("Reporting: mean +/- sample standard deviation (ddof=1)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nLoading SLAKE datasets...")
    train_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="train", english_only=True, closed_only=True)

    val_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True)

    test_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="test", english_only=True, closed_only=True)

    print("Train samples     :", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Test samples      :", len(test_dataset))
    all_runs = []
    for run_idx, seed in enumerate(RUN_SEEDS, start=1):
        print("\n" + "=" * 110)
        print(f"RUN {run_idx}/{NUM_SEEDS} | SEED={seed}")
        print("=" * 110)
        result = run_one_seed(seed=seed, train_dataset=train_dataset, val_dataset=val_dataset,
            test_dataset=test_dataset, device=device)
        all_runs.append(result)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8") as f:
            json.dump({"experiment": "SLAKE_centralized_full_Z_VQA_10seeds", "completed_runs": len(all_runs),
                "target_num_runs": NUM_SEEDS, "seeds": RUN_SEEDS, "runs": all_runs, }, f, indent=2)
    val_accs = [r["validation_accuracy"] for r in all_runs]
    test_accs = [r["test_accuracy"] for r in all_runs]
    val_losses = [r["validation_loss"] for r in all_runs]
    test_losses = [r["test_loss"] for r in all_runs]
    val_acc_mean, val_acc_std = mean_std(val_accs)
    test_acc_mean, test_acc_std = mean_std(test_accs)
    val_loss_mean, val_loss_std = mean_std(val_losses)
    test_loss_mean, test_loss_std = mean_std(test_losses)

    summary = {"experiment": "SLAKE_centralized_full_Z_VQA_10seeds", "dataset": "SLAKE", "setting": "Centralized",
        "representation": "Full Z", "num_runs": NUM_SEEDS, "seeds": RUN_SEEDS,
        "std_definition": "sample standard deviation, ddof=1",
        "validation_accuracy": {"mean": val_acc_mean, "std": val_acc_std, "values": val_accs, },
        "test_accuracy": {"mean": test_acc_mean, "std": test_acc_std, "values": test_accs, },
        "validation_loss": {"mean": val_loss_mean, "std": val_loss_std, "values": val_losses, },
        "test_loss": {"mean": test_loss_mean, "std": test_loss_std, "values": test_losses, }, }

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_summary_csv(all_runs, summary)
    print("\n" + "=" * 110)
    print("FINAL SLAKE CENTRALIZED FULL-Z VQA | 10 SEEDS")
    print("=" * 110)
    print(f"Validation Accuracy : "f"{100.0 * val_acc_mean:.2f} +/- "f"{100.0 * val_acc_std:.2f}%")
    print(f"Test Accuracy       : "f"{100.0 * test_acc_mean:.2f} +/- "f"{100.0 * test_acc_std:.2f}%")
    print(f"Validation Loss     : "f"{val_loss_mean:.4f} +/- "f"{val_loss_std:.4f}")
    print(f"Test Loss           : "f"{test_loss_mean:.4f} +/- " f"{test_loss_std:.4f}")
    print("\nIndividual test accuracies:")
    for run in all_runs:
        print(f"  Seed {run['seed']}: "f"{100.0 * run['test_accuracy']:.2f}%")
    print("\nSaved outputs:")
    print("  All runs JSON :", ALL_RUNS_JSON)
    print("  Summary JSON  :", SUMMARY_JSON)
    print("  Summary CSV   :", SUMMARY_CSV)
    print("=" * 110 + "\n")


if __name__ == "__main__":
    main()
