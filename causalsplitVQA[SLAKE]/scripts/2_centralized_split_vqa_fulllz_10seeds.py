# ============================================================
# 2_centralized_split_vqa_fullZ_SLAKE_10SEEDS.py
# SLAKE Centralized Split VQA baseline | Full Z | 10 seeds
# Client:
#   image -> frozen ViT -> Z_full [B,196,384]
#   question -> frozen DistilBERT -> q [B,768]
# Split point:
#   transmit Full Z + q
# Server:
#   Full Z + q -> trainable ServerVQAModel -> Yes/No
# ============================================================
import sys
import json
import csv
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

SLAKE_ROOT = r"C:\Users\csj5\Projects\Data\Slake\SLAKE"
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
NUM_WORKERS = 0
NUM_CLASSES = 2
RUN_SEEDS = list(range(42, 52))
OUTPUT_DIR = PROJECT_ROOT / "step2_centralized_split_vqa_fullZ_slake_10seeds"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = OUTPUT_DIR / "centralized_split_fullZ_slake_all_seed_results.json"
SUMMARY_JSON = OUTPUT_DIR / "centralized_split_fullZ_slake_10seed_mean_std.json"
SUMMARY_CSV = OUTPUT_DIR / "centralized_split_fullZ_slake_10seed_mean_std.csv"


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def raw_collate(batch):
    return {"image": torch.stack([x["image"] for x in batch]), "question": [x["question"] for x in batch],
        "label": torch.stack([x["label"] for x in batch]).long(), }


class CachedSplitDataset(Dataset):
    def __init__(self, z_full, q, labels):
        self.z_full = z_full
        self.q = q
        self.labels = labels

    def __len__(self):
        return int(self.labels.size(0))

    def __getitem__(self, idx):
        return {"z_full": self.z_full[idx], "q": self.q[idx], "label": self.labels[idx], }


def cached_collate(batch):
    return {"z_full": torch.stack([x["z_full"] for x in batch]), "q": torch.stack([x["q"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(), }


# ============================================================
# CLIENT
# ============================================================
class SplitVQAClient(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, images, questions):
        self.vision_encoder.eval()
        self.question_encoder.eval()
        z_full = self.vision_encoder(images)
        q = self.question_encoder(questions, images.device)
        return z_full, q


@torch.no_grad()
def precompute_split(split_name, dataset, client, device):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=raw_collate, )
    z_all, q_all, y_all = [], [], []
    print("\n" + "=" * 90)
    print(f"PRECOMPUTING SLAKE {split_name.upper()} FULL-Z SPLIT ACTIVATIONS")
    print("=" * 90)
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        questions = batch["question"]
        labels = batch["label"].view(-1)
        z_full, q = client(images, questions)
        z_all.append(z_full.detach().cpu())
        q_all.append(q.detach().cpu())
        y_all.append(labels.detach().cpu())
        if (batch_idx + 1) % 25 == 0:
            seen = min((batch_idx + 1) * BATCH_SIZE, len(dataset))
            print(f"  processed {seen}/{len(dataset)}")
    cached = CachedSplitDataset(torch.cat(z_all, dim=0), torch.cat(q_all, dim=0), torch.cat(y_all, dim=0), )
    print("Samples      :", len(cached))
    print("Z_full shape :", list(cached.z_full.shape[1:]))
    print("q shape      :", list(cached.q.shape[1:]))
    return cached


# ============================================================
# SERVER
# ============================================================

class SplitVQAServer(nn.Module):
    def __init__(self, visual_dim, question_dim):
        super().__init__()

        self.vqa_model = ServerVQAModel(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, )

    def forward(self, z_full, q):
        return self.vqa_model(z_full, q)


# ============================================================
# TRAIN / EVAL
# ============================================================

def train_one_epoch(server, loader, optimizer, criterion, device):
    server.train()

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    for batch in loader:
        z_full = batch["z_full"].to(device)
        q = batch["q"].to(device)
        labels = batch["label"].to(device)
        logits = server(z_full, q)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pred = logits.argmax(dim=1)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((pred == labels).sum().item())
        total_n += bs
    return {"loss": total_loss / max(total_n, 1), "accuracy": total_correct / max(total_n, 1), }


@torch.no_grad()
def evaluate(server, loader, criterion, device):
    server.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for batch in loader:
        z_full = batch["z_full"].to(device)
        q = batch["q"].to(device)
        labels = batch["label"].to(device)
        logits = server(z_full, q)
        loss = criterion(logits, labels)
        pred = logits.argmax(dim=1)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((pred == labels).sum().item())
        total_n += bs
    return {"loss": total_loss / max(total_n, 1), "accuracy": total_correct / max(total_n, 1), }


# ============================================================
# COMMUNICATION
# ============================================================
def communication_profile(num_visual_tokens, visual_dim, question_dim):
    visual_bytes = int(num_visual_tokens) * int(visual_dim) * 4
    question_bytes = int(question_dim) * 4
    total_bytes = visual_bytes + question_bytes
    return {"num_transmitted_visual_tokens": int(num_visual_tokens), "representation_sent": "Full Z + q",
        "visual_payload_bytes_per_sample": int(visual_bytes),
        "visual_payload_kib_per_sample": float(visual_bytes / 1024.0),
        "question_payload_bytes_per_sample": int(question_bytes),
        "question_payload_kib_per_sample": float(question_bytes / 1024.0),
        "total_payload_bytes_per_sample": int(total_bytes),
        "total_payload_kib_per_sample": float(total_bytes / 1024.0), }


# ============================================================
# STATS
# ============================================================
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
def run_one_seed(seed, train_cached, val_cached, test_cached, visual_dim, question_dim, communication, device, ):
    print("\n" + "#" * 105)
    print(f"CENTRALIZED SPLIT VQA | SLAKE | FULL Z | SEED={seed}")
    print("#" * 105)
    set_seed(seed)
    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = seed_dir / "centralized_split_fullZ_best.pth"
    history_path = seed_dir / "training_history.json"
    train_generator = torch.Generator()
    train_generator.manual_seed(int(seed) + 100000)
    train_loader = DataLoader(train_cached, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=cached_collate, generator=train_generator, )

    val_loader = DataLoader(val_cached, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate, )

    test_loader = DataLoader(test_cached, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate, )
    set_seed(seed)
    server = SplitVQAServer(visual_dim=visual_dim, question_dim=question_dim, ).to(device)
    trainable = [p for p in server.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(server, train_loader, optimizer, criterion, device, )
        val_metrics = evaluate(server, val_loader, criterion, device, )
        print(f"Seed {seed} | Epoch {epoch:03d}/{NUM_EPOCHS:03d} | "
        f"Train loss={train_metrics['loss']:.4f} | "
        f"Train acc={train_metrics['accuracy']:.4f} | "
        f"Val loss={val_metrics['loss']:.4f} | "
        f"Val acc={val_metrics['accuracy']:.4f}")
        history.append({"epoch": int(epoch), "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]), "validation_loss": float(val_metrics["loss"]),
            "validation_accuracy": float(val_metrics["accuracy"]), })
        improved = val_metrics["accuracy"] > best_val_acc + 1e-12
        tied_better_loss = (
                abs(val_metrics["accuracy"] - best_val_acc) <= 1e-12 and val_metrics["loss"] < best_val_loss)
        if improved or tied_better_loss:
            best_val_acc = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            torch.save({"experiment": "centralized_split_vqa_fullZ", "dataset": "SLAKE", "seed": int(seed),
                "best_epoch": int(best_epoch), "best_val_accuracy": float(best_val_acc),
                "best_val_loss": float(best_val_loss), "server_state_dict": server.state_dict(),
                "server_hidden_dim": SERVER_HIDDEN_DIM, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                "num_epochs": NUM_EPOCHS, "communication": communication, }, str(checkpoint_path))

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    best = torch.load(str(checkpoint_path), map_location=device, )
    server.load_state_dict(best["server_state_dict"], strict=True, )
    final_val = evaluate(server, val_loader, criterion, device, )
    final_test = evaluate(server, test_loader, criterion, device, )
    print("\n" + "=" * 80)
    print(f"FINAL | SLAKE CENTRALIZED SPLIT VQA | SEED={seed}")
    print("=" * 80)
    print("Best epoch          :", best_epoch)
    print("Validation accuracy :", f"{final_val['accuracy']:.4f}")
    print("Test accuracy       :", f"{final_test['accuracy']:.4f}")
    print("Validation loss     :", f"{final_val['loss']:.4f}")
    print("Test loss           :", f"{final_test['loss']:.4f}")

    result = {"seed": int(seed), "best_epoch": int(best_epoch), "validation_accuracy": float(final_val["accuracy"]),
        "validation_loss": float(final_val["loss"]), "test_accuracy": float(final_test["accuracy"]),
        "test_loss": float(final_test["loss"]), "checkpoint": str(checkpoint_path), "history": str(history_path), }
    del server, optimizer, criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def save_csv(runs, summary):
    comm = summary["communication"]
    fields = ["seed", "best_epoch", "validation_accuracy", "test_accuracy", "validation_loss", "test_loss",
        "visual_tokens", "representation", "visual_KiB", "total_KiB", "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in runs:
            writer.writerow(
                {"seed": r["seed"], "best_epoch": r["best_epoch"], "validation_accuracy": r["validation_accuracy"],
                    "test_accuracy": r["test_accuracy"], "validation_loss": r["validation_loss"],
                    "test_loss": r["test_loss"], "visual_tokens": comm["num_transmitted_visual_tokens"],
                    "representation": "Full Z", "visual_KiB": comm["visual_payload_kib_per_sample"],
                    "total_KiB": comm["total_payload_kib_per_sample"], "checkpoint": r["checkpoint"], })
        writer.writerow({})
        writer.writerow({"seed": "MEAN", "validation_accuracy": summary["validation_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"], "validation_loss": summary["validation_loss"]["mean"],
            "test_loss": summary["test_loss"]["mean"], "visual_tokens": comm["num_transmitted_visual_tokens"],
            "representation": "Full Z", "visual_KiB": comm["visual_payload_kib_per_sample"],
            "total_KiB": comm["total_payload_kib_per_sample"], })
        writer.writerow({"seed": "STD", "validation_accuracy": summary["validation_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"], "validation_loss": summary["validation_loss"]["std"],
            "test_loss": summary["test_loss"]["std"], })


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 110)
    print("SLAKE CENTRALIZED SPLIT VQA | FULL Z | 10 SEEDS")
    print("=" * 110)
    print("Seeds         :", RUN_SEEDS)
    print("Batch size    :", BATCH_SIZE)
    print("Epochs        :", NUM_EPOCHS)
    print("Learning rate :", LEARNING_RATE)
    print("Weight decay  :", WEIGHT_DECAY)
    print("Hidden dim    :", SERVER_HIDDEN_DIM)
    print("Std           : sample std, ddof=1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nLoading SLAKE datasets...")

    train_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="train", english_only=True, closed_only=True, )

    val_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True, )

    test_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="test", english_only=True, closed_only=True, )
    print("Train samples     :", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Test samples      :", len(test_dataset))
    set_seed(42)
    client = SplitVQAClient().to(device)
    client.eval()
    visual_dim = int(client.vision_encoder.dim)
    question_dim = int(client.question_encoder.dim)
    print("\nVisual dim  :", visual_dim)
    print("Question dim:", question_dim)
    # --------------------------------------------------------
    # Precompute frozen activations once
    # --------------------------------------------------------
    train_cached = precompute_split("train", train_dataset, client, device, )
    val_cached = precompute_split("validation", val_dataset, client, device, )
    test_cached = precompute_split("test", test_dataset, client, device, )
    num_visual_tokens = int(train_cached.z_full.shape[1])
    communication = communication_profile(num_visual_tokens, visual_dim, question_dim, )
    print("\n" + "=" * 90)
    print("SPLIT-POINT COMMUNICATION")
    print("=" * 90)
    print("Visual tokens       :", communication["num_transmitted_visual_tokens"])
    print("Visual payload      :", f"{communication['visual_payload_kib_per_sample']:.2f} KiB/sample")
    print("Question payload    :", f"{communication['question_payload_kib_per_sample']:.2f} KiB/sample")
    print("Total payload       :", f"{communication['total_payload_kib_per_sample']:.2f} KiB/sample")
    del client
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # --------------------------------------------------------
    # 10 seeds
    # --------------------------------------------------------
    all_runs = []
    for run_idx, seed in enumerate(RUN_SEEDS, start=1):
        print("\n" + "=" * 110)
        print(f"RUN {run_idx}/{len(RUN_SEEDS)} | SEED={seed}")
        print("=" * 110)
        result = run_one_seed(seed=seed, train_cached=train_cached, val_cached=val_cached, test_cached=test_cached,
            visual_dim=visual_dim, question_dim=question_dim, communication=communication, device=device, )
        all_runs.append(result)
        # Save progress after each seed.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8") as f:
            json.dump({"experiment": "SLAKE_Centralized_Split_VQA_FullZ_10seeds", "completed_runs": len(all_runs),
                "target_num_runs": len(RUN_SEEDS), "seeds": RUN_SEEDS, "communication": communication,
                "runs": all_runs, }, f, indent=2)
    val_accs = [r["validation_accuracy"] for r in all_runs]
    test_accs = [r["test_accuracy"] for r in all_runs]
    val_losses = [r["validation_loss"] for r in all_runs]
    test_losses = [r["test_loss"] for r in all_runs]
    best_epochs = [r["best_epoch"] for r in all_runs]
    val_acc_mean, val_acc_std = mean_std(val_accs)
    test_acc_mean, test_acc_std = mean_std(test_accs)
    val_loss_mean, val_loss_std = mean_std(val_losses)
    test_loss_mean, test_loss_std = mean_std(test_losses)
    best_epoch_mean, best_epoch_std = mean_std(best_epochs)
    summary = {"experiment": "SLAKE_Centralized_Split_VQA_FullZ_10seeds", "dataset": "SLAKE",
        "method": "Centralized Split VQA", "setting": "Split", "representation_sent": "Full Z + q",
        "num_runs": len(RUN_SEEDS), "seeds": RUN_SEEDS, "std_definition": "sample standard deviation, ddof=1",
        "training_config": {"batch_size": BATCH_SIZE, "num_epochs": NUM_EPOCHS, "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "server_hidden_dim": SERVER_HIDDEN_DIM, "loss": "CrossEntropyLoss",
            "checkpoint_selection": ("highest validation accuracy; "
                                     "lower validation loss tie-breaker"), }, "communication": communication,
        "best_epoch": {"mean": best_epoch_mean, "std": best_epoch_std, "values": best_epochs, },
        "validation_accuracy": {"mean": val_acc_mean, "std": val_acc_std, "values": val_accs, },
        "test_accuracy": {"mean": test_acc_mean, "std": test_acc_std, "values": test_accs, },
        "validation_loss": {"mean": val_loss_mean, "std": val_loss_std, "values": val_losses, },
        "test_loss": {"mean": test_loss_mean, "std": test_loss_std, "values": test_losses, }, }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_csv(all_runs, summary)
    print("\n" + "=" * 110)
    print("FINAL SLAKE CENTRALIZED SPLIT VQA | FULL Z | 10 SEEDS")
    print("=" * 110)
    print(f"Validation Accuracy : " f"{100.0 * val_acc_mean:.2f} +/- "f"{100.0 * val_acc_std:.2f}%")
    print(f"Test Accuracy       : "f"{100.0 * test_acc_mean:.2f} +/- "f"{100.0 * test_acc_std:.2f}%")
    print(f"Validation Loss     : "f"{val_loss_mean:.4f} +/- "f"{val_loss_std:.4f}")
    print(f"Test Loss           : "f"{test_loss_mean:.4f} +/- "f"{test_loss_std:.4f}")
    print("\nIndividual test accuracies:")
    for r in all_runs:
        print(f"  Seed {r['seed']}: "f"{100.0 * r['test_accuracy']:.2f}%")
    print("\nFINAL TABLE ROW")
    print("Method                    : Centralized Split VQA")
    print("Setting                   : Split")
    print("Transmitted visual tokens :", communication["num_transmitted_visual_tokens"], )
    print("Representation sent       : Full Z")
    print("Visual KiB                :", f"{communication['visual_payload_kib_per_sample']:.2f}", )
    print("Total KiB:", f"{communication['total_payload_kib_per_sample']:.2f}", )
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()
