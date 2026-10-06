# ============================================================
# 6_train_centralized_server_ce_vqarad.py
#
# CausalSplit-VQA
# VQA-RAD CENTRALIZED PIPELINE - TRAINABLE SERVER VQA
#
# Version 2:
#   - NO SplitFed
#   - Frozen local encoders
#   - Frozen grounding module
#   - Frozen latent MCSR
#   - Train ONLY the server VQA model
#   - Cross-Entropy loss ONLY
#
# Goal:
#   Adapt the server to the learned latent representation Z_min.
#
# Pipeline:
#
#   Image x
#      |
#      v
#   Frozen ViT --------------------> Z_full [B,196,384]
#
#   Question q
#      |
#      v
#   Frozen DistilBERT -------------> q_emb [B,768]
#
#   Z_full + q_emb
#      |
#      v
#   Frozen MCSR --------------------> Z_min [B,K,384]
#
#   Z_min + q_emb
#      |
#      v
#   TRAINABLE SERVER VQA ----------> logits
#
# Loss:
#
#   L_server = CrossEntropy(logits, y)
#
# Nothing else is trained in this script.
# ============================================================
import sys
import json
import csv
import random
import importlib.util
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
                            PROJECT_ROOT / "4_train_minimal_representation_corrected.py", ]
STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]

#MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation_vqarad" / "minimal_representation_best.pth", ]

MCSR_CHECKPOINT_CANDIDATES = [
    PROJECT_ROOT
    / "step4_minimal_representation_vqarad"
    / "latent_mcsr_K4_best.pth",
]

MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break
if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]

#OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_trainable_server_ce_vqarad")
#OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
#BEST_SERVER_PATH = (OUTPUT_DIR / "centralized_server_ce_best_vqarad.pth")
#RESULTS_PATH = (OUTPUT_DIR / "centralized_server_ce_results_vqarad.json")
#PER_SAMPLE_PATH = (OUTPUT_DIR / "centralized_server_ce_test_per_sample_vqarad.json")

OUTPUT_DIR = (
    PROJECT_ROOT
    / "step6_centralized_trainable_server_ce_vqarad_K4"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

BEST_SERVER_PATH = (
    OUTPUT_DIR
    / "centralized_server_ce_best_vqarad_K4.pth"
)

RESULTS_PATH = (
    OUTPUT_DIR
    / "centralized_server_ce_results_vqarad_K4.json"
)

PER_SAMPLE_PATH = (
    OUTPUT_DIR
    / "centralized_server_ce_test_per_sample_vqarad_K4.json"
)


SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
DROPOUT = 0.10
INITIALIZE_FROM_FULL_PROXY = True

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_python_module(module_name, file_path, ):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_torch_load(path, device, ):
    return torch.load(str(path), map_location=device, )

def build_dataset_and_loader(s4, split, shuffle, ):
    """
    Build a loader from the EXACT fixed VQA-RAD split created
    in Stage 1.
    """
    split_path = getattr(s4, "SPLIT_INFO_PATH", None, )
    if (split_path is not None and not Path(split_path).exists()):
        raise FileNotFoundError(f"VQA-RAD fixed split file not found:\n{split_path}")
    (train_records, val_records, test_records,) = s4.load_fixed_split_records()
    if split == "train":
        records = train_records
    elif split == "validation":
        records = val_records
    elif split == "test":
        records = test_records
    else:
        raise ValueError(f"Unsupported VQA-RAD split: {split}. "
        f"Use 'train', 'validation', or 'test'.")
    base = s4.VQARadDataset(records)
    dataset = s4.IndexedDataset(base)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, )
    return (dataset, loader,)
# ============================================================
# SERVER VQA MODEL
#
# This server has the SAME basic architecture as the Step-2
# question-conditioned proxy, but it is trained specifically
# on Z_min.
#
# Input:
#   Z_min : [B,K,384]
#   q     : [B,768]
#
# Output:
#   logits : [B,2]
# ============================================================
class CentralizedMinimalServerVQA(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, dropout=0.10, ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes, ), )

    def forward(self, z_min, question_embedding, ):
        # z_min:
        # [B,K,D]
        v = self.visual_norm(self.visual_projection(z_min))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(dim=-1)
        scores = (scores / (self.hidden_dim ** 0.5))
        attention = F.softmax(scores, dim=1, )
        pooled_visual = (attention.unsqueeze(-1) * v).sum(dim=1)
        interaction = (pooled_visual * q)
        fused = torch.cat([pooled_visual, q, interaction, ], dim=-1, )
        logits = self.classifier(fused)
        return logits

@torch.no_grad()
def extract_zmin(feature_model, mcsr, images, questions, ):
    (z_full, q, grounding,) = feature_model.extract(images, questions, )
    (z_min, latent_attention,) = mcsr(z_full, q, )
    return (z_full, q, z_min,)

def train_one_epoch(feature_model, mcsr, server, loader, optimizer, criterion, device, ):
    feature_model.eval()
    mcsr.eval()
    server.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        with torch.no_grad():
            (z_full, q, z_min,) = extract_zmin(feature_model, mcsr, images, questions, )
        logits = server(z_min, q, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(server.parameters(), max_norm=5.0, )
        optimizer.step()
        pred = logits.argmax(dim=-1)
        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((pred == labels).sum().item())
        total_samples += batch_size
    return {"loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples, }

@torch.no_grad()
def evaluate(feature_model, mcsr, server, loader, criterion, device, save_per_sample=False, ):
    feature_model.eval()
    mcsr.eval()
    server.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    true_prob_sum = 0.0
    per_sample = []
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        image_names = batch["img_name"]
        dataset_indices = batch["dataset_index"]
        (z_full, q, z_min,) = extract_zmin(feature_model, mcsr, images, questions, )
        logits = server(z_min, q, )
        loss = criterion(logits, labels, )
        probs = F.softmax(logits, dim=-1, )
        pred = logits.argmax(dim=-1)
        batch_size = labels.size(0)
        rows = torch.arange(batch_size, device=device, )
        true_prob = probs[rows, labels,]
        total_loss += float(loss.item()) * batch_size
        total_correct += int((pred == labels).sum().item())
        true_prob_sum += float(true_prob.sum().item())
        total_samples += batch_size
        if save_per_sample:
            for b in range(batch_size):
                per_sample.append({"dataset_index": int(dataset_indices[b]),
                    "img_name": str(image_names[b]),
                    "question": str(questions[b]),
                    "true_label": int(labels[b].item()),
                    "prediction": int(pred[b].item()),
                    "correct": bool(pred[b].item() == labels[b].item()),
                    "true_class_probability": float(true_prob[b].item()), })
        if ((batch_idx + 1) % 25 == 0):
            print(f"  evaluated "
            f"{min(total_samples, len(loader.dataset))}"
            f"/{len(loader.dataset)}")
    return ({"loss": total_loss / total_samples,"accuracy": total_correct / total_samples,"true_class_probability": true_prob_sum / total_samples, }, per_sample,)

BASE_RUN_SEED = 42
NUM_SEEDS = 10
RUN_SEEDS = list(range(BASE_RUN_SEED, BASE_RUN_SEED + NUM_SEEDS))
MULTISEED_OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_trainable_server_ce_vqarad_10seeds")
MULTISEED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = (MULTISEED_OUTPUT_DIR / "centralized_zmin_vqarad_all_seed_results.json")
SUMMARY_JSON = (MULTISEED_OUTPUT_DIR / "centralized_zmin_vqarad_10seed_mean_std.json")
SUMMARY_CSV = (MULTISEED_OUTPUT_DIR / "centralized_zmin_vqarad_10seed_mean_std.csv")

def set_global_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))

def make_loader(s4, dataset, shuffle, run_seed=None):
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(run_seed) + 100000)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, generator=generator, )

def build_server_from_proxy(s4, visual_dim, question_dim, dropout, device, run_seed, ):
    set_global_seed(run_seed)
    server = CentralizedMinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(device)
    if INITIALIZE_FROM_FULL_PROXY:
        initial_proxy = s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim,
            hidden_dim=SERVER_HIDDEN_DIM, num_classes=s4.NUM_CLASSES, ).to(device)
        s4.load_proxy_checkpoint(initial_proxy, s4.PROXY_CHECKPOINT, device, )
        server.load_state_dict(initial_proxy.state_dict(), strict=True, )
        del initial_proxy
    return server

def run_one_seed(run_seed, s4, train_dataset, val_dataset, test_dataset, feature_model, mcsr, visual_dim, question_dim,
        num_latents, dropout, device, ):
    print("\n" + "#" * 110)
    print(f"CAUSALSPLIT-VQA CENTRALIZED | VQA-RAD | "
    f"RUN SEED={run_seed}")
    print("#" * 110)
    set_global_seed(run_seed)
    seed_dir = MULTISEED_OUTPUT_DIR / f"seed_{run_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    best_server_path = seed_dir / "centralized_server_ce_best_vqarad.pth"
    history_path = seed_dir / "training_history.json"
    per_sample_path = seed_dir / "test_per_sample.json"
    train_loader = make_loader(s4, train_dataset, True, run_seed=run_seed)
    val_loader = make_loader(s4, val_dataset, False, run_seed=run_seed)
    test_loader = make_loader(s4, test_dataset, False, run_seed=run_seed)
    server = build_server_from_proxy(s4=s4, visual_dim=visual_dim, question_dim=question_dim, dropout=dropout,
        device=device, run_seed=run_seed, )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    initial_val, _ = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=val_loader,
        criterion=criterion, device=device, )
    print(f"Initial validation accuracy: "
    f"{initial_val['accuracy']:.4f}")
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(feature_model=feature_model, mcsr=mcsr, server=server, loader=train_loader,
            optimizer=optimizer, criterion=criterion, device=device, )
        val_metrics, _ = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=val_loader,
            criterion=criterion, device=device, )
        history.append({"epoch": int(epoch), "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]), "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]), })
        print(f"Seed {run_seed} | Epoch {epoch:03d}/{NUM_EPOCHS:03d} | "
        f"Train loss={train_metrics['loss']:.5f} | "
        f"Train acc={train_metrics['accuracy']:.4f} | "
        f"Val loss={val_metrics['loss']:.5f} | "
        f"Val acc={val_metrics['accuracy']:.4f}")
        improved = val_metrics["accuracy"] > best_val_accuracy + 1e-8
        tied_better_loss = (
                abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-8 and val_metrics["loss"] < best_val_loss)
        if improved or tied_better_loss:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save(
                {"architecture": "centralized_minimal_server_ce", "dataset": "VQA-RAD", "run_seed": int(run_seed),
                    "split_protocol": "fixed_image_disjoint_seed42", "mcsr_checkpoint": str(MCSR_CHECKPOINT),
                    "num_latents": int(num_latents), "best_epoch": int(best_epoch),
                    "best_validation_accuracy": best_val_accuracy, "best_validation_loss": best_val_loss,
                    "server_state_dict": server.state_dict(),
                    "server_config": {"visual_dim": int(visual_dim), "question_dim": int(question_dim),
                        "hidden_dim": int(SERVER_HIDDEN_DIM), "num_classes": int(s4.NUM_CLASSES),
                        "dropout": float(dropout), },
                    "training_config": {"loss": "cross_entropy_only", "learning_rate": float(LEARNING_RATE),
                        "weight_decay": float(WEIGHT_DECAY),
                        "initialized_from_full_proxy": bool(INITIALIZE_FROM_FULL_PROXY), }, }, str(best_server_path), )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping after {EARLY_STOPPING_PATIENCE} "
            f"epochs without validation improvement.")
            break
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    best_checkpoint = safe_torch_load(best_server_path, device)
    server.load_state_dict(best_checkpoint["server_state_dict"], strict=True, )
    server.eval()
    final_val, _ = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=val_loader,
        criterion=criterion, device=device, )
    final_test, test_per_sample = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=test_loader,
        criterion=criterion, device=device, save_per_sample=True, )
    with open(per_sample_path, "w", encoding="utf-8") as f:
        json.dump(test_per_sample, f, indent=2)
    print("\n" + "=" * 90)
    print(f"FINAL | VQA-RAD CAUSALSPLIT-VQA CENTRALIZED | "
    f"SEED={run_seed}")
    print("=" * 90)
    print(f"Best epoch      : {best_epoch}")
    print(f"Validation acc  : {final_val['accuracy']:.4f}")
    print(f"Validation loss : {final_val['loss']:.5f}")
    print(f"Test acc        : {final_test['accuracy']:.4f}")
    print(f"Test loss       : {final_test['loss']:.5f}")
    print(f"True-class prob : "
    f"{final_test['true_class_probability']:.4f}")
    print("=" * 90)
    result = {"run_seed": int(run_seed), "best_epoch": int(best_epoch), "num_latents": int(num_latents),
        "initial_validation": initial_val, "validation": final_val, "test": final_test,
        "checkpoint": str(best_server_path), "history": str(history_path), "per_sample": str(per_sample_path), }
    del server, optimizer, criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def aggregate_runs(all_runs, num_latents, visual_dim, num_visual_tokens):
    val_accs = [r["validation"]["accuracy"] for r in all_runs]
    test_accs = [r["test"]["accuracy"] for r in all_runs]
    val_losses = [r["validation"]["loss"] for r in all_runs]
    test_losses = [r["test"]["loss"] for r in all_runs]
    test_true_probs = [r["test"]["true_class_probability"] for r in all_runs]
    best_epochs = [r["best_epoch"] for r in all_runs]
    val_acc_mean, val_acc_std = mean_std(val_accs)
    test_acc_mean, test_acc_std = mean_std(test_accs)
    val_loss_mean, val_loss_std = mean_std(val_losses)
    test_loss_mean, test_loss_std = mean_std(test_losses)
    true_prob_mean, true_prob_std = mean_std(test_true_probs)
    best_epoch_mean, best_epoch_std = mean_std(best_epochs)
    reduction = 100.0 * (1.0 - float(num_latents) / float(num_visual_tokens))
    return {"experiment": "VQA-RAD_CausalSplit-VQA_Centralized_10seeds", "dataset": "VQA-RAD", "setting": "Centralized",
        "representation": "Z_min", "splitfed": False, "num_runs": len(all_runs),
        "run_seeds": [int(r["run_seed"]) for r in all_runs], "num_latents": int(num_latents),
        "visual_dim": int(visual_dim), "z_min_shape": ["B", int(num_latents), int(visual_dim)],
        "nominal_token_count_reduction_percentage": reduction, "std_definition": "sample standard deviation, ddof=1",
        "validation_accuracy": {"mean": val_acc_mean, "std": val_acc_std, "values": val_accs, },
        "test_accuracy": {"mean": test_acc_mean, "std": test_acc_std, "values": test_accs, },
        "validation_loss": {"mean": val_loss_mean, "std": val_loss_std, "values": val_losses, },
        "test_loss": {"mean": test_loss_mean, "std": test_loss_std, "values": test_losses, },
        "test_true_class_probability": {"mean": true_prob_mean, "std": true_prob_std, "values": test_true_probs, },
        "best_epoch": {"mean": best_epoch_mean, "std": best_epoch_std, "values": best_epochs, }, }

def save_summary_csv(all_runs, summary):
    fields = ["run_seed", "best_epoch", "validation_accuracy", "test_accuracy", "validation_loss", "test_loss",
        "test_true_class_probability", "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in all_runs:
            writer.writerow({"run_seed": run["run_seed"], "best_epoch": run["best_epoch"],
                "validation_accuracy": run["validation"]["accuracy"], "test_accuracy": run["test"]["accuracy"],
                "validation_loss": run["validation"]["loss"], "test_loss": run["test"]["loss"],
                "test_true_class_probability": run["test"]["true_class_probability"],
                "checkpoint": run["checkpoint"], })
        writer.writerow({})
        writer.writerow({"run_seed": "MEAN", "best_epoch": summary["best_epoch"]["mean"],
            "validation_accuracy": summary["validation_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"], "validation_loss": summary["validation_loss"]["mean"],
            "test_loss": summary["test_loss"]["mean"],
            "test_true_class_probability": summary["test_true_class_probability"]["mean"], })
        writer.writerow({"run_seed": "STD", "best_epoch": summary["best_epoch"]["std"],
            "validation_accuracy": summary["validation_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"], "validation_loss": summary["validation_loss"]["std"],
            "test_loss": summary["test_loss"]["std"],
            "test_true_class_probability": summary["test_true_class_probability"]["std"], })

def main():
    print("\n" + "=" * 115)
    print("CAUSALSPLIT-VQA | VQA-RAD CENTRALIZED Z_min SERVER | "
          "10-SEED EXPERIMENT")
    print("=" * 115)
    print("PyTorch version:", torch.__version__)
    print("Training seeds:", RUN_SEEDS)
    print("Reporting: mean +/- sample standard deviation (ddof=1)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nProject root:", PROJECT_ROOT)
    print("Stage-4 latent script:", STAGE4_SCRIPT)
    print("MCSR checkpoint:", MCSR_CHECKPOINT)
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find latent MCSR training script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find MCSR checkpoint:\n{MCSR_CHECKPOINT}")
    s4 = load_python_module("causalsplit_stage4_latent_vqarad_10seed", STAGE4_SCRIPT, )
    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if checkpoint.get("architecture", None) != "latent_mcsr":
        raise RuntimeError("Expected architecture='latent_mcsr'.")
    checkpoint_dataset = checkpoint.get("dataset", None)
    if (checkpoint_dataset is not None and str(checkpoint_dataset).strip().lower() not in {"vqa-rad", "vqarad"}):
        raise RuntimeError(f"Expected VQA-RAD MCSR checkpoint, got: {checkpoint_dataset}")
    num_latents = int(checkpoint["num_latents"])

    if num_latents != 4:
        raise RuntimeError(f"Expected K=4 checkpoint, but loaded K={num_latents}")

    config = checkpoint.get("model_config", {})
    visual_dim_ckpt = int(config.get("visual_dim", 384))
    question_dim_ckpt = int(config.get("question_dim", 768))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", DROPOUT))
    print("\nSelected latent budget K:", num_latents)
    # Load fixed datasets ONCE. The split does not change across seeds.
    train_dataset, _ = build_dataset_and_loader(s4, "train", shuffle=False)
    val_dataset, _ = build_dataset_and_loader(s4, "validation", shuffle=False)
    test_dataset, _ = build_dataset_and_loader(s4, "test", shuffle=False)
    print("Train samples     :", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Test samples      :", len(test_dataset))
    # Frozen feature model.
    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dim mismatch: {visual_dim} vs {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dim mismatch: {question_dim} vs {question_dim_ckpt}")
    # Frozen MCSR.
    print("Loading frozen latent MCSR...")
    mcsr = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
        num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(device)
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False
    # Verify frozen pieces.
    if sum(p.numel() for p in feature_model.parameters() if p.requires_grad) != 0:
        raise RuntimeError("Feature model must remain frozen.")
    if sum(p.numel() for p in mcsr.parameters() if p.requires_grad) != 0:
        raise RuntimeError("MCSR must remain frozen.")
    all_runs = []
    for run_number, run_seed in enumerate(RUN_SEEDS, start=1):
        print("\n" + "=" * 115)
        print(f"RUN {run_number}/{NUM_SEEDS} | "
        f"TRAINING SEED={run_seed}")
        print("=" * 115)
        result = run_one_seed(run_seed=run_seed, s4=s4, train_dataset=train_dataset, val_dataset=val_dataset,
            test_dataset=test_dataset, feature_model=feature_model, mcsr=mcsr, visual_dim=visual_dim,
            question_dim=question_dim, num_latents=num_latents, dropout=dropout, device=device, )
        all_runs.append(result)
        # Save after every seed for recoverability.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8") as f:
            json.dump({"experiment": ("VQA-RAD_CausalSplit-VQA_Centralized_10seeds"), "target_num_runs": int(NUM_SEEDS),
                "completed_runs": len(all_runs), "run_seeds": RUN_SEEDS, "num_latents": int(num_latents),
                "runs": all_runs, }, f, indent=2, )
    summary = aggregate_runs(all_runs=all_runs, num_latents=num_latents, visual_dim=visual_dim,
        num_visual_tokens=s4.NUM_VISUAL_TOKENS, )
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_summary_csv(all_runs, summary)
    print("\n" + "=" * 115)
    print("FINAL VQA-RAD CAUSALSPLIT-VQA CENTRALIZED | "
          "10 SEEDS | MEAN +/- SAMPLE STD")
    print("=" * 115)
    print(f"Latent budget K       : {num_latents}")
    print(f"Z_min shape           : [B, {num_latents}, {visual_dim}]")
    print(f"Token reduction       : "f"{summary['nominal_token_count_reduction_percentage']:.2f}%")
    print("\nValidation:")
    print(f"  Accuracy            : "f"{100.0 * summary['validation_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print(f"  Loss                : "f"{summary['validation_loss']['mean']:.5f} +/- "f"{summary['validation_loss']['std']:.5f}")
    print("\nTest:")
    print(f"  Accuracy            : "f"{100.0 * summary['test_accuracy']['mean']:.2f} +/- "f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print(f"  Loss                : "f"{summary['test_loss']['mean']:.5f} +/- "f"{summary['test_loss']['std']:.5f}")
    print(f"  True-class prob     : "f"{summary['test_true_class_probability']['mean']:.4f} +/- "f"{summary['test_true_class_probability']['std']:.4f}")
    print("\nIndividual test accuracies:")
    for run in all_runs:
        print(f"  Seed {run['run_seed']}: "
        f"{100.0 * run['test']['accuracy']:.2f}%")
    print("\nSaved outputs:")
    print("  All runs JSON :", ALL_RUNS_JSON)
    print("  Summary JSON  :", SUMMARY_JSON)
    print("  Summary CSV   :", SUMMARY_CSV)
    print("=" * 115 + "\n")

if __name__ == "__main__":
    main()
