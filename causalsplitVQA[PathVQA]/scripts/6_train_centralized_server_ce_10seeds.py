# ============================================================
# 6_train_centralized_server_ce.py
#
# CausalSplit-VQA - PathVQA
# CENTRALIZED PIPELINE - TRAINABLE SERVER VQA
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

STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation.py",
                            SCRIPT_DIR / "4_train_minimal_representation_pathvqa.py", ]
STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]

MCSR_CHECKPOINT_CANDIDATES = [
    PROJECT_ROOT / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break

if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]

OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_trainable_server_ce_pathvqa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
BEST_SERVER_PATH = (OUTPUT_DIR / "centralized_server_ce_pathvqa_best.pth")
RESULTS_PATH = (OUTPUT_DIR / "centralized_server_ce_pathvqa_results.json")
PER_SAMPLE_PATH = (OUTPUT_DIR / "centralized_server_ce_pathvqa_test_per_sample.json")

SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 256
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
    Load the binary Yes/No PathVQA subset from the saved
    Hugging Face DatasetDict used by the earlier PathVQA stages.
    """
    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))
    if split not in dataset_dict:
        raise ValueError(f"PathVQA split '{split}' not found. "
        f"Available splits: {list(dataset_dict.keys())}")
    base = s4.PathVQADataset(dataset_dict=dataset_dict, split=split, transform=s4.IMAGE_TRANSFORM, )
    dataset = s4.IndexedDataset(base)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, pin_memory=torch.cuda.is_available(), )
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
        image_names = batch["image_id"]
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
                    "image_id": str(image_names[b]),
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
    return ({"loss": total_loss / total_samples,
                "accuracy": total_correct / total_samples,
                "true_class_probability": true_prob_sum / total_samples, }, per_sample,)

def run_single_seed():
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA - PATHVQA CENTRALIZED SERVER TRAINING")
    print("FROZEN MCSR + TRAINABLE SERVER VQA | CROSS-ENTROPY ONLY")
    print("=" * 110)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("Stage-4 latent script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("\nCould not find latent MCSR training script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError("\nCould not find latent MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")

    s4 = load_python_module("causalsplit_stage4_latent", STAGE4_SCRIPT, )
    print("PathVQA root:", s4.PATHVQA_ROOT, )

    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("\nThe checkpoint is not the PathVQA latent-MCSR model.")
    num_latents = int(checkpoint["num_latents"])
    config = checkpoint.get("model_config", {}, )
    visual_dim_ckpt = int(config.get("visual_dim", 384, ))
    question_dim_ckpt = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(config.get("dropout", DROPOUT, ))
    print("\nSelected latent budget K:", num_latents, )

    print("\nLoading PathVQA datasets...")
    train_dataset, train_loader = (build_dataset_and_loader(s4, "train", shuffle=True, ))
    val_dataset, val_loader = (build_dataset_and_loader(s4, "validation", shuffle=False, ))
    test_dataset, test_loader = (build_dataset_and_loader(s4, "test", shuffle=False, ))
    print("Train samples     :", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )
    print("Test samples      :", len(test_dataset), )

    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: "
        f"{visual_dim} vs checkpoint {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: "
        f"{question_dim} vs checkpoint {question_dim_ckpt}")

    print("\nLoading frozen latent MCSR...")
    mcsr = (s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim,
        question_dim=question_dim,
        num_latents=num_latents,
        num_heads=num_heads,
        dropout=dropout, ).to(device))
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    print("\nBuilding trainable server VQA...")
    server = (CentralizedMinimalServerVQA(visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES,
        dropout=dropout, ).to(device))
    # --------------------------------------------------------
    # Initialize server from existing full-Z proxy.
    # This DOES NOT freeze it.
    # It only provides a better starting point.
    # --------------------------------------------------------
    if INITIALIZE_FROM_FULL_PROXY:
        print("Initializing server from PathVQA full-Z proxy weights...")
        initial_proxy = (s4.QuestionConditionedProxy(visual_dim=visual_dim,
            question_dim=question_dim,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=s4.NUM_CLASSES, ).to(device))
        s4.load_proxy_checkpoint(initial_proxy, s4.PROXY_CHECKPOINT, device, )
        server.load_state_dict(initial_proxy.state_dict(), strict=True, )
        del initial_proxy
    else:
        print("Server initialized randomly.")

    frozen_feature_params = sum(p.numel() for p in feature_model.parameters() if p.requires_grad)
    frozen_mcsr_params = sum(p.numel() for p in mcsr.parameters() if p.requires_grad)
    server_trainable_params = sum(p.numel() for p in server.parameters() if p.requires_grad)
    print("\nTrainable parameter check:")
    print("  Feature model trainable:", frozen_feature_params, )
    print("  MCSR trainable         :", frozen_mcsr_params, )
    print("  Server trainable       :", server_trainable_params, )
    if frozen_feature_params != 0:
        raise RuntimeError("Feature model must remain frozen.")
    if frozen_mcsr_params != 0:
        raise RuntimeError("MCSR must remain frozen.")
    if server_trainable_params == 0:
        raise RuntimeError("Server should be trainable.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(server.parameters(), lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, )

    print("\nEvaluating server before adaptation...")
    (initial_val, _,) = evaluate(feature_model=feature_model,
        mcsr=mcsr,
        server=server,
        loader=val_loader,
        criterion=criterion,
        device=device, )
    print(f"Initial validation accuracy: "
    f"{initial_val['accuracy']:.4f}")

    print("\n" + "=" * 110)
    print("TRAINING SERVER ON FROZEN Z_min")
    print("LOSS = CROSS-ENTROPY ONLY")
    print("=" * 110)
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = train_one_epoch(feature_model=feature_model,
            mcsr=mcsr,
            server=server,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device, )
        (val_metrics, _,) = evaluate(feature_model=feature_model,
            mcsr=mcsr,
            server=server,
            loader=val_loader,
            criterion=criterion,
            device=device, )
        history.append({"epoch": int(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]), })
        print(f"\nEpoch {epoch:03d}/{NUM_EPOCHS}")
        print(f"  Train loss : "
        f"{train_metrics['loss']:.5f}")
        print(f"  Train acc  : "
        f"{train_metrics['accuracy']:.4f}")
        print(f"  Val loss   : "
        f"{val_metrics['loss']:.5f}")
        print(f"  Val acc    : "
        f"{val_metrics['accuracy']:.4f}")
        improved = False
        # Primary criterion = validation accuracy.
        # Tie-breaker = lower validation loss.
        if (val_metrics["accuracy"] > best_val_accuracy + 1e-8):
            improved = True
        elif (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-8 and val_metrics["loss"] < best_val_loss):
            improved = True
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"architecture": "centralized_minimal_server_ce",
                "dataset": "PathVQA",
                "task": "binary_yes_no",
                "num_latents": int(num_latents),
                "best_epoch": int(best_epoch),
                "server_state_dict": server.state_dict(),
                "server_config": {"visual_dim": int(visual_dim),
                    "question_dim": int(question_dim),
                    "hidden_dim": int(SERVER_HIDDEN_DIM),
                    "num_classes": int(s4.NUM_CLASSES),
                    "dropout": float(dropout), },
                "training_config": {"loss": "cross_entropy_only",
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "initialized_from_full_proxy": bool(INITIALIZE_FROM_FULL_PROXY), },
                "best_validation": val_metrics, }, str(BEST_SERVER_PATH), )
            print("  >>> Saved new best server")
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print(f"No validation improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break

    print("\nLoading best server checkpoint...")
    best_checkpoint = safe_torch_load(BEST_SERVER_PATH, device, )
    server.load_state_dict(best_checkpoint["server_state_dict"], strict=True, )
    server.eval()

    (final_val, _,) = evaluate(feature_model=feature_model,
        mcsr=mcsr,
        server=server,
        loader=val_loader,
        criterion=criterion,
        device=device, )

    print("\nEvaluating best server on test set...")
    (final_test, test_per_sample,) = evaluate(feature_model=feature_model,
        mcsr=mcsr,
        server=server,
        loader=test_loader,
        criterion=criterion,
        device=device,
        save_per_sample=True, )

    results = {"experiment": "centralized_trainable_server_ce",
        "dataset": "PathVQA",
        "task": "binary_yes_no",
        "splitfed": False,
        "feature_model_frozen": True,
        "mcsr_frozen": True,
        "server_trainable": True,
        "loss": "cross_entropy_only",
        "num_latents": int(num_latents),
        "z_full_shape": ["B", int(s4.NUM_VISUAL_TOKENS), int(visual_dim), ],
        "z_min_shape": ["B", int(num_latents), int(visual_dim), ],
        "nominal_token_count_reduction_percentage": float(100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS)),
        "initial_validation": initial_val,
        "best_epoch": int(best_epoch),
        "final_validation": final_val,
        "final_test": final_test,
        "history": history,
        "best_server_path": str(BEST_SERVER_PATH), }
    with open(RESULTS_PATH, "w", encoding="utf-8", ) as f:
        json.dump(results, f, indent=2, )
    with open(PER_SAMPLE_PATH, "w", encoding="utf-8", ) as f:
        json.dump(test_per_sample, f, indent=2, )

    print("\n" + "=" * 110)
    print("FINAL PATHVQA CENTRALIZED TRAINABLE-SERVER RESULTS")
    print("=" * 110)
    print(f"\nBest epoch                  : "
    f"{best_epoch}")
    print(f"Latent budget K             : "
    f"{num_latents}")
    print(f"Z_min shape                 : "
    f"[B, {num_latents}, {visual_dim}]")
    print(f"Nominal token reduction     : "
    f"{results['nominal_token_count_reduction_percentage']:.2f}%")
    print("\nValidation:")
    print(f"  Initial frozen-server acc : "
    f"{initial_val['accuracy']:.4f}")
    print(f"  Trained-server acc        : "
    f"{final_val['accuracy']:.4f}")
    print(f"  Trained-server loss       : "
    f"{final_val['loss']:.5f}")
    print("\nTest:")
    print(f"  Trained-server accuracy   : "
    f"{final_test['accuracy']:.4f}")
    print(f"  Trained-server loss       : "
    f"{final_test['loss']:.5f}")
    print(f"  True-class probability    : "
    f"{final_test['true_class_probability']:.4f}")
    print("\nBest server saved:")
    print(BEST_SERVER_PATH)
    print("\nResults saved:")
    print(RESULTS_PATH)
    print("\nTest per-sample results:")
    print(PER_SAMPLE_PATH)
    print("\nInterpretation:")
    print("  This experiment measures whether a server trained "
          "specifically on frozen Z_min can recover the utility "
          "lost by the original frozen full-Z server.")
    print("  If this approaches the Stage-4 Z_min-head accuracy, "
          "the centralized minimal-representation pipeline is working.")
    print("=" * 110 + "\n")

RUN_SEEDS = list(range(42, 52))
MULTISEED_OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_trainable_server_ce_pathvqa_10seeds")
MULTISEED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = MULTISEED_OUTPUT_DIR / "causalsplit_vqa_centralized_pathvqa_all_seed_results.json"
SUMMARY_JSON = MULTISEED_OUTPUT_DIR / "causalsplit_vqa_centralized_pathvqa_10seed_mean_std.json"
SUMMARY_CSV = MULTISEED_OUTPUT_DIR / "causalsplit_vqa_centralized_pathvqa_10seed_mean_std.csv"

def set_run_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))

def main_10seeds():
    global SEED, OUTPUT_DIR, BEST_SERVER_PATH, RESULTS_PATH, PER_SAMPLE_PATH
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA CENTRALIZED | PATHVQA | 10 SEEDS")
    print("=" * 110)
    print("Seeds:", RUN_SEEDS)
    print("Mean +/- sample standard deviation (ddof=1)")
    print("PathVQA Stage-6 settings are preserved:")
    print("  batch size              :", BATCH_SIZE)
    print("  epochs                  :", NUM_EPOCHS)
    print("  early stopping patience :", EARLY_STOPPING_PATIENCE)
    print("  learning rate           :", LEARNING_RATE)
    print("  weight decay            :", WEIGHT_DECAY)
    print("  server hidden dim       :", SERVER_HIDDEN_DIM)
    print("  dropout                 :", DROPOUT)
    print("  initialize from proxy   :", INITIALIZE_FROM_FULL_PROXY)
    all_runs = []
    for run_idx, run_seed in enumerate(RUN_SEEDS, start=1):
        print("\n" + "#" * 110)
        print(f"RUN {run_idx}/{len(RUN_SEEDS)} | SEED={run_seed}")
        print("#" * 110)
        SEED = int(run_seed)
        set_run_seed(SEED)
        OUTPUT_DIR = MULTISEED_OUTPUT_DIR / f"seed_{SEED}"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        BEST_SERVER_PATH = OUTPUT_DIR / "centralized_server_ce_pathvqa_best.pth"
        RESULTS_PATH = OUTPUT_DIR / "centralized_server_ce_pathvqa_results.json"
        PER_SAMPLE_PATH = OUTPUT_DIR / "centralized_server_ce_pathvqa_test_per_sample.json"
        run_single_seed()
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            result = json.load(f)
        row = {"seed": SEED, "best_epoch": int(result["best_epoch"]), "num_latents": int(result["num_latents"]),
            "validation_accuracy": float(result["final_validation"]["accuracy"]),
            "validation_loss": float(result["final_validation"]["loss"]),
            "test_accuracy": float(result["final_test"]["accuracy"]), "test_loss": float(result["final_test"]["loss"]),
            "test_true_class_probability": float(result["final_test"]["true_class_probability"]),
            "checkpoint_path": str(BEST_SERVER_PATH), "results_path": str(RESULTS_PATH),
            "per_sample_path": str(PER_SAMPLE_PATH), }
        all_runs.append(row)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8") as f:
            json.dump({"experiment": "CausalSplit-VQA Centralized", "dataset": "PathVQA", "task": "binary_yes_no",
                "completed_runs": len(all_runs), "target_num_runs": len(RUN_SEEDS), "seeds": RUN_SEEDS,
                "runs": all_runs, }, f, indent=2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    val_accs = [r["validation_accuracy"] for r in all_runs]
    test_accs = [r["test_accuracy"] for r in all_runs]
    val_losses = [r["validation_loss"] for r in all_runs]
    test_losses = [r["test_loss"] for r in all_runs]
    true_probs = [r["test_true_class_probability"] for r in all_runs]
    val_mean, val_std = mean_std(val_accs)
    test_mean, test_std = mean_std(test_accs)
    val_loss_mean, val_loss_std = mean_std(val_losses)
    test_loss_mean, test_loss_std = mean_std(test_losses)
    prob_mean, prob_std = mean_std(true_probs)
    summary = {"experiment": "CausalSplit-VQA Centralized", "dataset": "PathVQA", "task": "binary_yes_no",
        "num_runs": len(RUN_SEEDS), "seeds": RUN_SEEDS,
        "std_definition": "sample standard deviation across 10 seeds, ddof=1",
        "training_config": {"batch_size": BATCH_SIZE, "num_epochs": NUM_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE, "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "server_hidden_dim": SERVER_HIDDEN_DIM, "dropout": DROPOUT,
            "initialize_from_full_proxy": INITIALIZE_FROM_FULL_PROXY, "loss": "cross_entropy_only",
            "checkpoint_selection": "highest validation accuracy; lower validation loss tie-breaker", },
        "validation_accuracy": {"mean": val_mean, "std": val_std, "values": val_accs},
        "test_accuracy": {"mean": test_mean, "std": test_std, "values": test_accs},
        "validation_loss": {"mean": val_loss_mean, "std": val_loss_std, "values": val_losses},
        "test_loss": {"mean": test_loss_mean, "std": test_loss_std, "values": test_losses},
        "test_true_class_probability": {"mean": prob_mean, "std": prob_std, "values": true_probs}, "runs": all_runs, }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    import csv
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "best_epoch", "num_latents", "validation_accuracy", "test_accuracy", "validation_loss",
            "test_loss", "test_true_class_probability"])
        for r in all_runs:
            writer.writerow([r["seed"], r["best_epoch"], r["num_latents"], r["validation_accuracy"], r["test_accuracy"],
                r["validation_loss"], r["test_loss"], r["test_true_class_probability"]])
        writer.writerow([])
        writer.writerow(["MEAN", "", "", val_mean, test_mean, val_loss_mean, test_loss_mean, prob_mean])
        writer.writerow(["STD", "", "", val_std, test_std, val_loss_std, test_loss_std, prob_std])
    print("\n" + "=" * 110)
    print("FINAL CAUSALSPLIT-VQA CENTRALIZED | PATHVQA | 10 SEEDS")
    print("=" * 110)
    print(f"Validation Accuracy : {100.0 * val_mean:.2f} +/- {100.0 * val_std:.2f}%")
    print(f"Test Accuracy       : {100.0 * test_mean:.2f} +/- {100.0 * test_std:.2f}%")
    print(f"Validation Loss     : {val_loss_mean:.5f} +/- {val_loss_std:.5f}")
    print(f"Test Loss           : {test_loss_mean:.5f} +/- {test_loss_std:.5f}")
    print("\nPer-seed results:")
    for r in all_runs:
        print(f"  Seed {r['seed']} | best epoch={r['best_epoch']} | "
        f"val={100.0 * r['validation_accuracy']:.2f}% | "
        f"test={100.0 * r['test_accuracy']:.2f}%")
    print("\nPaper-ready values:")
    print(f"  Val. Acc.  = {100.0 * val_mean:.2f} +/- {100.0 * val_std:.2f}")
    print(f"  Test Acc.  = {100.0 * test_mean:.2f} +/- {100.0 * test_std:.2f}")
    print("\nSaved:")
    print(" ", ALL_RUNS_JSON)
    print(" ", SUMMARY_JSON)
    print(" ", SUMMARY_CSV)
    print("=" * 110 + "\n")

if __name__ == "__main__":
    main_10seeds()
