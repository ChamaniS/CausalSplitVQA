# ============================================================
# 1_train_centralized_server_ce_pathvqa.py
#
# CausalSplit-VQA / GroundedCF - PathVQA
# CENTRALIZED PIPELINE - TRAINABLE SERVER VQA ON Z_min
#
# Frozen:
#   - ViT visual encoder
#   - DistilBERT question encoder
#   - PathVQA grounding module
#   - latent MCSR
#
# Trainable:
#   - server VQA model only
#
# Loss:
#   - CrossEntropy only
#
# PathVQA task:
#   - binary Yes/No subset
#   - NO -> 0
#   - YES -> 1
#
# Pipeline:
#   image -> frozen ViT -> Z_full [B,196,384]
#   question -> frozen DistilBERT -> q [B,768]
#   Z_full + q -> frozen MCSR -> Z_min [B,K,384]
#   Z_min + q -> trainable server VQA -> logits [B,2]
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
                            PROJECT_ROOT / "4_train_minimal_representation.py", ]
STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]

MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth",
                              SCRIPT_DIR / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break
if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]
OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_trainable_server_ce_pathvqa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_SERVER_PATH = (OUTPUT_DIR / "centralized_server_ce_pathvqa_best.pth")
RESULTS_PATH = (OUTPUT_DIR / "centralized_server_ce_pathvqa_results.json")
PER_SAMPLE_PATH = (OUTPUT_DIR / "centralized_server_ce_pathvqa_test_per_sample.json")

SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
# Match the PathVQA Stage-4 training scale.
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
# IMPORTANT:
# The PathVQA full-Z proxy used by Stage 4 has hidden_dim=256.
# Keep this at 256 if INITIALIZE_FROM_FULL_PROXY=True because
# strict state-dict loading requires the architectures to match.
SERVER_HIDDEN_DIM = 256
DROPOUT = 0.10
INITIALIZE_FROM_FULL_PROXY = True

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(SEED)

def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def safe_torch_load(path, device):
    return torch.load(str(path), map_location=device, )
def build_dataset_and_loader(s4, dataset_dict, split, shuffle, ):
    """
    Build the binary Yes/No PathVQA subset using the SAME dataset,
    transform, indexed wrapper, and collate function as PathVQA Stage 4.
    """
    base = s4.PathVQADataset(dataset_dict=dataset_dict, split=split, transform=s4.IMAGE_TRANSFORM, )
    dataset = s4.IndexedDataset(base)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, pin_memory=torch.cuda.is_available(), )
    return dataset, loader
# ============================================================
# SERVER VQA MODEL
#
# Same parameterization as the PathVQA question-conditioned proxy,
# but trained specifically on frozen Z_min.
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
        # z_min: [B,K,D]
        v = self.visual_norm(self.visual_projection(z_min))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(dim=-1)
        scores = (scores / (self.hidden_dim ** 0.5))
        attention = F.softmax(scores, dim=1, )
        pooled_visual = (attention.unsqueeze(-1) * v).sum(dim=1)
        interaction = (pooled_visual * q)
        fused = torch.cat([pooled_visual, q, interaction, ], dim=-1, )
        return self.classifier(fused)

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
        images = batch["image"].to(device, non_blocking=True, )
        labels = (batch["label"].long().view(-1).to(device, non_blocking=True, ))
        questions = batch["question"]
        with torch.no_grad():
            (z_full, q, z_min,) = extract_zmin(feature_model, mcsr, images, questions, )
        logits = server(z_min, q, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(server.parameters(), max_norm=5.0, )
        optimizer.step()
        pred = logits.argmax(dim=-1)
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((pred == labels).sum().item())
        total_samples += batch_size
    if total_samples == 0:
        raise RuntimeError("Training loader produced zero samples.")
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
        images = batch["image"].to(device, non_blocking=True, )
        labels = (batch["label"].long().view(-1).to(device, non_blocking=True, ))
        questions = batch["question"]
        image_ids = batch["image_id"]
        source_indices = batch["source_index"]
        dataset_indices = batch["dataset_index"]
        (z_full, q, z_min,) = extract_zmin(feature_model, mcsr, images, questions, )
        logits = server(z_min, q, )
        loss = criterion(logits, labels, )
        probs = F.softmax(logits, dim=-1, )
        pred = logits.argmax(dim=-1)
        batch_size = labels.size(0)
        rows = torch.arange(batch_size, device=device, )
        true_prob = probs[rows, labels,]
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((pred == labels).sum().item())
        true_prob_sum += float(true_prob.sum().item())
        total_samples += batch_size
        if save_per_sample:
            for b in range(batch_size):
                true_label = int(labels[b].item())
                pred_label = int(pred[b].item())
                per_sample.append({"dataset_index": int(
                    dataset_indices[b].item() if torch.is_tensor(dataset_indices[b]) else dataset_indices[b]),
                    "source_index": int(
                        source_indices[b].item() if torch.is_tensor(source_indices[b]) else source_indices[b]),
                    "image_id": str(image_ids[b]),
                    "question": str(questions[b]),
                    "true_label": true_label,
                    "true_answer": ("yes" if true_label == 1 else "no"),
                    "prediction": pred_label,
                    "predicted_answer": ("yes" if pred_label == 1 else "no"),
                    "correct": bool(pred_label == true_label),
                    "true_class_probability": float(true_prob[b].item()),
                    "prob_no": float(probs[b, 0].item()),
                    "prob_yes": float(probs[b, 1].item()), })
        if ((batch_idx + 1) % 100 == 0):
            print(f"  evaluated "
            f"{min(total_samples, len(loader.dataset))}"
            f"/{len(loader.dataset)}")
    if total_samples == 0:
        raise RuntimeError("Evaluation loader produced zero samples.")
    return ({"loss": total_loss / total_samples,
                "accuracy": total_correct / total_samples,
                "true_class_probability": true_prob_sum / total_samples, }, per_sample,)

def main():
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA - PATHVQA - CENTRALIZED SERVER TRAINING")
    print("FROZEN LATENT MCSR + TRAINABLE SERVER VQA | CROSS-ENTROPY ONLY")
    print("=" * 110)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("PathVQA Stage-4 script:", STAGE4_SCRIPT, )
    print("PathVQA MCSR checkpoint:", MCSR_CHECKPOINT, )
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("\nCould not find PathVQA Stage-4 script:\n"
        f"{STAGE4_SCRIPT}")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError("\nCould not find PathVQA MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")

    s4 = load_python_module("causalsplit_stage4_pathvqa", STAGE4_SCRIPT, )
    if not s4.PATHVQA_ROOT.exists():
        raise FileNotFoundError("\nPathVQA dataset root not found:\n"
        f"{s4.PATHVQA_ROOT}")

    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if not isinstance(checkpoint, dict, ):
        raise RuntimeError("Unexpected MCSR checkpoint format.")
    if checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("\nThe checkpoint is not the latent-MCSR model.")
    if "learner_state_dict" not in checkpoint:
        raise RuntimeError("MCSR checkpoint is missing learner_state_dict.")
    num_latents = int(checkpoint["num_latents"])
    config = checkpoint.get("model_config", {}, )
    visual_dim_ckpt = int(config.get("visual_dim", 384, ))
    question_dim_ckpt = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    mcsr_dropout = float(config.get("dropout", getattr(s4, "DROPOUT", DROPOUT, ), ))
    print("\nSelected PathVQA latent budget K:", num_latents, )
    print("MCSR checkpoint visual dim:", visual_dim_ckpt, )
    print("MCSR checkpoint question dim:", question_dim_ckpt, )

    print("\nLoading PathVQA DatasetDict...")
    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))
    required_splits = ("train", "validation", "test",)
    missing = [split for split in required_splits if split not in dataset_dict]
    if missing:
        raise KeyError(f"Missing PathVQA split(s): {missing}\n"
        f"Available splits: {list(dataset_dict.keys())}")
    print("Available splits:", list(dataset_dict.keys()), )
    train_dataset, train_loader = (build_dataset_and_loader(s4, dataset_dict, "train", shuffle=True, ))
    val_dataset, val_loader = (build_dataset_and_loader(s4, dataset_dict, "validation", shuffle=False, ))
    test_dataset, test_loader = (build_dataset_and_loader(s4, dataset_dict, "test", shuffle=False, ))
    print("\nBinary Yes/No PathVQA samples:")
    print("Train      :", len(train_dataset), )
    print("Validation :", len(val_dataset), )
    print("Test       :", len(test_dataset), )

    print("\nLoading frozen ViT + "
          "DistilBERT + PathVQA grounder...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    print("Visual dimension   :", visual_dim, )
    print("Question dimension :", question_dim, )
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: "
        f"{visual_dim} vs checkpoint {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: "
        f"{question_dim} vs checkpoint {question_dim_ckpt}")

    print("\nLoading frozen PathVQA latent MCSR...")
    mcsr = (
        s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=num_latents,
            num_heads=num_heads, dropout=mcsr_dropout, ).to(device))
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    print("\nBuilding trainable PathVQA Z_min server...")
    server = (
        CentralizedMinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=s4.NUM_CLASSES, dropout=DROPOUT, ).to(device))
    # --------------------------------------------------------
    # Initialize from the PathVQA full-Z proxy.
    # This gives the server the SAME starting mapping that was
    # previously trained on Z_full. The server itself remains
    # fully trainable and adapts to Z_min.
    # --------------------------------------------------------
    if INITIALIZE_FROM_FULL_PROXY:
        print("Initializing server from "
              "PathVQA full-Z proxy weights...")
        proxy_hidden_dim = int(getattr(s4, "PROXY_HIDDEN_DIM", 256, ))
        if proxy_hidden_dim != SERVER_HIDDEN_DIM:
            raise RuntimeError("SERVER_HIDDEN_DIM must match "
                               "PathVQA PROXY_HIDDEN_DIM for strict "
                               "proxy initialization.\n"
            f"SERVER_HIDDEN_DIM={SERVER_HIDDEN_DIM}, "
            f"PROXY_HIDDEN_DIM={proxy_hidden_dim}")
        initial_proxy = (
            s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=proxy_hidden_dim,
                num_classes=s4.NUM_CLASSES, ).to(device))
        s4.load_proxy_checkpoint(initial_proxy, s4.PROXY_CHECKPOINT, device, )
        # The parameter names/shapes intentionally match.
        server.load_state_dict(initial_proxy.state_dict(), strict=True, )
        del initial_proxy
    else:
        print("Server initialized randomly.")

    feature_trainable = sum(p.numel() for p in feature_model.parameters() if p.requires_grad)
    mcsr_trainable = sum(p.numel() for p in mcsr.parameters() if p.requires_grad)
    server_trainable = sum(p.numel() for p in server.parameters() if p.requires_grad)
    print("\nTrainable parameter check:")
    print("  Feature model trainable:", feature_trainable, )
    print("  MCSR trainable         :", mcsr_trainable, )
    print("  Server trainable       :", server_trainable, )
    if feature_trainable != 0:
        raise RuntimeError("Feature model must remain frozen.")
    if mcsr_trainable != 0:
        raise RuntimeError("MCSR must remain frozen.")
    if server_trainable == 0:
        raise RuntimeError("Server should be trainable.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )

    print("\nEvaluating server before Z_min adaptation...")
    (initial_val, _,) = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=val_loader,
        criterion=criterion, device=device, )
    print(f"Initial validation accuracy: "
    f"{initial_val['accuracy']:.4f}")
    print(f"Initial validation loss    : "
    f"{initial_val['loss']:.5f}")

    print("\n" + "=" * 110)
    print("TRAINING PATHVQA SERVER ON FROZEN Z_min")
    print("LOSS = CROSS-ENTROPY ONLY")
    print("=" * 110)
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = train_one_epoch(feature_model=feature_model, mcsr=mcsr, server=server, loader=train_loader,
            optimizer=optimizer, criterion=criterion, device=device, )
        (val_metrics, _,) = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=val_loader,
            criterion=criterion, device=device, )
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
        improved_accuracy = (val_metrics["accuracy"] > best_val_accuracy + 1e-8)
        tied_better_loss = (
                abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-8 and val_metrics["loss"] < best_val_loss)
        if (improved_accuracy or tied_better_loss):
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"architecture": "centralized_minimal_server_ce",
                "dataset": "PathVQA",
                "task": "binary_yes_no",
                "label_mapping": {"no": 0, "yes": 1, },
                "seed": int(SEED),
                "num_latents": int(num_latents),
                "best_epoch": int(best_epoch),
                "server_state_dict": server.state_dict(),
                "server_config": {"visual_dim": int(visual_dim),
                    "question_dim": int(question_dim),
                    "hidden_dim": int(SERVER_HIDDEN_DIM),
                    "num_classes": int(s4.NUM_CLASSES),
                    "dropout": float(DROPOUT), },
                "training_config": {"loss": "cross_entropy_only",
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "initialized_from_full_proxy": bool(INITIALIZE_FROM_FULL_PROXY),
                    "batch_size": int(BATCH_SIZE),
                    "max_epochs": int(NUM_EPOCHS),
                    "early_stopping_patience": int(EARLY_STOPPING_PATIENCE), },
                "mcsr_checkpoint": str(MCSR_CHECKPOINT),
                "proxy_checkpoint": str(s4.PROXY_CHECKPOINT),
                "grounding_checkpoint": str(s4.GROUNDING_CHECKPOINT),
                "best_validation": val_metrics, }, str(BEST_SERVER_PATH), )
            print("  >>> Saved new best "
                  "PathVQA server")
        else:
            epochs_without_improvement += 1
        print("  Early-stop counter: "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print(f"No validation improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break

    if not BEST_SERVER_PATH.exists():
        raise RuntimeError("Best server checkpoint was not created.")
    print("\nLoading best PathVQA server checkpoint...")
    best_checkpoint = safe_torch_load(BEST_SERVER_PATH, device, )
    server.load_state_dict(best_checkpoint["server_state_dict"], strict=True, )
    server.eval()

    (final_val, _,) = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=val_loader,
        criterion=criterion, device=device, )

    print("\nEvaluating best server on "
          "PathVQA test set...")
    (final_test, test_per_sample,) = evaluate(feature_model=feature_model, mcsr=mcsr, server=server, loader=test_loader,
        criterion=criterion, device=device, save_per_sample=True, )

    num_visual_tokens = int(s4.NUM_VISUAL_TOKENS)
    token_reduction_pct = float(100.0 * (1.0 - num_latents / num_visual_tokens))
    # Float32 payload for visual representation only.
    full_z_bytes = int(num_visual_tokens * visual_dim * 4)
    z_min_bytes = int(num_latents * visual_dim * 4)
    payload_reduction_pct = float(100.0 * (1.0 - z_min_bytes / full_z_bytes))

    results = {"experiment": "centralized_trainable_server_ce",
        "dataset": "PathVQA",
        "task": "binary_yes_no",
        "label_mapping": {"no": 0, "yes": 1, },
        "seed": int(SEED),
        "splitfed": False,
        "feature_model_frozen": True,
        "mcsr_frozen": True,
        "server_trainable": True,
        "loss": "cross_entropy_only",
        "num_latents": int(num_latents),
        "z_full_shape": ["B", int(s4.NUM_VISUAL_TOKENS), int(visual_dim), ],
        "z_min_shape": ["B", int(num_latents), int(visual_dim), ],
        "nominal_token_count_reduction_percentage": token_reduction_pct,
        "communication": {"dtype": "float32",
            "full_z_visual_bytes_per_sample": full_z_bytes,
            "z_min_visual_bytes_per_sample": z_min_bytes,
            "full_z_visual_kib_per_sample": float(full_z_bytes / 1024.0),
            "z_min_visual_kib_per_sample": float(z_min_bytes / 1024.0),
            "visual_payload_reduction_percentage": payload_reduction_pct, },
        "initial_validation": initial_val,
        "best_epoch": int(best_epoch),
        "final_validation": final_val,
        "final_test": final_test,
        "history": history,
        "best_server_path": str(BEST_SERVER_PATH),
        "mcsr_checkpoint": str(MCSR_CHECKPOINT),
        "pathvqa_root": str(s4.PATHVQA_ROOT), }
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
    print(f"Z_full shape                : "
    f"[B, {s4.NUM_VISUAL_TOKENS}, {visual_dim}]")
    print(f"Z_min shape                 : "
    f"[B, {num_latents}, {visual_dim}]")
    print(f"Nominal token reduction     : "
    f"{token_reduction_pct:.2f}%")
    print(f"Visual payload reduction    : "
    f"{payload_reduction_pct:.2f}%")
    print("\nValidation:")
    print(f"  Initial proxy-on-Zmin acc : "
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
    print("  This experiment tests whether a "
          "PathVQA server trained specifically on frozen Z_min "
          "recovers utility lost when the original full-Z proxy "
          "is applied directly to the compressed representation.")
    print("  The ViT, DistilBERT, PathVQA grounder, and latent "
          "MCSR remain frozen; only the server VQA parameters "
          "receive gradients.")
    print("=" * 110 + "\n")

if __name__ == "__main__":
    main()
