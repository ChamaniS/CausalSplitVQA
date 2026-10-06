# ============================================================
# 6_train_centralized_server_ce_kd_vqarad.py
#
# CausalSplit-VQA
# VQA-RAD CENTRALIZED PIPELINE - TRAINABLE SERVER VQA
#
# Version 3:
#   - NO SplitFed
#   - Frozen local encoders
#   - Frozen latent MCSR
#   - Frozen full-Z teacher VQA
#   - Train ONLY the server VQA on Z_min
#   - Loss = Cross-Entropy + Knowledge Distillation
#
# ------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------
#
#   Image x ----------------> Frozen ViT --------> Z_full [B,196,384]
#   Question q -------------> Frozen BERT -------> q_emb  [B,768]
#
#   Z_full + q_emb ---------> Frozen MCSR -------> Z_min   [B,K,384]
#
#   Teacher:
#       Z_full + q_emb -----> Frozen full-Z VQA ---> teacher logits
#
#   Student/server:
#       Z_min + q_emb ------> Trainable server VQA -> student logits
#
# ------------------------------------------------------------
# Loss
# ------------------------------------------------------------
#
#   L_server = L_CE + lambda_KD * L_KD
#
#   L_CE = CrossEntropy(student_logits, y)
#
#   L_KD = T^2 * KL(
#       softmax(teacher_logits / T)
#       ||
#       softmax(student_logits / T)
#   )
#
# Teacher, MCSR, ViT, DistilBERT and grounder remain frozen.
# Only the student/server VQA is updated.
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

#OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_server_ce_kd_vqarad")
#OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
#BEST_SERVER_PATH = (OUTPUT_DIR / "centralized_server_ce_kd_best_vqarad.pth")
#RESULTS_PATH = (OUTPUT_DIR / "centralized_server_ce_kd_results_vqarad.json")
#PER_SAMPLE_PATH = (OUTPUT_DIR / "centralized_server_ce_kd_test_per_sample_vqarad.json")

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
LAMBDA_KD = 0.5
KD_TEMPERATURE = 2.0
INITIALIZE_FROM_FULL_PROXY = True
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_torch_load(path, device):
    return torch.load(str(path), map_location=device, )

def build_dataset_and_loader(s4, split, shuffle, ):
    """
    Build a loader from the EXACT fixed VQA-RAD split
    created by Stage 1.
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
    return dataset, loader

# ============================================================
# SERVER VQA MODEL
# ============================================================
class CentralizedMinimalServerVQA(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=192, num_classes=2, dropout=0.10, ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes, ), )
    def forward(self, z_tokens, question_embedding, ):
        v = self.visual_norm(self.visual_projection(z_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(dim=-1)
        scores = (scores / (self.hidden_dim ** 0.5))
        attention = F.softmax(scores, dim=1, )
        pooled_visual = (attention.unsqueeze(-1) * v).sum(dim=1)
        interaction = (pooled_visual * q)
        fused = torch.cat([pooled_visual, q, interaction, ], dim=-1, )
        return self.classifier(fused)
# ============================================================
# KNOWLEDGE DISTILLATION LOSS
# ============================================================
def knowledge_distillation_loss(teacher_logits, student_logits, temperature, ):
    """
    KL(
        softmax(teacher/T)
        ||
        softmax(student/T)
    ) * T^2
    """
    T = float(temperature)
    teacher_prob = F.softmax(teacher_logits.detach() / T, dim=-1, )
    student_log_prob = F.log_softmax(student_logits / T, dim=-1, )
    kd = F.kl_div(student_log_prob, teacher_prob, reduction="batchmean", )
    return kd * (T ** 2)

@torch.no_grad()
def extract_full_and_minimal(feature_model, mcsr, images, questions, ):
    (z_full, q, grounding,) = feature_model.extract(images, questions, )
    (z_min, latent_attention,) = mcsr(z_full, q, )
    return (z_full, q, z_min,)

def train_one_epoch(feature_model, mcsr, teacher, server, loader, optimizer, ce_criterion, device, ):
    feature_model.eval()
    mcsr.eval()
    teacher.eval()
    server.train()
    total_loss = 0.0
    total_ce = 0.0
    total_kd = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        with torch.no_grad():
            (z_full, q, z_min,) = extract_full_and_minimal(feature_model, mcsr, images, questions, )
            teacher_logits = teacher(z_full, q, )
        student_logits = server(z_min, q, )
        loss_ce = ce_criterion(student_logits, labels, )
        loss_kd = knowledge_distillation_loss(teacher_logits=teacher_logits,
            student_logits=student_logits,
            temperature=KD_TEMPERATURE, )
        loss = (loss_ce + LAMBDA_KD * loss_kd)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(server.parameters(), max_norm=5.0, )
        optimizer.step()
        pred = student_logits.argmax(dim=-1)
        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_ce += float(loss_ce.item()) * batch_size
        total_kd += float(loss_kd.item()) * batch_size
        total_correct += int((pred == labels).sum().item())
        total_samples += batch_size
    return {"loss": total_loss / total_samples,
        "ce_loss": total_ce / total_samples,
        "kd_loss": total_kd / total_samples,
        "accuracy": total_correct / total_samples, }

@torch.no_grad()
def evaluate(feature_model, mcsr, teacher, server, loader, ce_criterion, device, save_per_sample=False, ):
    feature_model.eval()
    mcsr.eval()
    teacher.eval()
    server.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_kd = 0.0
    total_correct = 0
    total_samples = 0
    teacher_correct = 0
    agreement_with_teacher = 0
    true_prob_sum = 0.0
    per_sample = []
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        image_names = batch["img_name"]
        dataset_indices = batch["dataset_index"]
        (z_full, q, z_min,) = extract_full_and_minimal(feature_model, mcsr, images, questions, )
        teacher_logits = teacher(z_full, q, )
        student_logits = server(z_min, q, )
        loss_ce = ce_criterion(student_logits, labels, )
        loss_kd = knowledge_distillation_loss(teacher_logits=teacher_logits,
            student_logits=student_logits,
            temperature=KD_TEMPERATURE, )
        loss = (loss_ce + LAMBDA_KD * loss_kd)
        student_probs = F.softmax(student_logits, dim=-1, )
        student_pred = student_logits.argmax(dim=-1)
        teacher_pred = teacher_logits.argmax(dim=-1)
        batch_size = labels.size(0)
        rows = torch.arange(batch_size, device=device, )
        true_prob = student_probs[rows, labels,]
        total_loss += float(loss.item()) * batch_size
        total_ce += float(loss_ce.item()) * batch_size
        total_kd += float(loss_kd.item()) * batch_size
        total_correct += int((student_pred == labels).sum().item())
        teacher_correct += int((teacher_pred == labels).sum().item())
        agreement_with_teacher += int((student_pred == teacher_pred).sum().item())
        true_prob_sum += float(true_prob.sum().item())
        total_samples += batch_size
        if save_per_sample:
            for b in range(batch_size):
                per_sample.append({"dataset_index": int(dataset_indices[b]),
                    "img_name": str(image_names[b]),
                    "question": str(questions[b]),
                    "true_label": int(labels[b].item()),
                    "teacher_prediction": int(teacher_pred[b].item()),
                    "student_prediction": int(student_pred[b].item()),
                    "student_correct": bool(student_pred[b].item() == labels[b].item()),
                    "student_agrees_teacher": bool(student_pred[b].item() == teacher_pred[b].item()),
                    "student_true_class_probability": float(true_prob[b].item()), })
        if ((batch_idx + 1) % 25 == 0):
            print(f"  evaluated "
            f"{min(total_samples, len(loader.dataset))}"
            f"/{len(loader.dataset)}")
    return ({"loss": total_loss / total_samples,
                "ce_loss": total_ce / total_samples,
                "kd_loss": total_kd / total_samples,
                "student_accuracy": total_correct / total_samples,
                "teacher_accuracy": teacher_correct / total_samples,
                "student_teacher_agreement": agreement_with_teacher / total_samples,
                "student_true_class_probability": true_prob_sum / total_samples, }, per_sample,)

def main():
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA - VQA-RAD CENTRALIZED SERVER TRAINING")
    print("FROZEN MCSR + TRAINABLE SERVER VQA | CE + KD")
    print("=" * 110)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("Stage-4 latent script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )
    print("\nLoss:")
    print("  L_server = L_CE + lambda_KD * L_KD")
    print(f"  lambda_KD  = {LAMBDA_KD}")
    print(f"  temperature T = {KD_TEMPERATURE}")
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find latent MCSR training script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError("\nCould not find latent MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")
    s4 = load_python_module("causalsplit_stage4_latent", STAGE4_SCRIPT, )
    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("Checkpoint is not the NEW latent-MCSR model.")
    checkpoint_dataset = checkpoint.get("dataset", None, )
    if (checkpoint_dataset is not None and str(checkpoint_dataset).strip().lower() not in {"vqa-rad", "vqarad"}):
        raise RuntimeError(f"Expected a VQA-RAD MCSR checkpoint, "
        f"but checkpoint dataset is: {checkpoint_dataset}")
    num_latents = int(checkpoint["num_latents"])

    if num_latents != 4:
        raise RuntimeError(f"Expected K=4 checkpoint, but loaded K={num_latents}")

    config = checkpoint.get("model_config", {}, )
    visual_dim_ckpt = int(config.get("visual_dim", 384, ))
    question_dim_ckpt = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(config.get("dropout", DROPOUT, ))
    print("\nSelected latent budget K:", num_latents, )
    print("\nLoading VQA-RAD fixed single-split datasets...")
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
        f"{visual_dim} vs {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: "
        f"{question_dim} vs {question_dim_ckpt}")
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
    print("\nLoading frozen full-Z teacher VQA...")
    teacher = (s4.QuestionConditionedProxy(visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES, ).to(device))
    s4.load_proxy_checkpoint(teacher, s4.PROXY_CHECKPOINT, device, )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print("\nBuilding trainable Z_min server/student...")
    server = (CentralizedMinimalServerVQA(visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES,
        dropout=dropout, ).to(device))
    if INITIALIZE_FROM_FULL_PROXY:
        print("Initializing VQA-RAD student from full-Z teacher weights...")
        server.load_state_dict(teacher.state_dict(), strict=True, )
    else:
        print("Student initialized randomly.")
    feature_trainable = sum(p.numel() for p in feature_model.parameters() if p.requires_grad)
    mcsr_trainable = sum(p.numel() for p in mcsr.parameters() if p.requires_grad)
    teacher_trainable = sum(p.numel() for p in teacher.parameters() if p.requires_grad)
    server_trainable = sum(p.numel() for p in server.parameters() if p.requires_grad)
    print("\nTrainable parameter check:")
    print("  Feature model:", feature_trainable, )
    print("  MCSR         :", mcsr_trainable, )
    print("  Teacher      :", teacher_trainable, )
    print("  Server       :", server_trainable, )
    if feature_trainable != 0:
        raise RuntimeError("Feature model must be frozen.")
    if mcsr_trainable != 0:
        raise RuntimeError("MCSR must be frozen.")
    if teacher_trainable != 0:
        raise RuntimeError("Teacher must be frozen.")
    if server_trainable == 0:
        raise RuntimeError("Server must be trainable.")
    ce_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(server.parameters(), lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, )
    print("\nEvaluating student before CE+KD adaptation...")
    (initial_val, _,) = evaluate(feature_model=feature_model,
        mcsr=mcsr,
        teacher=teacher,
        server=server,
        loader=val_loader,
        ce_criterion=ce_criterion,
        device=device, )
    print(f"Initial student validation accuracy : "
    f"{initial_val['student_accuracy']:.4f}")
    print(f"Teacher validation accuracy         : "
    f"{initial_val['teacher_accuracy']:.4f}")
    print("\n" + "=" * 110)
    print("TRAINING SERVER ON FROZEN Z_min")
    print("LOSS = CE + lambda_KD * KD")
    print("=" * 110)
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = train_one_epoch(feature_model=feature_model,
            mcsr=mcsr,
            teacher=teacher,
            server=server,
            loader=train_loader,
            optimizer=optimizer,
            ce_criterion=ce_criterion,
            device=device, )
        (val_metrics, _,) = evaluate(feature_model=feature_model,
            mcsr=mcsr,
            teacher=teacher,
            server=server,
            loader=val_loader,
            ce_criterion=ce_criterion,
            device=device, )
        history.append({"epoch": int(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_ce": float(train_metrics["ce_loss"]),
            "train_kd": float(train_metrics["kd_loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_loss": float(val_metrics["loss"]),
            "val_ce": float(val_metrics["ce_loss"]),
            "val_kd": float(val_metrics["kd_loss"]),
            "val_student_accuracy": float(val_metrics["student_accuracy"]),
            "val_teacher_accuracy": float(val_metrics["teacher_accuracy"]),
            "val_student_teacher_agreement": float(val_metrics["student_teacher_agreement"]), })
        print(f"\nEpoch {epoch:03d}/{NUM_EPOCHS}")
        print(f"  Train total loss : "f"{train_metrics['loss']:.5f}")
        print(f"  Train CE         : "f"{train_metrics['ce_loss']:.5f}")
        print(f"  Train KD         : "f"{train_metrics['kd_loss']:.5f}")
        print(f"  Train acc        : "f"{train_metrics['accuracy']:.4f}")
        print(f"  Val total loss   : "f"{val_metrics['loss']:.5f}")
        print(f"  Val CE           : "f"{val_metrics['ce_loss']:.5f}")
        print(f"  Val KD           : "f"{val_metrics['kd_loss']:.5f}")
        print(f"  Val student acc  : "f"{val_metrics['student_accuracy']:.4f}")
        print(f"  Val teacher acc  : "f"{val_metrics['teacher_accuracy']:.4f}")
        print(f"  Student/teacher agreement: "f"{val_metrics['student_teacher_agreement']:.4f}")
        improved = False
        if (val_metrics["student_accuracy"] > best_val_accuracy + 1e-8):
            improved = True
        elif (abs(val_metrics["student_accuracy"] - best_val_accuracy) <= 1e-8 and val_metrics["loss"] < best_val_loss):
            improved = True
        if improved:
            best_val_accuracy = float(val_metrics["student_accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"architecture": "centralized_minimal_server_ce_kd",
                "dataset": "VQA-RAD",
                "split_protocol": "fixed_image_disjoint_seed42",
                "split_file": str(getattr(s4, "SPLIT_INFO_PATH", "", )),
                "mcsr_checkpoint": str(MCSR_CHECKPOINT),
                "num_latents": int(num_latents),
                "best_epoch": int(best_epoch),
                "server_state_dict": server.state_dict(),
                "server_config": {"visual_dim": int(visual_dim),
                    "question_dim": int(question_dim),
                    "hidden_dim": int(SERVER_HIDDEN_DIM),
                    "num_classes": int(s4.NUM_CLASSES),
                    "dropout": float(dropout), },
                "training_config": {"loss": "cross_entropy_plus_kd",
                    "lambda_kd": float(LAMBDA_KD),
                    "temperature": float(KD_TEMPERATURE),
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "initialized_from_full_proxy": bool(INITIALIZE_FROM_FULL_PROXY), },
                "best_validation": val_metrics, }, str(BEST_SERVER_PATH), )
            print("  >>> Saved new best CE+KD server")
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print(f"No validation improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break

    print("\nLoading best CE+KD server checkpoint...")
    best_checkpoint = safe_torch_load(BEST_SERVER_PATH, device, )
    server.load_state_dict(best_checkpoint["server_state_dict"], strict=True, )
    server.eval()

    (final_val, _,) = evaluate(feature_model=feature_model,
        mcsr=mcsr,
        teacher=teacher,
        server=server,
        loader=val_loader,
        ce_criterion=ce_criterion,
        device=device, )

    print("\nEvaluating best CE+KD server on test set...")
    (final_test, test_per_sample,) = evaluate(feature_model=feature_model,
        mcsr=mcsr,
        teacher=teacher,
        server=server,
        loader=test_loader,
        ce_criterion=ce_criterion,
        device=device,
        save_per_sample=True, )

    results = {"experiment": "centralized_trainable_server_ce_kd",
        "dataset": "VQA-RAD",
        "split_protocol": "fixed_image_disjoint_seed42",
        "split_file": str(getattr(s4, "SPLIT_INFO_PATH", "", )),
        "stage4_script": str(STAGE4_SCRIPT),
        "mcsr_checkpoint": str(MCSR_CHECKPOINT),
        "splitfed": False,
        "feature_model_frozen": True,
        "mcsr_frozen": True,
        "teacher_frozen": True,
        "server_trainable": True,
        "loss": "cross_entropy_plus_kd",
        "lambda_kd": float(LAMBDA_KD),
        "temperature": float(KD_TEMPERATURE),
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
    print("FINAL VQA-RAD CENTRALIZED CE+KD SERVER RESULTS")
    print("=" * 110)
    print(f"\nBest epoch                     : "f"{best_epoch}")
    print(f"Latent budget K                : "f"{num_latents}")
    print(f"Z_min shape                    : "f"[B, {num_latents}, {visual_dim}]")
    print(f"Nominal token reduction        : "f"{results['nominal_token_count_reduction_percentage']:.2f}%")
    print(f"lambda_KD                      : "f"{LAMBDA_KD}")
    print(f"KD temperature                 : "f"{KD_TEMPERATURE}")
    print("\nValidation:")
    print(f"  Initial student accuracy     : "f"{initial_val['student_accuracy']:.4f}")
    print(f"  Final student accuracy       : "f"{final_val['student_accuracy']:.4f}")
    print(f"  Teacher accuracy             : "f"{final_val['teacher_accuracy']:.4f}")
    print(f"  Student/teacher agreement    : "f"{final_val['student_teacher_agreement']:.4f}")
    print(f"  CE loss                      : "f"{final_val['ce_loss']:.5f}")
    print(f"  KD loss                      : "f"{final_val['kd_loss']:.5f}")
    print("\nTest:")
    print(f"  Student accuracy             : "f"{final_test['student_accuracy']:.4f}")
    print(f"  Teacher accuracy             : "f"{final_test['teacher_accuracy']:.4f}")
    print(f"  Student/teacher agreement    : "f"{final_test['student_teacher_agreement']:.4f}")
    print(f"  True-class probability       : "f"{final_test['student_true_class_probability']:.4f}")
    print("\nBest server saved:")
    print(BEST_SERVER_PATH)
    print("\nResults saved:")
    print(RESULTS_PATH)
    print("\nTest per-sample results:")
    print(PER_SAMPLE_PATH)
    print("=" * 110 + "\n")

if __name__ == "__main__":
    main()
