import sys
import math
import random
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import json
from collections import Counter
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = (VQARAD_ROOT / "VQA_RAD Image Folder")
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]

SPLIT_INFO_PATH = (PROJECT_ROOT / "vqarad_single_split_seed42.json")

BASELINE_MODEL_PATH = (PROJECT_ROOT / "vqarad_baseline_best_single_split.pth")
# Preserve the filename expected by later stages.
PROXY_MODEL_PATH = (PROJECT_ROOT / "proxy_attention_best.pth")
PROXY_META_PATH = (PROJECT_ROOT / "proxy_attention_best_meta.pth")

BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
TEMPERATURE = 2.0
HIDDEN_DIM = 192
LAMBDA_KD = 0.70
LAMBDA_CE = 0.30
VAL_AGREEMENT_WEIGHT = 0.70
VAL_ACCURACY_WEIGHT = 0.30
EARLY_STOPPING_PATIENCE = 25
LR_PATIENCE = 3
LR_FACTOR = 0.5
SEED = 42
NUM_WORKERS = 0
SERVER_HIDDEN_DIM = 192
BASELINE_REPRESENTATION_DROPOUT = 0.20
GRID_SIZE = 14
NUM_PATCH_TOKENS = GRID_SIZE * GRID_SIZE

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def normalize_text(text):
    return " ".join(str(text).strip().lower().split())
def answer_to_label(answer):
    a = normalize_text(answer)
    if a in {"no", "n", "false"}:
        return 0
    if a in {"yes", "y", "true"}:
        return 1
    return None
def first_available(row, keys, default=None):
    for key in keys:
        if key in row and row[key] is not None:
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
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = None
        for key in ["data", "questions", "annotations", "records", "dataset", ]:
            if (key in data and isinstance(data[key], list)):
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
            "answer": ("yes" if label == 1 else "no"), "label": int(label), })
    print(f"Raw JSON records       : {len(rows)}")
    print(f"Closed YES/NO records : {len(records)}")
    print(f"Skipped open answers  : {skipped_open}")
    print(f"Skipped missing fields: {skipped_missing}")
    print(f"Skipped missing images: {skipped_missing_image}")
    return records
def load_fixed_single_split_records():
    """
    Reuse the EXACT image split produced by Stage 1.
    This is preferable to recomputing a random split independently,
    because every VQA-RAD stage must use identical samples.
    """
    if not SPLIT_INFO_PATH.exists():
        raise FileNotFoundError(f"Fixed VQA-RAD split file not found:\n"
        f"{SPLIT_INFO_PATH}\n\n"
        "Run the single-split Stage-1 baseline first.")
    with open(SPLIT_INFO_PATH, "r", encoding="utf-8", ) as f:
        split_info = json.load(f)
    all_records = load_closed_vqarad_records()
    train_images = set(str(x).lower() for x in split_info["train_images"])
    val_images = set(str(x).lower() for x in split_info["val_images"])
    test_images = set(str(x).lower() for x in split_info["test_images"])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [row for row in all_records if row["image_name"] in train_images]
    val_records = [row for row in all_records if row["image_name"] in val_images]
    test_records = [row for row in all_records if row["image_name"] in test_images]
    print("\nUsing EXACT Stage-1 fixed split:")
    print(f"  Train images      : {len(train_images)}")
    print(f"  Validation images : {len(val_images)}")
    print(f"  Test images       : {len(test_images)}")
    print("\nQA samples:")
    for split_name, split_records in [("Train", train_records), ("Validation", val_records), ("Test", test_records), ]:
        counts = Counter(row["label"] for row in split_records)
        print(f"  {split_name:<10}: "
        f"N={len(split_records)} | "
        f"NO={counts[0]} | YES={counts[1]}")
    return (train_records, val_records, test_records,)
class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = records
        self.transform = transforms.Compose([transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], ), ])
    def __len__(self):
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

def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]), }

def patch_tokens_only(visual_tokens):
    """
    Proxy/CPS must operate on the 14 x 14 = 196 spatial patch tokens.
    ViT implementations may return either:
        [B, 196, D]             -> patch tokens only
        [B, 197, D]             -> [CLS] + 196 patch tokens
    The Step-1 teacher prediction is computed from its ORIGINAL token sequence
    so the pretrained baseline behavior is not changed. Only the features
    supplied to the proxy have the CLS token removed.
    """
    if visual_tokens.dim() != 3:
        raise RuntimeError(f"Expected ViT tokens [B,N,D], got {tuple(visual_tokens.shape)}")
    n = visual_tokens.size(1)
    if n == NUM_PATCH_TOKENS:
        return visual_tokens
    if n == NUM_PATCH_TOKENS + 1:
        return visual_tokens[:, 1:, :]
    raise RuntimeError(f"Unexpected number of ViT tokens: {n}. "
    f"Expected {NUM_PATCH_TOKENS} or {NUM_PATCH_TOKENS + 1}.")

class BaselineVQA(nn.Module):
    """
    Frozen Stage-1 VQA-RAD teacher.
    IMPORTANT:
        This architecture MUST exactly match the single-split
        baseline checkpoint:
            hidden_dim = 192
            representation dropout = 0.20
        At evaluation time dropout is disabled automatically.
    """
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        self.visual_dropout = nn.Dropout(BASELINE_REPRESENTATION_DROPOUT)
        self.question_dropout = nn.Dropout(BASELINE_REPRESENTATION_DROPOUT)
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM, num_classes=2, )
    def forward(self, images, questions, return_features=False, ):
        device = images.device
        with torch.no_grad():
            raw_visual_tokens = self.vision_encoder(images)
            question_embedding = self.question_encoder(questions, device, )
        # Match Stage-1 baseline forward path.
        visual_for_server = self.visual_dropout(raw_visual_tokens)
        question_for_server = self.question_dropout(question_embedding)
        logits = self.vqa_model(visual_for_server, question_for_server, )
        if return_features:
            # Proxy operates only on 196 patch tokens.
            proxy_visual_tokens = patch_tokens_only(raw_visual_tokens)
            return (logits, proxy_visual_tokens, question_embedding,)
        return logits
# ============================================================
# LIGHTWEIGHT QUESTION-CONDITIONED PROXY
# ============================================================
class QuestionConditionedProxy(nn.Module):
    """
    Local lightweight surrogate used later for GroundedCF interventions.
        patch tokens Z (196)
              ↓
        visual projection
              │
              ├───────────────┐
              │               │
        question q -> question projection
                              │
                              ↓
                    scaled dot-product
                 question-conditioned attention
                              ↓
                     weighted visual pooling
                              ↓
             [v_att, q, v_att * q]
                              ↓
                         small MLP
                              ↓
                       Yes / No logits
    """
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Dropout(p=0.10),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(p=0.10),
            nn.Linear(hidden_dim // 2, num_classes), )
    def forward(self, visual_tokens, question_embedding, return_attention=False, ):
        # [B,N,Dv] -> [B,N,H]
        visual_hidden = self.visual_projection(visual_tokens)
        visual_hidden = self.visual_norm(visual_hidden)
        # [B,Dq] -> [B,H]
        question_hidden = self.question_projection(question_embedding)
        question_hidden = self.question_norm(question_hidden)
        # Question-conditioned scaled dot-product token attention.
        q_attn = question_hidden.unsqueeze(1)
        attention_logits = (visual_hidden * q_attn).sum(dim=-1) / math.sqrt(self.hidden_dim)
        attention_weights = F.softmax(attention_logits, dim=1, )
        # Weighted visual pooling.
        attended_visual = (attention_weights.unsqueeze(-1) * visual_hidden).sum(dim=1)
        # Explicit visual/question interaction.
        interaction = attended_visual * question_hidden
        fused = torch.cat([attended_visual, question_hidden, interaction, ], dim=-1, )
        logits = self.classifier(fused)
        if return_attention:
            return logits, attention_weights
        return logits
# ============================================================
# KNOWLEDGE DISTILLATION LOSS
# ============================================================
def distillation_loss(proxy_logits, teacher_logits, temperature=2.0, ):
    T = temperature
    teacher_probability = F.softmax(teacher_logits.detach() / T, dim=-1, )
    proxy_log_probability = F.log_softmax(proxy_logits / T, dim=-1, )
    loss = F.kl_div(proxy_log_probability, teacher_probability, reduction="batchmean", )
    return loss * T * T
# ============================================================
# COMBINED PROXY OBJECTIVE
# ============================================================
def proxy_objective(proxy_logits, teacher_logits, labels, ):
    """
    Revised Step-2 objective:
        L_proxy = 0.70 * L_KD + 0.30 * L_CE
    KD keeps the proxy faithful to the server.
    CE keeps the proxy aligned with true VQA labels.
    """
    kd = distillation_loss(proxy_logits, teacher_logits, temperature=TEMPERATURE, )
    ce = F.cross_entropy(proxy_logits, labels, )
    total = (LAMBDA_KD * kd + LAMBDA_CE * ce)
    return total, kd, ce
# ============================================================
# ATTENTION ENTROPY METRIC
# ============================================================
def normalized_attention_entropy(attention, eps=1e-8, ):
    """
    Diagnostic only:
      1.0 -> nearly uniform attention
      0.0 -> very concentrated attention
    We do NOT directly optimize entropy in this revision because artificially
    forcing sparse attention can make the proxy less faithful to the teacher.
    """
    attention = torch.clamp(attention, min=eps, )
    entropy = (-attention * torch.log(attention)).sum(dim=1)
    max_entropy = math.log(attention.size(1))
    return (entropy / max_entropy).mean()
# ============================================================
# VALIDATION CHECKPOINT SCORE
# ============================================================
def validation_score(metrics):
    """
    Do not save by agreement alone.
    Score = 0.70 * teacher agreement + 0.30 * label accuracy
    """
    return (VAL_AGREEMENT_WEIGHT * metrics["agreement"] + VAL_ACCURACY_WEIGHT * metrics["proxy_accuracy"])
# ============================================================
# TRAIN ONE EPOCH
# ============================================================
def train_one_epoch(teacher, proxy, dataloader, optimizer, device, ):
    teacher.eval()
    proxy.train()
    total_loss = 0.0
    total_kd = 0.0
    total_ce = 0.0
    total_samples = 0
    total_proxy_correct = 0
    total_teacher_correct = 0
    total_agreement = 0
    total_entropy = 0.0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = (batch["label"].to(device).long().view(-1))
        questions = batch["question"]
        with torch.no_grad():
            (teacher_logits, visual_tokens, question_embedding,) = teacher(images, questions, return_features=True, )
        (proxy_logits, attention,) = proxy(visual_tokens, question_embedding, return_attention=True, )
        loss, kd_loss, ce_loss = proxy_objective(proxy_logits, teacher_logits, labels, )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proxy.parameters(), max_norm=5.0, )
        optimizer.step()
        proxy_prediction = torch.argmax(proxy_logits, dim=1, )
        teacher_prediction = torch.argmax(teacher_logits, dim=1, )
        entropy = normalized_attention_entropy(attention.detach())
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_kd += kd_loss.item() * bs
        total_ce += ce_loss.item() * bs
        total_proxy_correct += (proxy_prediction == labels).sum().item()
        total_teacher_correct += (teacher_prediction == labels).sum().item()
        total_agreement += (proxy_prediction == teacher_prediction).sum().item()
        total_entropy += entropy.item() * bs
        total_samples += bs
    return {"loss": total_loss / max(total_samples, 1), "kd_loss": total_kd / max(total_samples, 1),
        "ce_loss": total_ce / max(total_samples, 1), "proxy_accuracy": total_proxy_correct / max(total_samples, 1),
        "teacher_accuracy": total_teacher_correct / max(total_samples, 1),
        "agreement": total_agreement / max(total_samples, 1),
        "attention_entropy": total_entropy / max(total_samples, 1), }
# ============================================================
# EVALUATE
# ============================================================
@torch.no_grad()
def evaluate(teacher, proxy, dataloader, device, ):
    teacher.eval()
    proxy.eval()
    total_loss = 0.0
    total_kd = 0.0
    total_ce = 0.0
    total_samples = 0
    total_proxy_correct = 0
    total_teacher_correct = 0
    total_agreement = 0
    total_entropy = 0.0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = (batch["label"].to(device).long().view(-1))
        questions = batch["question"]
        (teacher_logits, visual_tokens, question_embedding,) = teacher(images, questions, return_features=True, )
        (proxy_logits, attention,) = proxy(visual_tokens, question_embedding, return_attention=True, )
        loss, kd_loss, ce_loss = proxy_objective(proxy_logits, teacher_logits, labels, )
        proxy_prediction = torch.argmax(proxy_logits, dim=1, )
        teacher_prediction = torch.argmax(teacher_logits, dim=1, )
        entropy = normalized_attention_entropy(attention)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_kd += kd_loss.item() * bs
        total_ce += ce_loss.item() * bs
        total_proxy_correct += (proxy_prediction == labels).sum().item()
        total_teacher_correct += (teacher_prediction == labels).sum().item()
        total_agreement += (proxy_prediction == teacher_prediction).sum().item()
        total_entropy += entropy.item() * bs
        total_samples += bs
    return {"loss": total_loss / max(total_samples, 1), "kd_loss": total_kd / max(total_samples, 1),
        "ce_loss": total_ce / max(total_samples, 1), "proxy_accuracy": total_proxy_correct / max(total_samples, 1),
        "teacher_accuracy": total_teacher_correct / max(total_samples, 1),
        "agreement": total_agreement / max(total_samples, 1),
        "attention_entropy": total_entropy / max(total_samples, 1), }
# ============================================================
# PRINT METRICS
# ============================================================
def print_metrics(prefix, metrics):
    print(f"{prefix} total loss       : {metrics['loss']:.4f}")
    print(f"{prefix} KD loss          : {metrics['kd_loss']:.4f}")
    print(f"{prefix} CE loss          : {metrics['ce_loss']:.4f}")
    print(f"{prefix} proxy accuracy   : {metrics['proxy_accuracy']:.4f}")
    print(f"{prefix} teacher accuracy : {metrics['teacher_accuracy']:.4f}")
    print(f"{prefix} agreement        : {metrics['agreement']:.4f}")
    print(f"{prefix} attention entropy: {metrics['attention_entropy']:.4f}")
# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 66)
    print("CausalSplit-VQA - VQA-RAD Stage 1a")
    print("Lightweight Question-Conditioned VQA Proxy")
    print("KD + Ground-Truth Supervision")
    print("=" * 66)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nProject root:", PROJECT_ROOT)
    print("Baseline checkpoint:", BASELINE_MODEL_PATH)
    print("Proxy output:", PROXY_MODEL_PATH)
    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(f"\nBaseline model not found:\n{BASELINE_MODEL_PATH}\n"
        "Run the VQA-RAD single-split Stage-1 baseline first.")
    # ========================================================
    # DATASETS
    # ========================================================
    print("\nLoading VQA-RAD fixed single-split datasets...")
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"VQA-RAD image folder not found:\n{IMAGE_FOLDER}")
    (train_records, val_records, test_records,) = load_fixed_single_split_records()
    train_dataset = VQARadDataset(train_records)
    val_dataset = VQARadDataset(val_records)
    test_dataset = VQARadDataset(test_records)
    print("\nDataset sizes:")
    print("Train samples     :", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )
    print("Test samples      :", len(test_dataset), )
    # ========================================================
    # DATALOADERS
    # ========================================================
    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=train_generator,
        num_workers=NUM_WORKERS, collate_fn=collate, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    # ========================================================
    # LOAD STEP-1 TEACHER
    # ========================================================
    print("\nLoading trained Step-1 VQA teacher...")
    teacher = BaselineVQA()
    baseline_checkpoint = torch.load(BASELINE_MODEL_PATH, map_location=device, )
    if (isinstance(baseline_checkpoint, dict, ) and "model_state_dict" in baseline_checkpoint):
        teacher_state_dict = baseline_checkpoint["model_state_dict"]
    else:
        # Fallback if you later save a plain state_dict.
        teacher_state_dict = baseline_checkpoint
    teacher.load_state_dict(teacher_state_dict, strict=True, )
    teacher = teacher.to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    teacher.eval()
    # Sanity check the teacher BEFORE training proxy.
    teacher_val_probe = evaluate_teacher_only(teacher, val_loader, device, )
    teacher_test_probe = evaluate_teacher_only(teacher, test_loader, device, )
    print("\nSTEP-1 TEACHER SANITY CHECK")
    print(f"Teacher validation accuracy: "
    f"{teacher_val_probe['accuracy']:.4f}")
    print(f"Teacher test accuracy      : "
    f"{teacher_test_probe['accuracy']:.4f}")
    # ========================================================
    # BUILD PROXY
    # ========================================================
    print("\nBuilding improved question-conditioned proxy...")
    proxy = QuestionConditionedProxy(visual_dim=teacher.vision_encoder.dim, question_dim=teacher.question_encoder.dim,
        hidden_dim=HIDDEN_DIM, num_classes=2, ).to(device)
    proxy_parameters = sum(p.numel() for p in proxy.parameters())
    teacher_parameters = sum(p.numel() for p in teacher.parameters())
    print(f"Teacher parameters: {teacher_parameters:,}")
    print(f"Proxy parameters  : {proxy_parameters:,}")
    print("Proxy / teacher ratio: "
    f"{100.0 * proxy_parameters / teacher_parameters:.3f}%")
    # ========================================================
    # OPTIMIZER / SCHEDULER
    # ========================================================
    optimizer = torch.optim.AdamW(proxy.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=LR_FACTOR,
        patience=LR_PATIENCE, min_lr=1e-6, )
    # ========================================================
    # TRAIN
    # ========================================================
    best_val_score = -1.0
    best_val_agreement = -1.0
    best_val_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    print("\nObjective:")
    print(f"  L_proxy = {LAMBDA_KD:.2f} * L_KD "
    f"+ {LAMBDA_CE:.2f} * L_CE")
    print(f"  Checkpoint score = "
    f"{VAL_AGREEMENT_WEIGHT:.2f} * agreement "
    f"+ {VAL_ACCURACY_WEIGHT:.2f} * proxy_accuracy")
    print("\nStarting proxy training...\n")
    for epoch in range(1, NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(teacher, proxy, train_loader, optimizer, device, )
        val_metrics = evaluate(teacher, proxy, val_loader, device, )
        score = validation_score(val_metrics)
        scheduler.step(score)
        current_lr = optimizer.param_groups[0]["lr"]
        print("=" * 66)
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print("-" * 66)
        print_metrics("Train", train_metrics, )
        print("\nValidation")
        print("-" * 66)
        print_metrics("Val", val_metrics, )
        print(f"Validation selection score: {score:.4f}")
        print(f"Learning rate             : {current_lr:.7f}")
        if score > best_val_score + 1e-6:
            best_val_score = score
            best_val_agreement = val_metrics["agreement"]
            best_val_accuracy = val_metrics["proxy_accuracy"]
            best_epoch = epoch
            epochs_without_improvement = 0
            # IMPORTANT:
            # Save state_dict only, preserving compatibility with later scripts.
            torch.save(proxy.state_dict(), PROXY_MODEL_PATH, )
            torch.save({"epoch": epoch, "proxy_state_dict": proxy.state_dict(), "validation_score": score,
                "validation_agreement": val_metrics["agreement"],
                "validation_proxy_accuracy": val_metrics["proxy_accuracy"],
                "validation_teacher_accuracy": val_metrics["teacher_accuracy"],
                "validation_total_loss": val_metrics["loss"], "validation_kd_loss": val_metrics["kd_loss"],
                "validation_ce_loss": val_metrics["ce_loss"],
                "validation_attention_entropy": val_metrics["attention_entropy"], "lambda_kd": LAMBDA_KD,
                "lambda_ce": LAMBDA_CE, "temperature": TEMPERATURE, "dataset": "VQA-RAD",
                "split_file": str(SPLIT_INFO_PATH), "baseline_checkpoint": str(BASELINE_MODEL_PATH),
                "server_hidden_dim": SERVER_HIDDEN_DIM, "proxy_hidden_dim": HIDDEN_DIM, }, PROXY_META_PATH, )
            print("\nBest proxy saved!")
        else:
            epochs_without_improvement += 1
        print(f"Early-stop counter: "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping.")
            break

    print("\nLoading best proxy checkpoint...")
    proxy.load_state_dict(torch.load(PROXY_MODEL_PATH, map_location=device, ))
    proxy.eval()

    test_metrics = evaluate(teacher, proxy, test_loader, device, )
    print("\n" + "=" * 66)
    print("FINAL VQA-RAD STAGE-1a PROXY RESULTS")
    print("=" * 66)
    print(f"Best epoch                 : {best_epoch}")
    print(f"Best validation score      : {best_val_score:.4f}")
    print(f"Best validation agreement  : {best_val_agreement:.4f}")
    print(f"Best validation proxy acc  : {best_val_accuracy:.4f}")
    print()
    print(f"Test Proxy Accuracy        : {test_metrics['proxy_accuracy']:.4f}")
    print(f"Teacher Test Accuracy      : {test_metrics['teacher_accuracy']:.4f}")
    print(f"Proxy-Teacher Agreement    : {test_metrics['agreement']:.4f}")
    print(f"Test Total Loss            : {test_metrics['loss']:.4f}")
    print(f"Test Distillation Loss     : {test_metrics['kd_loss']:.4f}")
    print(f"Test CE Loss               : {test_metrics['ce_loss']:.4f}")
    print(f"Attention Entropy          : {test_metrics['attention_entropy']:.4f}")
    print()
    print("Saved proxy:")
    print(PROXY_MODEL_PATH)
    print()
    print("Saved diagnostic checkpoint:")
    print(PROXY_META_PATH)
    print("=" * 66)

@torch.no_grad()
def evaluate_teacher_only(teacher, dataloader, device, ):
    teacher.eval()
    total = 0
    correct = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = (batch["label"].to(device).long().view(-1))
        questions = batch["question"]
        logits = teacher(images, questions, return_features=False, )
        predictions = torch.argmax(logits, dim=1, )
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    return {"accuracy": correct / max(total, 1), "samples": total, }

if __name__ == "__main__":
    main()
