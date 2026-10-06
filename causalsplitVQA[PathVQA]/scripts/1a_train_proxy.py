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
from torchvision import transforms
from PIL import Image
from datasets import load_from_disk
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel
PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")

BASELINE_MODEL_PATH = (PROJECT_ROOT / "baseline_best_pathvqa.pth")
PROXY_MODEL_PATH = (PROJECT_ROOT / "proxy_attention_best.pth")
PROXY_META_PATH = (PROJECT_ROOT / "proxy_attention_best_meta.pth")

BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
TEMPERATURE = 2.0
HIDDEN_DIM = 256
LAMBDA_KD = 0.70
LAMBDA_CE = 0.30
VAL_AGREEMENT_WEIGHT = 0.70
VAL_ACCURACY_WEIGHT = 0.30
EARLY_STOPPING_PATIENCE = 8
LR_PATIENCE = 4
LR_FACTOR = 0.5
SEED = 42
NUM_WORKERS = 0
# ViT-Small/16 at 224 x 224 -> 14 x 14 spatial patch grid.
IMAGE_SIZE = 224
GRID_SIZE = 14
NUM_PATCH_TOKENS = GRID_SIZE * GRID_SIZE  # 196

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

class PathVQABinaryDataset(Dataset):
    IMAGE_KEYS = ("image", "img", "image_data", "image_path", "img_path",)
    QUESTION_KEYS = ("question", "questions", "query", "q",)
    ANSWER_KEYS = ("answer", "answers", "label", "ans", "a",)
    def __init__(self, hf_split, split_name, yes_no_only=True, ):
        super().__init__()
        self.split_name = split_name
        self.yes_no_only = yes_no_only
        self.transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], ), ])
        if len(hf_split) == 0:
            raise RuntimeError(f"PathVQA split '{split_name}' is empty.")
        self.image_key = self._find_existing_key(hf_split.column_names, self.IMAGE_KEYS, "image", )
        self.question_key = self._find_existing_key(hf_split.column_names, self.QUESTION_KEYS, "question", )
        self.answer_key = self._find_existing_key(hf_split.column_names, self.ANSWER_KEYS, "answer", )
        print(f"\nPathVQA {split_name} columns:", hf_split.column_names, )
        print(f"Using fields -> "
        f"image='{self.image_key}', "
        f"question='{self.question_key}', "
        f"answer='{self.answer_key}'")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        non_binary_count = 0
        invalid_count = 0
        answers = hf_split[self.answer_key]
        for idx, raw_answer in enumerate(answers):
            answer = self._normalize_answer(raw_answer)
            if answer == "yes":
                label = 1
                yes_count += 1
            elif answer == "no":
                label = 0
                no_count += 1
            else:
                if yes_no_only:
                    non_binary_count += 1
                    continue
                invalid_count += 1
                continue
            self.indices.append(idx)
            self.labels.append(label)
        self.hf_split = hf_split
        print(f"{split_name}: total QA pairs          = "f"{len(hf_split)}")
        print(f"{split_name}: retained Yes/No QA     = "f"{len(self.indices)}")
        print(f"{split_name}: YES                    = "f"{yes_count}")
        print(f"{split_name}: NO                     = "f"{no_count}")
        print(f"{split_name}: skipped non-binary     = "f"{non_binary_count}")
        if invalid_count > 0:
            print(f"{split_name}: skipped invalid        = "f"{invalid_count}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No QA pairs found in PathVQA "f"split '{split_name}'.")
    @staticmethod
    def _find_existing_key(available_columns, candidate_keys, semantic_name, ):
        for key in candidate_keys:
            if key in available_columns:
                return key
        raise KeyError(f"Could not identify PathVQA {semantic_name} column.\n"
        f"Available columns: {available_columns}\n"
        f"Tried: {candidate_keys}")
    @staticmethod
    def _normalize_answer(answer):
        """
        Normalize PathVQA binary answers.
        Handles:
            yes / no
            YES / NO
            true / false
            y / n
        Also handles common single-value list wrappers.
        """
        if isinstance(answer, (list, tuple)):
            if len(answer) == 0:
                return ""
            answer = answer[0]
        # Some dataset encodings may expose dictionary-like answers.
        if isinstance(answer, dict):
            for key in ("text", "answer", "label", "value"):
                if key in answer:
                    answer = answer[key]
                    break
        answer = str(answer).strip().lower()
        answer = answer.strip(" \t\n\r.,!?;:'\"")
        if answer in {"yes", "y", "true"}:
            return "yes"
        if answer in {"no", "n", "false"}:
            return "no"
        return answer
    @staticmethod
    def _to_pil_rgb(image_value):
        if isinstance(image_value, Image.Image):
            return image_value.convert("RGB")
        if isinstance(image_value, dict):
            if image_value.get("bytes") is not None:
                from io import BytesIO
                return Image.open(BytesIO(image_value["bytes"])).convert("RGB")
            if image_value.get("path"):
                return Image.open(image_value["path"]).convert("RGB")
        if isinstance(image_value, (str, Path)):
            return Image.open(image_value).convert("RGB")
        if isinstance(image_value, (bytes, bytearray), ):
            from io import BytesIO
            return Image.open(BytesIO(image_value)).convert("RGB")
        raise TypeError("Unsupported PathVQA image representation: "
        f"{type(image_value)}")
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, dataset_index):
        source_index = self.indices[dataset_index]
        item = self.hf_split[source_index]
        image_value = item[self.image_key]
        question = str(item[self.question_key]).strip()
        image = self._to_pil_rgb(image_value)
        image = self.transform(image)
        label = torch.tensor(self.labels[dataset_index], dtype=torch.long, )
        return {"image": image, "question": question, "label": label, }

def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]), }

def patch_tokens_only(visual_tokens):
    """
    CausalSplit-VQA proxy/CPS operates on the 14 x 14 = 196
    spatial ViT patch tokens.
    ViT implementations may return:
        [B, 196, D] -> patch tokens only
        [B, 197, D] -> [CLS] + 196 patch tokens
    The Step-1 teacher prediction is computed from the ORIGINAL
    token sequence so the baseline behavior is unchanged.
    Only the token sequence supplied to the local proxy has the
    CLS token removed.
    """
    if visual_tokens.dim() != 3:
        raise RuntimeError(f"Expected ViT tokens [B,N,D], got "
        f"{tuple(visual_tokens.shape)}")
    n = visual_tokens.size(1)
    if n == NUM_PATCH_TOKENS:
        return visual_tokens
    if n == NUM_PATCH_TOKENS + 1:
        return visual_tokens[:, 1:, :]
    raise RuntimeError(f"Unexpected number of ViT tokens: {n}. "
    f"Expected {NUM_PATCH_TOKENS} or "
    f"{NUM_PATCH_TOKENS + 1}.")

class BaselineVQA(nn.Module):
    """
    Frozen Step-1 PathVQA binary VQA teacher.
    IMPORTANT:
    This architecture must exactly match the architecture used
    to train baseline_best_pathvqa.pth.
    Teacher:
        original ViT token sequence + question embedding
    Proxy:
        196 spatial patch tokens + question embedding
    """
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=384, num_classes=2, )
    def forward(self, images, questions, return_features=False, ):
        device = images.device
        with torch.no_grad():
            raw_visual_tokens = self.vision_encoder(images)
            question_embedding = self.question_encoder(questions, device, )
        # Keep teacher prediction identical to Step 1.
        logits = self.vqa_model(raw_visual_tokens, question_embedding, )
        if return_features:
            proxy_visual_tokens = patch_tokens_only(raw_visual_tokens)
            return (logits, proxy_visual_tokens, question_embedding,)
        return logits

class QuestionConditionedProxy(nn.Module):
    """
    Local lightweight surrogate used by later CausalSplit-VQA
    causal intervention stages.
        PathVQA ViT patch tokens Z (196)
                     |
               visual projection
                     |
                     +---------------------+
                                           |
        question q -> question projection  |
                     |                     |
                     +---------------------+
                              |
                    scaled dot product
                              |
                 question-conditioned
                    patch attention
                              |
                   weighted visual pool
                              |
              [v_att, q, v_att * q]
                              |
                         small MLP
                              |
                        YES / NO
    """
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(p=0.10),
            nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(p=0.10),
            nn.Linear(hidden_dim // 2, num_classes, ), )
    def forward(self, visual_tokens, question_embedding, return_attention=False, ):
        # [B,N,Dv] -> [B,N,H]
        visual_hidden = self.visual_projection(visual_tokens)
        visual_hidden = self.visual_norm(visual_hidden)
        # [B,Dq] -> [B,H]
        question_hidden = self.question_projection(question_embedding)
        question_hidden = self.question_norm(question_hidden)
        # Question-conditioned scaled dot-product attention.
        q_attn = question_hidden.unsqueeze(1)
        attention_logits = (visual_hidden * q_attn).sum(dim=-1) / math.sqrt(self.hidden_dim)
        attention_weights = F.softmax(attention_logits, dim=1, )
        # Weighted visual pooling.
        attended_visual = (attention_weights.unsqueeze(-1) * visual_hidden).sum(dim=1)
        # Explicit visual/question interaction.
        interaction = (attended_visual * question_hidden)
        fused = torch.cat([attended_visual, question_hidden, interaction, ], dim=-1, )
        logits = self.classifier(fused)
        if return_attention:
            return (logits, attention_weights,)
        return logits

def distillation_loss(proxy_logits, teacher_logits, temperature=2.0, ):
    T = temperature
    teacher_probability = F.softmax(teacher_logits.detach() / T, dim=-1, )
    proxy_log_probability = F.log_softmax(proxy_logits / T, dim=-1, )
    loss = F.kl_div(proxy_log_probability, teacher_probability, reduction="batchmean", )
    return loss * T * T

def proxy_objective(proxy_logits, teacher_logits, labels, ):
    """
    PathVQA Step-2 objective:
        L_proxy = 0.70 * L_KD + 0.30 * L_CE
    KD:
        makes the local proxy faithful to the frozen
        Step-1 PathVQA teacher.
    CE:
        keeps the proxy aligned with the true Yes/No labels.
    """
    kd = distillation_loss(proxy_logits, teacher_logits, temperature=TEMPERATURE, )
    ce = F.cross_entropy(proxy_logits, labels, )
    total = (LAMBDA_KD * kd + LAMBDA_CE * ce)
    return (total, kd, ce,)

def normalized_attention_entropy(attention, eps=1e-8, ):
    """
    Diagnostic only:
        1.0 -> nearly uniform attention
        0.0 -> highly concentrated attention
    We do not directly optimize entropy because artificially
    forcing sparse attention can hurt proxy/teacher fidelity.
    """
    attention = torch.clamp(attention, min=eps, )
    entropy = (-attention * torch.log(attention)).sum(dim=1)
    max_entropy = math.log(attention.size(1))
    return (entropy / max_entropy).mean()

def validation_score(metrics):
    """
    Do not save by agreement alone.
    Score =
        0.70 * teacher agreement
        +
        0.30 * true-label proxy accuracy
    """
    return (VAL_AGREEMENT_WEIGHT * metrics["agreement"] + VAL_ACCURACY_WEIGHT * metrics["proxy_accuracy"])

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
        images = batch["image"].to(device, non_blocking=True, )
        labels = (batch["label"].to(device, non_blocking=True).long().view(-1))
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
        total_entropy += (entropy.item() * bs)
        total_samples += bs
    return {"loss": total_loss / max(total_samples, 1),
        "kd_loss": total_kd / max(total_samples, 1),
        "ce_loss": total_ce / max(total_samples, 1),
        "proxy_accuracy": total_proxy_correct / max(total_samples, 1),
        "teacher_accuracy": total_teacher_correct / max(total_samples, 1),
        "agreement": total_agreement / max(total_samples, 1),
        "attention_entropy": total_entropy / max(total_samples, 1), }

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
        images = batch["image"].to(device, non_blocking=True, )
        labels = (batch["label"].to(device, non_blocking=True).long().view(-1))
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
        total_entropy += (entropy.item() * bs)
        total_samples += bs
    return {"loss": total_loss / max(total_samples, 1),
        "kd_loss": total_kd / max(total_samples, 1),
        "ce_loss": total_ce / max(total_samples, 1),
        "proxy_accuracy": total_proxy_correct / max(total_samples, 1),
        "teacher_accuracy": total_teacher_correct / max(total_samples, 1),
        "agreement": total_agreement / max(total_samples, 1),
        "attention_entropy": total_entropy / max(total_samples, 1), }

@torch.no_grad()
def evaluate_teacher_only(teacher, dataloader, device, ):
    teacher.eval()
    total = 0
    correct = 0
    pred_yes = 0
    pred_no = 0
    true_yes = 0
    true_no = 0
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True, )
        labels = (batch["label"].to(device, non_blocking=True).long().view(-1))
        questions = batch["question"]
        logits = teacher(images, questions, return_features=False, )
        predictions = torch.argmax(logits, dim=1, )
        correct += (predictions == labels).sum().item()
        pred_yes += (predictions == 1).sum().item()
        pred_no += (predictions == 0).sum().item()
        true_yes += (labels == 1).sum().item()
        true_no += (labels == 0).sum().item()
        total += labels.size(0)
    return {"accuracy": correct / max(total, 1),
        "samples": total,
        "pred_yes": pred_yes,
        "pred_no": pred_no,
        "true_yes": true_yes,
        "true_no": true_no, }

def print_metrics(prefix, metrics):
    print(f"{prefix} total loss       : "
    f"{metrics['loss']:.4f}")
    print(f"{prefix} KD loss          : "
    f"{metrics['kd_loss']:.4f}")
    print(f"{prefix} CE loss          : "
    f"{metrics['ce_loss']:.4f}")
    print(f"{prefix} proxy accuracy   : "
    f"{metrics['proxy_accuracy']:.4f}")
    print(f"{prefix} teacher accuracy : "
    f"{metrics['teacher_accuracy']:.4f}")
    print(f"{prefix} agreement        : "
    f"{metrics['agreement']:.4f}")
    print(f"{prefix} attention entropy: "
    f"{metrics['attention_entropy']:.4f}")

def extract_state_dict(checkpoint):
    """
    Supports either:
        torch.save(model.state_dict(), path)
    or common wrapped checkpoint formats:
        {"model_state_dict": ...}
        {"state_dict": ...}
        {"teacher_state_dict": ...}
    """
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("model_state_dict", "state_dict", "teacher_state_dict",):
        if key in checkpoint:
            return checkpoint[key]
    # A raw state_dict is also a dict. If all/most values are tensors, return it unchanged.
    if len(checkpoint) > 0:
        tensor_values = sum(isinstance(v, torch.Tensor) for v in checkpoint.values())
        if tensor_values >= max(1, int(0.8 * len(checkpoint)), ):
            return checkpoint
    raise RuntimeError("Could not identify a model state_dict inside "
                       "the baseline checkpoint.")

def main():
    print("\n" + "=" * 70)
    print("CausalSplit-VQA - PathVQA Step 2")
    print("Question-Conditioned Attention Proxy")
    print("Binary PathVQA Yes/No Questions")
    print("Knowledge Distillation + Ground-Truth Supervision")
    print("=" * 70)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("PathVQA root:", PATHVQA_ROOT, )
    print("Baseline checkpoint:", BASELINE_MODEL_PATH, )
    print("Proxy output:", PROXY_MODEL_PATH, )
    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError(f"\nPathVQA root does not exist:\n"
        f"{PATHVQA_ROOT}")
    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(f"\nPathVQA Step-1 baseline model not found:\n"
        f"{BASELINE_MODEL_PATH}\n\n"
        f"Train the PathVQA binary Yes/No baseline first.")

    print("\nLoading Hugging Face PathVQA DatasetDict...")
    try:
        pathvqa = load_from_disk(str(PATHVQA_ROOT))
    except Exception as exc:
        raise RuntimeError("\nCould not load the PathVQA dataset with "
                           "datasets.load_from_disk(...).\n"
        f"Dataset root:\n{PATHVQA_ROOT}\n\n"
                           " folder should contain dataset_dict.json "
                           "and the train/validation/test Arrow folders.\n"
        f"Original error:\n{exc}") from exc
    print("Available dataset splits:", list(pathvqa.keys()), )
    #  saved dataset uses "validation".
    required_splits = ("train", "validation", "test",)
    missing_splits = [split for split in required_splits if split not in pathvqa]
    if missing_splits:
        raise KeyError(f"Missing PathVQA split(s): {missing_splits}\n"
        f"Available splits: {list(pathvqa.keys())}")

    print("\nPreparing PathVQA binary Yes/No subsets...")
    train_dataset = PathVQABinaryDataset(hf_split=pathvqa["train"], split_name="train", yes_no_only=True, )
    val_dataset = PathVQABinaryDataset(hf_split=pathvqa["validation"], split_name="validation", yes_no_only=True, )
    test_dataset = PathVQABinaryDataset(hf_split=pathvqa["test"], split_name="test", yes_no_only=True, )
    print("\n" + "=" * 70)
    print("PATHVQA YES/NO DATASET SUMMARY")
    print("=" * 70)
    print("Train samples     :", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )
    print("Test samples      :", len(test_dataset), )

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=train_generator,
        num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=torch.cuda.is_available(), )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, pin_memory=torch.cuda.is_available(), )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, pin_memory=torch.cuda.is_available(), )

    print("\nLoading trained PathVQA Step-1 VQA teacher...")
    teacher = BaselineVQA()
    checkpoint = torch.load(BASELINE_MODEL_PATH, map_location=device, )
    teacher_state_dict = extract_state_dict(checkpoint)
    teacher.load_state_dict(teacher_state_dict, strict=True, )
    teacher = teacher.to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    teacher.eval()

    teacher_val_probe = evaluate_teacher_only(teacher, val_loader, device, )
    teacher_test_probe = evaluate_teacher_only(teacher, test_loader, device, )
    print("\n" + "=" * 70)
    print("PATHVQA STEP-1 TEACHER SANITY CHECK")
    print("=" * 70)
    print(f"Teacher validation accuracy: "
    f"{teacher_val_probe['accuracy']:.4f}")
    print(f"Teacher test accuracy      : "
    f"{teacher_test_probe['accuracy']:.4f}")
    print("\nValidation true labels:")
    print("YES:", teacher_val_probe["true_yes"], "| NO:", teacher_val_probe["true_no"], )
    print("Validation teacher predictions:")
    print("YES:", teacher_val_probe["pred_yes"], "| NO:", teacher_val_probe["pred_no"], )
    print("\nTest true labels:")
    print("YES:", teacher_test_probe["true_yes"], "| NO:", teacher_test_probe["true_no"], )
    print("Test teacher predictions:")
    print("YES:", teacher_test_probe["pred_yes"], "| NO:", teacher_test_probe["pred_no"], )

    print("\nBuilding PathVQA question-conditioned proxy...")
    proxy = QuestionConditionedProxy(visual_dim=teacher.vision_encoder.dim, question_dim=teacher.question_encoder.dim,
        hidden_dim=HIDDEN_DIM, num_classes=2, ).to(device)
    proxy_parameters = sum(p.numel() for p in proxy.parameters())
    teacher_parameters = sum(p.numel() for p in teacher.parameters())
    print(f"Teacher parameters: "
    f"{teacher_parameters:,}")
    print(f"Proxy parameters  : "
    f"{proxy_parameters:,}")
    print("Proxy / teacher ratio: "
    f"{100.0 * proxy_parameters / teacher_parameters:.3f}%")

    optimizer = torch.optim.AdamW(proxy.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=LR_FACTOR,
        patience=LR_PATIENCE, min_lr=1e-6, )

    best_val_score = -1.0
    best_val_agreement = -1.0
    best_val_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    print("\nObjective:")
    print(f"  L_proxy = "
    f"{LAMBDA_KD:.2f} * L_KD "
    f"+ {LAMBDA_CE:.2f} * L_CE")
    print(f"  Checkpoint score = "
    f"{VAL_AGREEMENT_WEIGHT:.2f} * agreement "
    f"+ {VAL_ACCURACY_WEIGHT:.2f} * proxy_accuracy")
    print("\nStarting PathVQA proxy training...\n")
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = train_one_epoch(teacher, proxy, train_loader, optimizer, device, )
        val_metrics = evaluate(teacher, proxy, val_loader, device, )
        score = validation_score(val_metrics)
        scheduler.step(score)
        current_lr = optimizer.param_groups[0]["lr"]
        print("=" * 70)
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print("-" * 70)
        print_metrics("Train", train_metrics, )
        print("\nValidation")
        print("-" * 70)
        print_metrics("Val", val_metrics, )
        print(f"Validation selection score: "
        f"{score:.4f}")
        print(f"Learning rate             : "
        f"{current_lr:.7f}")
        if score > best_val_score + 1e-6:
            best_val_score = score
            best_val_agreement = val_metrics["agreement"]
            best_val_accuracy = val_metrics["proxy_accuracy"]
            best_epoch = epoch
            epochs_without_improvement = 0
            # Plain state_dict for compatibility with the
            # later CausalSplit-VQA stages.
            torch.save(proxy.state_dict(), PROXY_MODEL_PATH, )
            torch.save({"epoch": epoch,
                "dataset": "PathVQA",
                "task": "binary_yes_no",
                "proxy_state_dict": proxy.state_dict(),
                "validation_score": score,
                "validation_agreement": val_metrics["agreement"],
                "validation_proxy_accuracy": val_metrics["proxy_accuracy"],
                "validation_teacher_accuracy": val_metrics["teacher_accuracy"],
                "validation_total_loss": val_metrics["loss"],
                "validation_kd_loss": val_metrics["kd_loss"],
                "validation_ce_loss": val_metrics["ce_loss"],
                "validation_attention_entropy": val_metrics["attention_entropy"],
                "train_yes_no_samples": len(train_dataset),
                "validation_yes_no_samples": len(val_dataset),
                "test_yes_no_samples": len(test_dataset),
                "lambda_kd": LAMBDA_KD,
                "lambda_ce": LAMBDA_CE,
                "temperature": TEMPERATURE,
                "hidden_dim": HIDDEN_DIM,
                "num_patch_tokens": NUM_PATCH_TOKENS, }, PROXY_META_PATH, )
            print("\nBest PathVQA proxy saved!")
        else:
            epochs_without_improvement += 1
        print(f"Early-stop counter: "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping.")
            break

    print("\nLoading best PathVQA proxy checkpoint...")
    proxy.load_state_dict(torch.load(PROXY_MODEL_PATH, map_location=device, ))
    proxy.eval()

    test_metrics = evaluate(teacher, proxy, test_loader, device, )
    print("\n" + "=" * 70)
    print("FINAL PATHVQA STEP-2 PROXY RESULTS")
    print("=" * 70)
    print(f"Best epoch                 : "f"{best_epoch}")
    print(f"Best validation score      : "f"{best_val_score:.4f}")
    print(f"Best validation agreement  : "f"{best_val_agreement:.4f}")
    print(f"Best validation proxy acc  : "f"{best_val_accuracy:.4f}")
    print()
    print(f"Test Proxy Accuracy        : "f"{test_metrics['proxy_accuracy']:.4f}")
    print(f"Teacher Test Accuracy      : "f"{test_metrics['teacher_accuracy']:.4f}")
    print(f"Proxy-Teacher Agreement    : "f"{test_metrics['agreement']:.4f}")
    print(f"Test Total Loss            : "f"{test_metrics['loss']:.4f}")
    print(f"Test Distillation Loss     : "f"{test_metrics['kd_loss']:.4f}")
    print(f"Test CE Loss               : "f"{test_metrics['ce_loss']:.4f}")
    print(f"Attention Entropy          : "f"{test_metrics['attention_entropy']:.4f}")
    print()
    print("Saved proxy:")
    print(PROXY_MODEL_PATH)
    print()
    print("Saved diagnostic checkpoint:")
    print(PROXY_META_PATH)
    print("=" * 70)

if __name__ == "__main__":
    main()
