# ============================================================
# 2_train_grounding.py
#
# CausalSplit-VQA - PathVQA
# Proxy-Supervised Question-Specific Token Grounding
#
# PathVQA has no pixel-level grounding masks.
#
# Therefore:
#
#   Frozen proxy attention
#           ↓
#   pseudo token-level grounding target
#           ↓
#   EnhancedQuestionGuidedGrounding
#
# Loss:
#
#   L = BCE + Dice + 0.5 * Focal + 0.01 * Sparsity
#
# Metrics:
#
#   Threshold IoU
#   Threshold Dice
#   Top-K IoU
#   Top-K Recall
#   Selected ratio
#
# IMPORTANT:
# These are PROXY-ALIGNMENT grounding metrics.
# They are NOT GT localization metrics.
#
# ============================================================
import sys
import math
import random
from pathlib import Path
PROJECT_ROOT = (Path(__file__).resolve().parent.parent)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (Dataset, DataLoader, )
from torchvision import transforms
from datasets import load_from_disk
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")
PROXY_MODEL_PATH = (PROJECT_ROOT / "proxy_attention_best.pth")
GROUNDING_MODEL_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced.pth")
GROUNDING_META_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced_meta.pth")
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
NUM_WORKERS = 0
SEED = 42
IMAGE_SIZE = 224
GRID_SIZE = 14
NUM_PATCH_TOKENS = (GRID_SIZE * GRID_SIZE)
PROXY_HIDDEN_DIM = 256
NUM_CLASSES = 2
PSEUDO_TOPK_RATIO = 0.15
PSEUDO_TOPK_TOKENS = max(1, int(round(PSEUDO_TOPK_RATIO * NUM_PATCH_TOKENS)), )
LAMBDA_BCE = 1.0
LAMBDA_DICE = 1.0
LAMBDA_FOCAL = 0.50
LAMBDA_SPARSE = 0.01
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0
PRED_THRESHOLD = 0.35
# Pseudo targets are binary 0/1.
GT_THRESHOLD = 0.50
MAX_POS_WEIGHT = 10.0

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE,)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], ), ])

class PathVQADataset(Dataset):
    def __init__(self, dataset_dict, split, transform=None, ):
        super().__init__()
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
            f"Available splits: "
            f"{list(dataset_dict.keys())}")
        self.dataset = (dataset_dict[split])
        self.split = split
        self.transform = transform

        # Check columns
        required_columns = {"image", "question", "answer", }
        missing_columns = (required_columns - set(self.dataset.column_names))
        if missing_columns:
            raise KeyError(f"Missing PathVQA columns: "
            f"{sorted(missing_columns)}\n"
            f"Available columns: "
            f"{self.dataset.column_names}")

        # Yes/No subset
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        answers = (self.dataset["answer"])
        for idx, answer in enumerate(answers):
            answer = (self.normalize_answer(answer))
            if answer == "yes":
                self.indices.append(idx)
                self.labels.append(1)
                yes_count += 1
            elif answer == "no":
                self.indices.append(idx)
                self.labels.append(0)
                no_count += 1
        print(f"\nPathVQA {split}")
        print(f"Original QA pairs : "
        f"{len(self.dataset):,}")
        print(f"Yes/No QA pairs   : "
        f"{len(self.indices):,}")
        print(f"YES               : "
        f"{yes_count:,}")
        print(f"NO                : "
        f"{no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No samples found "
            f"in split '{split}'.")
    @staticmethod
    def normalize_answer(answer):
        if answer is None:
            return None
        answer = (str(answer).strip().lower().strip(" .,!?:;\"'"))
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        source_index = (self.indices[index])
        sample = (self.dataset[source_index])
        image = (sample["image"].convert("RGB"))
        if self.transform is not None:
            image = (self.transform(image))
        question = (str(sample["question"]).strip())
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {"image": image, "question": question, "label": label, }

def collate(batch):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch]).long()
    return {"image": images, "question": questions, "label": labels, }

def patch_tokens_only(visual_tokens):
    if visual_tokens.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got "
        f"{tuple(visual_tokens.shape)}")
    n = visual_tokens.size(1)
    # ViT already returns 196 spatial tokens.
    if n == NUM_PATCH_TOKENS:
        return visual_tokens
    # CLS + 196 patches.
    if n == NUM_PATCH_TOKENS + 1:
        return (visual_tokens[:, 1:, :])
    raise RuntimeError(f"Unexpected ViT token count: {n}. "
    f"Expected 196 or 197.")

class QuestionConditionedProxy(nn.Module):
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
        visual_hidden = (self.visual_projection(visual_tokens))
        visual_hidden = (self.visual_norm(visual_hidden))
        question_hidden = (self.question_projection(question_embedding))
        question_hidden = (self.question_norm(question_hidden))
        attention_logits = (visual_hidden * question_hidden.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.hidden_dim)
        attention = F.softmax(attention_logits, dim=1, )
        attended_visual = (attention.unsqueeze(-1) * visual_hidden).sum(dim=1)
        interaction = (attended_visual * question_hidden)
        fused = torch.cat([attended_visual, question_hidden, interaction, ], dim=-1, )
        logits = (self.classifier(fused))
        if return_attention:
            return (logits, attention,)
        return logits

class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10, ):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim, ), nn.Sigmoid(), )
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1, ), )
    def forward(self, visual_tokens, question_embedding, ):
        visual_hidden = (self.visual_projection(visual_tokens))
        visual_hidden = (self.visual_norm(visual_hidden))
        question_hidden = (self.question_projection(question_embedding))
        question_hidden = (self.question_norm(question_hidden))
        question_expanded = (question_hidden.unsqueeze(1))
        gate = (self.question_gate(question_hidden).unsqueeze(1))
        gated_visual = (visual_hidden * gate)
        multiplicative = (gated_visual * question_expanded)
        difference = torch.abs(gated_visual - question_expanded)
        question_repeated = (question_expanded.expand_as(gated_visual))
        fused = torch.cat([gated_visual, question_repeated, multiplicative, difference, ], dim=-1, )
        logits = (self.fusion(fused).squeeze(-1))
        token_scores = torch.sigmoid(logits)
        return token_scores

class GroundingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased"))
        self.proxy = (
            QuestionConditionedProxy(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                hidden_dim=PROXY_HIDDEN_DIM, num_classes=NUM_CLASSES, ))
        self.grounder = (
            EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                hidden_dim=256, dropout=0.10, ))
    def freeze_teacher_components(self):
        for p in (self.vision_encoder.parameters()):
            p.requires_grad = False
        for p in (self.question_encoder.parameters()):
            p.requires_grad = False
        for p in (self.proxy.parameters()):
            p.requires_grad = False
        self.vision_encoder.eval()
        self.question_encoder.eval()
        self.proxy.eval()
    def forward(self, images, questions, ):
        device = images.device
        with torch.no_grad():
            raw_visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device, ))
            visual_tokens = (patch_tokens_only(raw_visual_tokens))
            (proxy_logits, proxy_attention,) = self.proxy(visual_tokens, question_embedding, return_attention=True, )
        token_scores = (self.grounder(visual_tokens, question_embedding, ))
        return {"token_scores": token_scores, "proxy_attention": proxy_attention, "proxy_logits": proxy_logits, }

def proxy_attention_to_target(proxy_attention):
    if proxy_attention.dim() != 2:
        raise RuntimeError(f"Expected proxy attention "
        f"[B,196], got "
        f"{tuple(proxy_attention.shape)}")
    number_tokens = (proxy_attention.size(1))
    k = min(PSEUDO_TOPK_TOKENS, number_tokens, )
    indices = torch.topk(proxy_attention, k=k, dim=1, largest=True, sorted=False, ).indices
    target = torch.zeros_like(proxy_attention)
    target.scatter_(1, indices, 1.0, )
    return target

def balanced_bce_loss(prediction, target, eps=1e-6, ):
    positive_binary = (target > GT_THRESHOLD).float()
    positive_count = (positive_binary.sum())
    total_count = (positive_binary.numel())
    negative_count = (total_count - positive_count)
    if positive_count.item() > 0:
        positive_weight = (negative_count / (positive_count + eps))
    else:
        positive_weight = torch.tensor(1.0, device=prediction.device, )
    positive_weight = torch.clamp(positive_weight, min=1.0, max=MAX_POS_WEIGHT, )
    weight_map = (1.0 + (positive_weight - 1.0) * target)
    bce = F.binary_cross_entropy(prediction, target, weight=weight_map, )
    return (bce, positive_weight,)

def focal_loss(prediction, target, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, eps=1e-6, ):
    prediction = torch.clamp(prediction, min=eps, max=1.0 - eps, )
    bce = F.binary_cross_entropy(prediction, target, reduction="none", )
    pt = (target * prediction + (1.0 - target) * (1.0 - prediction))
    alpha_t = (alpha * target + (1.0 - alpha) * (1.0 - target))
    focal_weight = (alpha_t * (1.0 - pt) ** gamma)
    return (focal_weight * bce).mean()

def dice_loss(prediction, target, eps=1e-6, ):
    intersection = (prediction * target).sum(dim=1)
    denominator = (prediction.sum(dim=1) + target.sum(dim=1))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return (1.0 - dice).mean()

def sparsity_loss(token_scores):
    return (token_scores.mean())

def grounding_loss(token_scores, token_target, ):
    bce, pos_weight = (balanced_bce_loss(token_scores, token_target, ))
    dice = dice_loss(token_scores, token_target, )
    focal = focal_loss(token_scores, token_target, )
    sparse = sparsity_loss(token_scores)
    total = (LAMBDA_BCE * bce + LAMBDA_DICE * dice + LAMBDA_FOCAL * focal + LAMBDA_SPARSE * sparse)
    return {"total": total, "bce": bce, "dice_loss": dice, "focal": focal, "sparse": sparse, "pos_weight": pos_weight, }

def threshold_iou(token_scores, token_target, eps=1e-6, ):
    pred = (token_scores > PRED_THRESHOLD).float()
    target = (token_target > GT_THRESHOLD).float()
    intersection = (pred * target).sum(dim=1)
    union = ((pred + target) > 0).float().sum(dim=1)
    iou = (intersection + eps) / (union + eps)
    return (iou.mean())

def threshold_dice(token_scores, token_target, eps=1e-6, ):
    pred = (token_scores > PRED_THRESHOLD).float()
    target = (token_target > GT_THRESHOLD).float()
    intersection = (pred * target).sum(dim=1)
    dice = (2.0 * intersection + eps) / (pred.sum(dim=1) + target.sum(dim=1) + eps)
    return (dice.mean())

def topk_iou(token_scores, token_target, eps=1e-6, ):
    target_binary = (token_target > GT_THRESHOLD).float()
    batch_ious = []
    for b in range(token_scores.size(0)):
        k = int(target_binary[b].sum().item())
        if k <= 0:
            continue
        k = min(k, token_scores.size(1), )
        indices = torch.topk(token_scores[b], k=k, largest=True, ).indices
        prediction = torch.zeros_like(token_scores[b])
        prediction[indices] = 1.0
        target = (target_binary[b])
        intersection = (prediction * target).sum()
        union = ((prediction + target) > 0).float().sum()
        iou = (intersection + eps) / (union + eps)
        batch_ious.append(iou)
    if len(batch_ious) == 0:
        return torch.tensor(0.0, device=token_scores.device, )
    return torch.stack(batch_ious).mean()

def topk_recall(token_scores, token_target, eps=1e-6, ):
    target_binary = (token_target > GT_THRESHOLD).float()
    recalls = []
    for b in range(token_scores.size(0)):
        k = int(target_binary[b].sum().item())
        if k <= 0:
            continue
        k = min(k, token_scores.size(1), )
        indices = torch.topk(token_scores[b], k=k, ).indices
        prediction = torch.zeros_like(token_scores[b])
        prediction[indices] = 1.0
        true_positive = (prediction * target_binary[b]).sum()
        recall = (true_positive + eps) / (target_binary[b].sum() + eps)
        recalls.append(recall)
    if len(recalls) == 0:
        return torch.tensor(0.0, device=token_scores.device, )
    return torch.stack(recalls).mean()

def run_epoch(model, dataloader, device, optimizer=None, ):
    training = (optimizer is not None)
    if training:
        model.train()
        # Frozen components remain eval.
        model.vision_encoder.eval()
        model.question_encoder.eval()
        model.proxy.eval()
    else:
        model.eval()
    totals = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0, "focal": 0.0, "sparse": 0.0, "threshold_iou": 0.0,
        "threshold_dice": 0.0, "topk_iou": 0.0, "topk_recall": 0.0, "selected_ratio": 0.0, "pseudo_target_ratio": 0.0,
        "samples": 0, }
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        questions = (batch["question"])

        if training:
            outputs = model(images, questions, )
        else:
            with torch.no_grad():
                outputs = model(images, questions, )
        token_scores = (outputs["token_scores"])
        proxy_attention = (outputs["proxy_attention"])

        with torch.no_grad():
            token_target = (proxy_attention_to_target(proxy_attention))

        losses = grounding_loss(token_scores, token_target, )
        if training:
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.grounder.parameters(), max_norm=1.0, )
            optimizer.step()

        with torch.no_grad():
            t_iou = threshold_iou(token_scores, token_target, )
            t_dice = threshold_dice(token_scores, token_target, )
            k_iou = topk_iou(token_scores, token_target, )
            k_recall = topk_recall(token_scores, token_target, )
            selected_ratio = ((token_scores > PRED_THRESHOLD).float().mean())
            pseudo_target_ratio = (token_target.float().mean())
        batch_size = (images.size(0))

        totals["loss"] += (losses["total"].item() * batch_size)
        totals["bce"] += (losses["bce"].item() * batch_size)
        totals["dice_loss"] += (losses["dice_loss"].item() * batch_size)
        totals["focal"] += (losses["focal"].item() * batch_size)
        totals["sparse"] += (losses["sparse"].item() * batch_size)
        totals["threshold_iou"] += (t_iou.item() * batch_size)
        totals["threshold_dice"] += (t_dice.item() * batch_size)
        totals["topk_iou"] += (k_iou.item() * batch_size)
        totals["topk_recall"] += (k_recall.item() * batch_size)
        totals["selected_ratio"] += (selected_ratio.item() * batch_size)
        totals["pseudo_target_ratio"] += (pseudo_target_ratio.item() * batch_size)
        totals["samples"] += (batch_size)
    n = max(totals["samples"], 1, )
    metrics = {key: totals[key] / n for key in totals if key != "samples"}
    return metrics

def load_proxy_state_dict(checkpoint):
    if not isinstance(checkpoint, dict, ):
        return checkpoint
    for key in ("proxy_state_dict", "model_state_dict", "state_dict",):
        if key in checkpoint:
            return checkpoint[key]
    tensor_values = sum(isinstance(value, torch.Tensor, ) for value in checkpoint.values())
    if tensor_values >= max(1, int(0.8 * len(checkpoint)), ):
        return checkpoint
    raise RuntimeError("Could not identify proxy state_dict "
                       "inside proxy checkpoint.")

def main():
    print("\n"
          "==========================================")
    print("CausalSplit-VQA - PathVQA Grounding")
    print("Proxy-Supervised Question-Specific Grounding")
    print("BCE + Dice + Focal + Sparsity")
    print("==========================================\n")
    print("NOTE: IoU/Dice are proxy-alignment metrics, "
          "not GT localization metrics.")
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("PathVQA root:", PATHVQA_ROOT, )
    print("Proxy checkpoint:", PROXY_MODEL_PATH, )
    print("Grounding output:", GROUNDING_MODEL_PATH, )
    print("\nPseudo-grounding configuration:")
    print("Total spatial tokens :", NUM_PATCH_TOKENS, )
    print("Pseudo Top-K ratio   :", PSEUDO_TOPK_RATIO, )
    print("Pseudo Top-K tokens  :", PSEUDO_TOPK_TOKENS, )

    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError(f"\nPathVQA root does not exist:\n"
        f"{PATHVQA_ROOT}")
    if not PROXY_MODEL_PATH.exists():
        raise FileNotFoundError(f"\nProxy checkpoint not found:\n"
        f"{PROXY_MODEL_PATH}\n\n"
        f"Run 1a_train_proxy.py first.")

    print("\nLoading PathVQA DatasetDict...")
    dataset_dict = load_from_disk(str(PATHVQA_ROOT))
    print("Available splits:", list(dataset_dict.keys()), )
    train_dataset = PathVQADataset(dataset_dict=dataset_dict, split="train", transform=IMAGE_TRANSFORM, )
    val_dataset = PathVQADataset(dataset_dict=dataset_dict, split="validation", transform=IMAGE_TRANSFORM, )
    print("\nTrain samples:", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )

    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(), collate_fn=collate, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(), collate_fn=collate, )

    print("\nBuilding grounding model...")
    model = GroundingModel()
    proxy_checkpoint = torch.load(PROXY_MODEL_PATH, map_location="cpu", )
    proxy_state_dict = (load_proxy_state_dict(proxy_checkpoint))
    model.proxy.load_state_dict(proxy_state_dict, strict=True, )
    print("PathVQA proxy loaded successfully.")
    model.freeze_teacher_components()
    model = model.to(device)
    model.freeze_teacher_components()
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print("\nTrainable grounding parameters:", sum(p.numel() for p in trainable_parameters), )
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6, ))
    best_topk_iou = (-1.0)
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(NUM_EPOCHS):
        train_metrics = run_epoch(model, train_loader, device, optimizer=optimizer, )
        val_metrics = run_epoch(model, val_loader, device, optimizer=None, )
        scheduler.step(val_metrics["topk_iou"])
        current_lr = (optimizer.param_groups[0]["lr"])
        print("\n"
              "==========================================")
        print(f"Epoch "
        f"{epoch + 1}/"
        f"{NUM_EPOCHS}")
        print("------------------------------------------")
        print(f"Learning rate       : "
        f"{current_lr:.7f}")
        print(f"Train loss          : "
        f"{train_metrics['loss']:.4f}")
        print(f"Train BCE           : "
        f"{train_metrics['bce']:.4f}")
        print(f"Train Dice loss     : "
        f"{train_metrics['dice_loss']:.4f}")
        print(f"Train Focal loss    : "
        f"{train_metrics['focal']:.4f}")
        print(f"Train threshold IoU : "
        f"{train_metrics['threshold_iou']:.4f}")
        print(f"Train Top-K IoU     : "
        f"{train_metrics['topk_iou']:.4f}")
        print(f"Train Top-K recall  : "
        f"{train_metrics['topk_recall']:.4f}")
        print(f"Train sparsity      : "
        f"{train_metrics['sparse']:.4f}")
        print(f"Train selected ratio: "
        f"{train_metrics['selected_ratio']:.4f}")
        print(f"Train pseudo ratio  : "
        f"{train_metrics['pseudo_target_ratio']:.4f}")
        print("\nValidation")
        print("------------------------------------------")
        print(f"Val loss            : "
        f"{val_metrics['loss']:.4f}")
        print(f"Val BCE             : "
        f"{val_metrics['bce']:.4f}")
        print(f"Val Dice loss       : "
        f"{val_metrics['dice_loss']:.4f}")
        print(f"Val Focal loss      : "
        f"{val_metrics['focal']:.4f}")
        print(f"Val threshold IoU   : "
        f"{val_metrics['threshold_iou']:.4f}")
        print(f"Val threshold Dice  : "
        f"{val_metrics['threshold_dice']:.4f}")
        print(f"Val Top-K IoU       : "
        f"{val_metrics['topk_iou']:.4f}")
        print(f"Val Top-K recall    : "
        f"{val_metrics['topk_recall']:.4f}")
        print(f"Val sparsity        : "
        f"{val_metrics['sparse']:.4f}")
        print(f"Val selected ratio  : "
        f"{val_metrics['selected_ratio']:.4f}")
        print(f"Val pseudo ratio    : "
        f"{val_metrics['pseudo_target_ratio']:.4f}")

        if (val_metrics["topk_iou"] > best_topk_iou):
            best_topk_iou = (val_metrics["topk_iou"])
            best_epoch = (epoch + 1)
            epochs_without_improvement = 0
            torch.save(model.grounder.state_dict(), GROUNDING_MODEL_PATH, )
            torch.save({"dataset": "PathVQA", "epoch": best_epoch, "grounding_supervision": "proxy_attention_topk",
                "best_validation_topk_iou": float(best_topk_iou),
                "validation_threshold_iou": float(val_metrics["threshold_iou"]),
                "validation_threshold_dice": float(val_metrics["threshold_dice"]),
                "validation_topk_recall": float(val_metrics["topk_recall"]),
                "validation_selected_ratio": float(val_metrics["selected_ratio"]),
                "pseudo_topk_ratio": PSEUDO_TOPK_RATIO, "pseudo_topk_tokens": PSEUDO_TOPK_TOKENS,
                "grounder_state_dict": model.grounder.state_dict(), }, GROUNDING_META_PATH, )
            print("\n"
                  "*** Best proxy-supervised "
                  "grounding model saved! ***")
        else:
            epochs_without_improvement += 1
        print(f"\nBest validation Top-K IoU: "
        f"{best_topk_iou:.4f}")
        print(f"Best epoch               : "
        f"{best_epoch}")
        print(f"Early-stop counter       : "
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}")

        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            print(f"No Top-K IoU improvement "
            f"for "
            f"{EARLY_STOPPING_PATIENCE} epochs.")
            break
    print("\nLoading best grounding checkpoint...")
    model.grounder.load_state_dict(torch.load(GROUNDING_MODEL_PATH, map_location=device, ))
    model.eval()
    final_metrics = run_epoch(model, val_loader, device, optimizer=None, )
    print("\n"
          "==========================================")
    print("PATHVQA GROUNDING TRAINING FINISHED")
    print("==========================================")
    print(f"Best epoch               : "f"{best_epoch}")
    print(f"Best validation Top-K IoU: "f"{best_topk_iou:.4f}")
    print("\nFINAL VALIDATION")
    print("------------------------------------------")
    print(f"Val loss            : "f"{final_metrics['loss']:.4f}")
    print(f"Val BCE             : "f"{final_metrics['bce']:.4f}")
    print(f"Val Dice loss       : "f"{final_metrics['dice_loss']:.4f}")
    print(f"Val Focal loss      : "f"{final_metrics['focal']:.4f}")
    print(f"Val threshold IoU   : "f"{final_metrics['threshold_iou']:.4f}")
    print(f"Val threshold Dice  : "f"{final_metrics['threshold_dice']:.4f}")
    print(f"Val Top-K IoU       : "f"{final_metrics['topk_iou']:.4f}")
    print(f"Val Top-K recall    : "f"{final_metrics['topk_recall']:.4f}")
    print(f"Val sparsity        : "f"{final_metrics['sparse']:.4f}")
    print(f"Val selected ratio  : "f"{final_metrics['selected_ratio']:.4f}")
    print(f"Val pseudo ratio    : "f"{final_metrics['pseudo_target_ratio']:.4f}")
    print("\nIMPORTANT:")
    print("Top-K IoU, threshold IoU, Dice, and recall "
          "measure agreement with the frozen proxy attention.")
    print("They are not ground-truth localization metrics.")
    print("\nSaved grounding model:")
    print(GROUNDING_MODEL_PATH)
    print("\nSaved metadata:")
    print(GROUNDING_META_PATH)

if __name__ == "__main__":
    main()
