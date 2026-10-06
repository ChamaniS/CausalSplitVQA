import sys
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

SLAKE_ROOT = r"C:\Users\csj5\Projects\Data\Slake\SLAKE"
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LAMBDA_BCE = 1.0
LAMBDA_DICE = 1.0
LAMBDA_FOCAL = 0.50
LAMBDA_SPARSE = 0.01
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0
PRED_THRESHOLD = 0.35
GT_THRESHOLD = 0.10
MAX_POS_WEIGHT = 10.0
EARLY_STOPPING_PATIENCE = 8

GROUNDING_MODEL_PATH = PROJECT_ROOT / "grounding_question_specific_enhanced.pth"


def collate(batch):
    images = torch.stack([x["image"] for x in batch])
    masks = torch.stack([x["mask"] for x in batch])
    questions = [x["question"] for x in batch]
    grounding_labels = [x["grounding_labels"] for x in batch]
    img_names = [x["img_name"] for x in batch]
    return {"image": images, "mask": masks, "question": questions, "grounding_labels": grounding_labels,
        "img_name": img_names}


class EnhancedQuestionGuidedGrounding(nn.Module):
    """
    Stronger question-conditioned grounding.
    For each visual token z_i and question embedding q:
        v_i = visual projection
        q_h = question projection
    Then combine:
        v_i
        q_h
        v_i * q_h
        |v_i - q_h|
    The multiplicative interaction explicitly measures
    question-token compatibility.
    Output:
        one relevance probability per visual token.
    """

    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        # ----------------------------------------------------
        # Gating network
        #
        # Allows the question to determine which visual
        # feature dimensions should be emphasized.
        # ----------------------------------------------------
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        # ----------------------------------------------------
        # Fusion network
        #
        # Inputs:
        #
        # visual question
        # visual * question
        # |visual - question|
        # Total = hidden_dim * 4
        # ----------------------------------------------------
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim // 2, 1))

    def forward(self, visual_tokens, question_embedding):
        # visual_tokens:
        # [B, N, visual_dim]
        # question_embedding:
        # [B, question_dim]

        # PROJECT VISUAL TOKENS

        visual_hidden = (self.visual_projection(visual_tokens))
        visual_hidden = (self.visual_norm(visual_hidden))
        # PROJECT QUESTION
        question_hidden = (self.question_projection(question_embedding))
        question_hidden = (self.question_norm(question_hidden))
        # [B,H] -> [B,1,H]
        question_expanded = (question_hidden.unsqueeze(1))
        # QUESTION GATING
        gate = (self.question_gate(question_hidden).unsqueeze(1))
        gated_visual = (visual_hidden * gate)
        # EXPLICIT QUESTION-VISUAL INTERACTIONS
        multiplicative = (gated_visual * question_expanded)
        difference = torch.abs(gated_visual - question_expanded)
        # Repeat q across token dimension automatically
        question_repeated = (question_expanded.expand_as(gated_visual))
        # FUSION
        fused = torch.cat([gated_visual, question_repeated, multiplicative, difference], dim=-1)
        logits = (self.fusion(fused).squeeze(-1))
        token_scores = torch.sigmoid(logits)
        return token_scores


# COMPLETE GROUNDING MODEL
class GroundingModel(nn.Module):
    def __init__(self):
        super().__init__()
        # ----------------------------------------------------
        # Frozen ViT
        # ----------------------------------------------------
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True)
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        # ----------------------------------------------------
        # NEW enhanced grounder
        # ----------------------------------------------------
        self.grounder = EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim, hidden_dim=256, dropout=0.10)

    def forward(self, images, questions):
        device = images.device
        # FROZEN ENCODERS
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device))
        # QUESTION-GUIDED GROUNDING
        token_scores = (self.grounder(visual_tokens, question_embedding))
        return token_scores


# PIXEL MASK -> TOKEN TARGET
def mask_to_token_target(masks, num_tokens):
    grid_size = int(math.sqrt(num_tokens))
    if (grid_size * grid_size != num_tokens):
        raise ValueError(f"{num_tokens} tokens cannot "f"form a square grid.")
    # --------------------------------------------------------
    # Measure the fraction of annotated anatomy occupying
    # each ViT patch.
    # --------------------------------------------------------
    target = F.adaptive_avg_pool2d(masks.float(), output_size=(grid_size, grid_size))
    # [B,1,14,14] -> [B,196]
    target = target.view(masks.size(0), -1)
    return target


# BALANCED BCE LOSS
def balanced_bce_loss(prediction, target, eps=1e-6):
    positive_binary = (target > GT_THRESHOLD).float()
    positive_count = (positive_binary.sum())
    total_count = (positive_binary.numel())
    negative_count = (total_count - positive_count)
    if positive_count.item() > 0:
        positive_weight = (negative_count / (positive_count + eps))
    else:
        positive_weight = torch.tensor(1.0, device=prediction.device)
    positive_weight = torch.clamp(positive_weight, min=1.0, max=MAX_POS_WEIGHT)
    # --------------------------------------------------------
    # Weighted positive regions
    # --------------------------------------------------------
    weight_map = (1.0 + (positive_weight - 1.0) * target)
    bce = F.binary_cross_entropy(prediction, target, weight=weight_map)
    return (bce, positive_weight)


# FOCAL LOSS
def focal_loss(prediction, target, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, eps=1e-6):
    """
    Focal loss emphasizes tokens that are currently difficult for the grounding model.
    This is useful because the relevant anatomical region usually occupies only a small subset of the 196 tokens.
    """
    prediction = torch.clamp(prediction, min=eps, max=1.0 - eps)
    # --------------------------------------------------------
    # Element-wise BCE
    # --------------------------------------------------------
    bce = F.binary_cross_entropy(prediction, target, reduction="none")
    # --------------------------------------------------------
    # Probability assigned to the correct target
    # Supports the soft token targets produced by average
    # pooling of the original mask.
    # --------------------------------------------------------
    pt = (target * prediction + (1.0 - target) * (1.0 - prediction))
    # --------------------------------------------------------
    # Alpha weighting
    # --------------------------------------------------------
    alpha_t = (alpha * target + (1.0 - alpha) * (1.0 - target))
    focal_weight = (alpha_t * (1.0 - pt) ** gamma)
    loss = (focal_weight * bce)
    return loss.mean()


# DICE LOSS
def dice_loss(prediction, target, eps=1e-6):
    intersection = (prediction * target).sum(dim=1)
    denominator = (prediction.sum(dim=1) + target.sum(dim=1))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return (1.0 - dice).mean()


# SPARSITY LOSS
def sparsity_loss(token_scores):
    """
    Mildly discourages the model from assigning high relevance scores everywhere.
    Weight is intentionally small because overly strong sparsity was reducing grounding recall.
    """
    return token_scores.mean()


# TOTAL GROUNDING LOSS
def grounding_loss(token_scores, token_target):
    bce, pos_weight = (balanced_bce_loss(token_scores, token_target))
    dice = dice_loss(token_scores, token_target)
    focal = focal_loss(token_scores, token_target)
    sparse = sparsity_loss(token_scores)
    total = (LAMBDA_BCE * bce + LAMBDA_DICE * dice + LAMBDA_FOCAL * focal + LAMBDA_SPARSE * sparse)
    return {"total": total, "bce": bce, "dice_loss": dice, "focal": focal, "sparse": sparse, "pos_weight": pos_weight}


def threshold_iou(token_scores, token_target, eps=1e-6):
    pred = (token_scores > PRED_THRESHOLD).float()
    target = (token_target > GT_THRESHOLD).float()
    intersection = (pred * target).sum(dim=1)
    union = ((pred + target) > 0).float().sum(dim=1)
    iou = (intersection + eps) / (union + eps)
    return iou.mean()


def threshold_dice(token_scores, token_target, eps=1e-6):
    pred = (token_scores > PRED_THRESHOLD).float()
    target = (token_target > GT_THRESHOLD).float()
    intersection = (pred * target).sum(dim=1)
    dice = (2.0 * intersection + eps) / (pred.sum(dim=1) + target.sum(dim=1) + eps)
    return dice.mean()


def topk_iou(token_scores, token_target, eps=1e-6):
    """
    Evaluation only.
    K is taken from the number of ground-truth relevant tokens.
    No ground-truth K is used during real inference.
    """
    target_binary = (token_target > GT_THRESHOLD).float()
    batch_ious = []
    for b in range(token_scores.size(0)):
        k = int(target_binary[b].sum().item())
        if k <= 0:
            continue
        k = min(k, token_scores.size(1))
        top_indices = torch.topk(token_scores[b], k=k, largest=True).indices
        prediction = torch.zeros_like(token_scores[b])
        prediction[top_indices] = 1.0
        target = (target_binary[b])
        intersection = (prediction * target).sum()
        union = ((prediction + target) > 0).float().sum()
        iou = (intersection + eps) / (union + eps)
        batch_ious.append(iou)
    if len(batch_ious) == 0:
        return torch.tensor(0.0, device=token_scores.device)
    return torch.stack(batch_ious).mean()


def topk_recall(token_scores, token_target, eps=1e-6):
    target_binary = (token_target > GT_THRESHOLD).float()
    recalls = []
    for b in range(token_scores.size(0)):
        k = int(target_binary[b].sum().item())
        if k <= 0:
            continue
        k = min(k, token_scores.size(1))
        indices = torch.topk(token_scores[b], k=k).indices
        prediction = torch.zeros_like(token_scores[b])
        prediction[indices] = 1.0
        true_positive = (prediction * target_binary[b]).sum()
        recall = (true_positive + eps) / (target_binary[b].sum() + eps)
        recalls.append(recall)
    if len(recalls) == 0:
        return torch.tensor(0.0, device=token_scores.device)
    return torch.stack(recalls).mean()


def run_epoch(model, dataloader, device, optimizer=None):
    training = (optimizer is not None)
    if training:
        model.train()
    else:
        model.eval()
    totals = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0, "focal": 0.0, "sparse": 0.0, "threshold_iou": 0.0,
        "threshold_dice": 0.0, "topk_iou": 0.0, "topk_recall": 0.0, "selected_ratio": 0.0, "samples": 0}
    for batch in dataloader:
        images = (batch["image"].to(device))
        masks = (batch["mask"].to(device))
        questions = (batch["question"])
        if training:
            token_scores = model(images, questions)
        else:
            with torch.no_grad():
                token_scores = model(images, questions)
        token_target = mask_to_token_target(masks, token_scores.size(1))
        losses = grounding_loss(token_scores, token_target)

        if training:
            optimizer.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()

        with torch.no_grad():
            t_iou = threshold_iou(token_scores, token_target)
            t_dice = threshold_dice(token_scores, token_target)
            k_iou = topk_iou(token_scores, token_target)
            k_recall = topk_recall(token_scores, token_target)
            selected_ratio = ((token_scores > PRED_THRESHOLD).float().mean())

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
        totals["samples"] += (batch_size)
    n = totals["samples"]
    metrics = {key: totals[key] / n for key in totals if key != "samples"}
    return metrics


def main():
    print("\n==========================================")
    print("causalsplit - Enhanced Step 3")
    print("Question-Specific Sparse Token Grounding")
    print("Enhanced Fusion + Focal Loss")
    print("==========================================\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    train_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="train", english_only=True, closed_only=True,
        grounding_only=True)
    val_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True,
        grounding_only=True)
    print("\nTrain samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate)

    model = (GroundingModel().to(device))
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    number_trainable = sum(p.numel() for p in trainable_parameters)
    print("\nTrainable grounding parameters:", number_trainable)
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6))
    best_topk_iou = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(NUM_EPOCHS):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        val_metrics = run_epoch(model, val_loader, device, optimizer=None)
        scheduler.step(val_metrics["topk_iou"])
        current_lr = (optimizer.param_groups[0]["lr"])
        print("\n==========================================")
        print(f"Epoch " f"{epoch + 1}/"f"{NUM_EPOCHS}")
        print("------------------------------------------")
        print(f"Learning rate       : "f"{current_lr:.7f}")
        print(f"Train loss          : "f"{train_metrics['loss']:.4f}")
        print(f"Train BCE           : "f"{train_metrics['bce']:.4f}")
        print(f"Train Dice loss     : "f"{train_metrics['dice_loss']:.4f}")
        print(f"Train Focal loss    : "f"{train_metrics['focal']:.4f}")
        print(f"Train threshold IoU : " f"{train_metrics['threshold_iou']:.4f}")
        print(f"Train Top-K IoU     : "f"{train_metrics['topk_iou']:.4f}")
        print(f"Train Top-K recall  : "f"{train_metrics['topk_recall']:.4f}")
        print(f"Train sparsity      : "f"{train_metrics['sparse']:.4f}")
        print(f"Train selected ratio: "f"{train_metrics['selected_ratio']:.4f}")
        print("\nValidation")
        print("------------------------------------------")
        print(f"Val loss            : "f"{val_metrics['loss']:.4f}")
        print(f"Val BCE             : "f"{val_metrics['bce']:.4f}")
        print(f"Val Dice loss       : "f"{val_metrics['dice_loss']:.4f}")
        print(f"Val Focal loss      : "f"{val_metrics['focal']:.4f}")
        print(f"Val threshold IoU   : "f"{val_metrics['threshold_iou']:.4f}")
        print(f"Val threshold Dice  : "f"{val_metrics['threshold_dice']:.4f}")
        print(f"Val Top-K IoU       : " f"{val_metrics['topk_iou']:.4f}")
        print(f"Val Top-K recall    : "f"{val_metrics['topk_recall']:.4f}")
        print(f"Val sparsity        : " f"{val_metrics['sparse']:.4f}")
        print(f"Val selected ratio  : "f"{val_metrics['selected_ratio']:.4f}")

        if (val_metrics["topk_iou"] > best_topk_iou):
            best_topk_iou = (val_metrics["topk_iou"])
            best_epoch = (epoch + 1)
            epochs_without_improvement = 0
            torch.save(model.grounder.state_dict(), GROUNDING_MODEL_PATH)
            print("\n*** Best enhanced grounding model saved! ***")
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            print(f"No Top-K IoU improvement for "f"{EARLY_STOPPING_PATIENCE} epochs.")
            break
    print("\n==========================================")
    print("ENHANCED GROUNDING TRAINING FINISHED")
    print("==========================================")
    print(f"Best epoch               : "f"{best_epoch}")
    print(f"Best validation Top-K IoU: " f"{best_topk_iou:.4f}")
    print("\nSaved model:")
    print(GROUNDING_MODEL_PATH)


if __name__ == "__main__":
    main()
