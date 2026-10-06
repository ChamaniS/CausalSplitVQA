import sys
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import json
import random
from collections import Counter
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = VQARAD_ROOT / "VQA_RAD Image Folder"
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]
SPLIT_INFO_PATH = (PROJECT_ROOT / "vqarad_single_split_seed42.json")

BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42
NUM_WORKERS = 0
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
# ------------------------------------------------------------
# GROUNDING SUPERVISION
# ------------------------------------------------------------
#
# VQA-RAD does NOT provide the SLAKE-style pixel-level
# grounding masks used by the original script.
#
# Therefore this VQA-RAD version creates weak anatomical
# pseudo-grounding targets from the image itself. The target is
# intentionally used ONLY for Stage-2 grounding training.
#
# Later Stage-3 counterfactual analysis determines whether the
# discovered evidence is actually causally relevant.
# ------------------------------------------------------------
PSEUDO_MASK_QUANTILE = 0.70
PSEUDO_MASK_MIN_FRACTION = 0.05

GROUNDING_MODEL_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced_vqarad.pth")
GROUNDING_META_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced_vqarad_meta.pth")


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
        raise RuntimeError(f"No VQA-RAD images found inside:\n{IMAGE_FOLDER}")
    return lookup


def load_closed_vqarad_records():
    json_path = find_vqarad_json()
    print("\nUsing VQA-RAD JSON:")
    print(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = None
        for key in ["data", "questions", "annotations", "records", "dataset", ]:
            if key in data and isinstance(data[key], list):
                rows = data[key]
                break
        if rows is None:
            raise RuntimeError("Could not locate the record list in the VQA-RAD JSON.")
    else:
        raise RuntimeError("Unexpected VQA-RAD JSON structure.")
    image_lookup = build_image_lookup()
    records = []
    for row in rows:
        image_name = first_available(row, ["image_name", "img_name", "image", "image_id", "img", ], )
        question = first_available(row, ["question", "Question", "query"], )
        answer = first_available(row, ["answer", "Answer", "label"], )
        if (image_name is None or question is None or answer is None):
            continue
        label = answer_to_label(answer)
        # Keep the same closed YES/NO task as Stage 1/1a.
        if label is None:
            continue
        basename = Path(str(image_name)).name.lower()
        image_path = image_lookup.get(basename, None, )
        if image_path is None:
            stem = Path(basename).stem.lower()
            matches = [p for key, p in image_lookup.items() if Path(key).stem.lower() == stem]
            if matches:
                image_path = matches[0]
        if image_path is None:
            continue
        records.append({"image_name": basename, "image_path": str(image_path), "question": str(question),
                        "answer": "yes" if label == 1 else "no", "label": int(label), })
    return records


def load_fixed_single_split_records():
    if not SPLIT_INFO_PATH.exists():
        raise FileNotFoundError(f"Stage-1 split file not found:\n"
                                f"{SPLIT_INFO_PATH}")
    with open(SPLIT_INFO_PATH, "r", encoding="utf-8", ) as f:
        split_info = json.load(f)
    records = load_closed_vqarad_records()
    train_images = set(str(x).lower() for x in split_info["train_images"])
    val_images = set(str(x).lower() for x in split_info["val_images"])
    test_images = set(str(x).lower() for x in split_info["test_images"])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [r for r in records if r["image_name"] in train_images]
    val_records = [r for r in records if r["image_name"] in val_images]
    test_records = [r for r in records if r["image_name"] in test_images]
    print("\nUsing EXACT Stage-1 fixed image split.")
    for name, subset in [("Train", train_records), ("Validation", val_records), ("Test", test_records), ]:
        counts = Counter(r["label"] for r in subset)
        print(f"{name:<10}: "
              f"N={len(subset)} | "
              f"NO={counts[0]} | YES={counts[1]}")
    return train_records, val_records, test_records


def make_weak_anatomical_mask(image_tensor):
    """
    Build a weak image-derived foreground/anatomical mask.
    image_tensor:
        unnormalized RGB tensor [3,H,W] in [0,1]
    This is NOT a manual lesion/anatomy annotation.
    It is only weak supervision for candidate evidence discovery.
    The later counterfactual stage is what tests causal relevance.
    """
    gray = image_tensor.mean(dim=0, keepdim=True)
    # Suppress almost-black borders/background.
    non_background = (gray > 0.03).float()
    # Local image structure.
    local_mean = F.avg_pool2d(gray.unsqueeze(0), kernel_size=15, stride=1, padding=7, ).squeeze(0)
    structure = torch.abs(gray - local_mean)
    valid_values = structure[non_background.bool()]
    if valid_values.numel() > 0:
        threshold = torch.quantile(valid_values, PSEUDO_MASK_QUANTILE, )
    else:
        threshold = torch.tensor(0.0, dtype=structure.dtype, )
    mask = ((structure >= threshold).float() * non_background)
    # Add a small amount of the anatomical foreground so that
    # homogeneous but potentially relevant areas are not lost.
    if mask.mean().item() < PSEUDO_MASK_MIN_FRACTION:
        mask = non_background
    # Mild spatial smoothing.
    mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=9, stride=1, padding=4, ).squeeze(0)
    return mask.clamp(0.0, 1.0)


class VQARadGroundingDataset(Dataset):
    def __init__(self, records, augment=False, ):
        self.records = records
        self.augment = augment
        self.resize = transforms.Resize((224, 224))
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.resize(image)
        image_tensor = transforms.functional.to_tensor(image)
        # Weak target is generated BEFORE normalization.
        mask = make_weak_anatomical_mask(image_tensor)
        # Keep geometry unchanged because the grounding target
        # must stay aligned with the image.
        normalized_image = self.normalize(image_tensor)
        return {"image": normalized_image, "mask": mask, "question": row["question"],
                "grounding_labels": ["weak_image_evidence"], "img_name": row["image_name"],
                "label": torch.tensor(row["label"], dtype=torch.long, ), }


def collate(batch):
    images = torch.stack([x["image"] for x in batch])
    masks = torch.stack([x["mask"] for x in batch])
    questions = [x["question"] for x in batch]
    grounding_labels = [x["grounding_labels"] for x in batch]
    img_names = [x["img_name"] for x in batch]
    return {"image": images, "mask": masks, "question": questions, "grounding_labels": grounding_labels,
            "img_name": img_names}


# ============================================================
# ENHANCED QUESTION-GUIDED GROUNDER
# ============================================================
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
        # visual
        # question
        # visual * question
        # |visual - question|
        #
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
        visual_hidden = (self.visual_projection(visual_tokens))
        visual_hidden = (self.visual_norm(visual_hidden))
        question_hidden = (self.question_projection(question_embedding))
        question_hidden = (self.question_norm(question_hidden))
        # [B,H] -> [B,1,H]
        question_expanded = (question_hidden.unsqueeze(1))
        gate = (self.question_gate(question_hidden).unsqueeze(1))
        gated_visual = (visual_hidden * gate)
        multiplicative = (gated_visual * question_expanded)
        difference = torch.abs(gated_visual - question_expanded)
        question_repeated = (question_expanded.expand_as(gated_visual))
        fused = torch.cat([gated_visual, question_repeated, multiplicative, difference], dim=-1)
        logits = (self.fusion(fused).squeeze(-1))
        token_scores = torch.sigmoid(logits)
        return token_scores


class GroundingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True)
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        self.grounder = EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim,
                                                        question_dim=self.question_encoder.dim, hidden_dim=256,
                                                        dropout=0.10)

    def forward(self, images, questions):
        device = images.device
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device))
        if visual_tokens.size(1) == 197:
            visual_tokens = visual_tokens[:, 1:, :]
        elif visual_tokens.size(1) != 196:
            raise ValueError(f"Expected 196 or 197 ViT tokens, "
                             f"got {visual_tokens.size(1)}.")
        token_scores = (self.grounder(visual_tokens, question_embedding))
        return token_scores


def mask_to_token_target(masks, num_tokens):
    grid_size = int(math.sqrt(num_tokens))
    if (grid_size * grid_size != num_tokens):
        raise ValueError(f"{num_tokens} tokens cannot "
                         f"form a square grid.")
    target = F.adaptive_avg_pool2d(masks.float(), output_size=(grid_size, grid_size))
    # [B,1,14,14] -> [B,196]
    target = target.view(masks.size(0), -1)
    return target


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
    weight_map = (1.0 + (positive_weight - 1.0) * target)
    bce = F.binary_cross_entropy(prediction, target, weight=weight_map)
    return (bce, positive_weight)


def focal_loss(prediction, target, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, eps=1e-6):
    """
    Focal loss emphasizes tokens that are currently difficult
    for the grounding model.
    This is useful because the relevant anatomical region
    usually occupies only a small subset of the 196 tokens.
    """
    prediction = torch.clamp(prediction, min=eps, max=1.0 - eps)
    bce = F.binary_cross_entropy(prediction, target, reduction="none")
    pt = (target * prediction + (1.0 - target) * (1.0 - prediction))
    alpha_t = (alpha * target + (1.0 - alpha) * (1.0 - target))
    focal_weight = (alpha_t * (1.0 - pt) ** gamma)
    loss = (focal_weight * bce)
    return loss.mean()


def dice_loss(prediction, target, eps=1e-6):
    intersection = (prediction * target).sum(dim=1)
    denominator = (prediction.sum(dim=1) + target.sum(dim=1))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return (1.0 - dice).mean()


def sparsity_loss(token_scores):
    """
    Mildly discourages the model from assigning high
    relevance scores everywhere.
    Weight is intentionally small because overly strong
    sparsity was reducing grounding recall.
    """
    return token_scores.mean()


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
    K is taken from the number of ground-truth relevant
    tokens.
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
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    print("\n==========================================")
    print("CausalSplit-VQA - VQA-RAD Stage 2")
    print("Question-Guided Evidence Discovery")
    print("Weakly Supervised VQA-RAD Grounding")
    print("==========================================\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading VQA-RAD grounding datasets...")
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"IMAGE_FOLDER not found:\n{IMAGE_FOLDER}")
    (train_records, val_records, test_records,) = load_fixed_single_split_records()
    train_dataset = VQARadGroundingDataset(train_records, augment=False, )
    val_dataset = VQARadGroundingDataset(val_records, augment=False, )
    # Created for consistency with the pipeline.
    # It is NOT used for model selection.
    test_dataset = VQARadGroundingDataset(test_records, augment=False, )
    print("\nGrounding sample counts:")
    print("Train samples     :", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )
    print("Test samples      :", len(test_dataset), )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            collate_fn=collate)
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

        if (val_metrics["topk_iou"] > best_topk_iou):
            best_topk_iou = (val_metrics["topk_iou"])
            best_epoch = (epoch + 1)
            epochs_without_improvement = 0
            torch.save(model.grounder.state_dict(), GROUNDING_MODEL_PATH)
            torch.save({"grounder_state_dict": model.grounder.state_dict(), "best_epoch": best_epoch,
                        "best_val_topk_iou": best_topk_iou, "dataset": "VQA-RAD", "split_file": str(SPLIT_INFO_PATH),
                        "supervision": "weak_image_derived_pseudo_mask", "pred_threshold": PRED_THRESHOLD,
                        "gt_threshold": GT_THRESHOLD, "pseudo_mask_quantile": PSEUDO_MASK_QUANTILE, },
                       GROUNDING_META_PATH)
            print("\n*** Best enhanced grounding model saved! ***")
        else:
            epochs_without_improvement += 1

        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            print(f"No Top-K IoU improvement for "
                  f"{EARLY_STOPPING_PATIENCE} epochs.")
            break

    print("\n==========================================")
    print("VQA-RAD GROUNDING TRAINING FINISHED")
    print("==========================================")
    print(f"Best epoch               : "
          f"{best_epoch}")
    print(f"Best validation Top-K IoU: "
          f"{best_topk_iou:.4f}")
    print("\nSaved model:")
    print(GROUNDING_MODEL_PATH)
    print("\nSaved metadata:")
    print(GROUNDING_META_PATH)


if __name__ == "__main__":
    main()
