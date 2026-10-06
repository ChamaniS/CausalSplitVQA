import sys
import math
import random
from pathlib import Path
from collections import defaultdict
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import json
from collections import Counter
from causalsplit.models import FrozenQuestionEncoder

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = VQARAD_ROOT / "VQA_RAD Image Folder"
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]
SPLIT_INFO_PATH = (PROJECT_ROOT / "vqarad_single_split_seed42.json")
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
GROUNDING_MODEL_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced_vqarad.pth")
OUTPUT_DIR = (PROJECT_ROOT / "grounding_vqarad_visualizations")
CANDIDATE_K = 12
NUM_RANDOM_IMAGES = 12
GT_THRESHOLD = 0.10
IMAGE_SIZE = 224
RANDOM_SEED = 42
PSEUDO_MASK_QUANTILE = 0.70
PSEUDO_MASK_MIN_FRACTION = 0.05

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

def load_fixed_validation_records():
    if not SPLIT_INFO_PATH.exists():
        raise FileNotFoundError(f"Stage-1 split file not found:\n{SPLIT_INFO_PATH}")
    with open(SPLIT_INFO_PATH, "r", encoding="utf-8", ) as f:
        split_info = json.load(f)
    validation_images = set(str(x).lower() for x in split_info["val_images"])
    all_records = load_closed_vqarad_records()
    validation_records = [row for row in all_records if row["image_name"] in validation_images]
    counts = Counter(row["label"] for row in validation_records)
    print("\nUsing EXACT Stage-1 validation split:")
    print(f"Validation images : {len(validation_images)}")
    print(f"Validation QA     : {len(validation_records)}")
    print(f"NO={counts[0]} | YES={counts[1]}")
    return validation_records

def make_weak_anatomical_mask(image_tensor):
    """
    Same weak image-derived pseudo-mask used in
    3_train_grounding_vqarad_single_split.py.
    IMPORTANT:
        This is NOT manual VQA-RAD grounding ground truth.
    """
    gray = image_tensor.mean(dim=0, keepdim=True, )
    non_background = (gray > 0.03).float()
    local_mean = F.avg_pool2d(gray.unsqueeze(0), kernel_size=15, stride=1, padding=7, ).squeeze(0)
    structure = torch.abs(gray - local_mean)
    valid_values = structure[non_background.bool()]
    if valid_values.numel() > 0:
        threshold = torch.quantile(valid_values, PSEUDO_MASK_QUANTILE, )
    else:
        threshold = torch.tensor(0.0, dtype=structure.dtype, )
    mask = ((structure >= threshold).float() * non_background)
    if mask.mean().item() < PSEUDO_MASK_MIN_FRACTION:
        mask = non_background
    mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=9, stride=1, padding=4, ).squeeze(0)
    return mask.clamp(0.0, 1.0, )

class VQARadGroundingVisualizationDataset(Dataset):
    def __init__(self, records, ):
        self.records = records
        self.resize = transforms.Resize((224, 224))
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], )
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.resize(image)
        image_tensor = transforms.functional.to_tensor(image)
        weak_mask = make_weak_anatomical_mask(image_tensor)
        normalized_image = self.normalize(image_tensor)
        return {"image": normalized_image, "mask": weak_mask, "question": row["question"], "answer": row["answer"],
            "grounding_labels": ["weak image-derived target"], "img_name": row["image_name"], }

def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "mask": torch.stack([sample["mask"] for sample in batch]), "question": [sample["question"] for sample in batch],
        "answer": [sample["answer"] for sample in batch],
        "grounding_labels": [sample["grounding_labels"] for sample in batch],
        "img_name": [sample["img_name"] for sample in batch]}
# ============================================================
# FROZEN PRETRAINED VIT
#
# IMPORTANT:
#
# This is the Script-2 behavior:
#
#     pretrained=True
#
# timm downloads the pretrained weights automatically the
# first time they are required and then uses the cached copy.
# ============================================================
class FrozenVisionEncoder(nn.Module):
    def __init__(self, name="vit_small_patch16_224", pretrained=True):
        super().__init__()
        print("Loading vision encoder:", name)
        print("Using timm pretrained weights:", pretrained)
        # ====================================================
        # CREATE PRETRAINED VIT
        #
        # pretrained=True causes timm to download pretrained
        # weights if they are not already cached.
        # ====================================================
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        # ====================================================
        # FREEZE VIT
        # ====================================================
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()
        # ViT-S/16 feature dimension = 384
        self.dim = (self.backbone.num_features)
        print("Vision encoder dimension:", self.dim)
    @torch.no_grad()

    def forward(self, images):
        self.backbone.eval()
        # ----------------------------------------------------
        # For ViT-S/16 @ 224x224:
        #
        # output normally:
        #
        # [B, 197, 384]
        #
        # =
        # 1 CLS token
        # +
        # 196 patch tokens
        # ----------------------------------------------------
        features = (self.backbone.forward_features(images))
        return features
# ============================================================
# ENHANCED QUESTION-GUIDED GROUNDING
#
# IMPORTANT:
#
# This architecture must remain EXACTLY the same as the
# architecture used to train:
#
# grounding_question_specific_enhanced.pth
# ============================================================
class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        # ====================================================
        # MULTIMODAL FUSION
        #
        # Components:
        #
        # 1. gated visual feature
        # 2. question feature
        # 3. visual * question
        # 4. |visual - question|
        #
        # Linear layers:
        #
        # fusion.0
        # fusion.3
        # fusion.6
        # ====================================================
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

    def forward(self, visual_tokens, question_embedding):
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
        # ====================================================
        # ACTUAL GROUNDING OUTPUT
        #
        # One value [0,1] for each spatial patch token.
        #
        # Expected:
        #
        # [B,196]
        # ====================================================
        token_scores = torch.sigmoid(logits)
        return token_scores
# ============================================================
# COMPLETE GROUNDING MODEL
# ============================================================
class GroundingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True))
        self.question_encoder = (FrozenQuestionEncoder(name=DISTILBERT_MODEL_NAME))
        self.grounder = (
            EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                hidden_dim=256, dropout=0.10))

    def forward(self, images, questions):
        device = images.device
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            num_visual_tokens = (visual_tokens.size(1))
            grid_size = int(math.sqrt(num_visual_tokens))
            if (grid_size * grid_size != num_visual_tokens):
                patch_token_count = (num_visual_tokens - 1)
                patch_grid_size = int(math.sqrt(patch_token_count))
                if (patch_grid_size * patch_grid_size == patch_token_count):
                    visual_tokens = (visual_tokens[:, 1:, :])
                else:
                    raise ValueError(f"Unexpected ViT output: "
                    f"{num_visual_tokens} tokens.")
            question_embedding = (self.question_encoder(questions, device))
        token_scores = (self.grounder(visual_tokens, question_embedding))
        return token_scores

def ensure_patch_scores(token_scores):
    num_tokens = (token_scores.numel())
    grid_size = int(math.sqrt(num_tokens))
    if (grid_size * grid_size == num_tokens):
        return token_scores
    if num_tokens > 1:
        patch_tokens = (num_tokens - 1)
        patch_grid_size = int(math.sqrt(patch_tokens))
        if (patch_grid_size * patch_grid_size == patch_tokens):
            return token_scores[1:]
    raise ValueError(f"Cannot convert "
    f"{num_tokens} token scores "
    f"into a spatial grid.")

def mask_to_token_grid(masks, num_tokens):
    grid_size = int(math.sqrt(num_tokens))
    if (grid_size * grid_size != num_tokens):
        raise ValueError(f"{num_tokens} tokens "
        f"cannot form square grid.")
    # 224 x 224
    # ->
    # 14 x 14
    target = F.adaptive_avg_pool2d(masks.float(), output_size=(grid_size, grid_size))
    return target.squeeze(1)

def scores_to_grid(scores):
    if scores.dim() == 1:
        scores = (scores.unsqueeze(0))
    num_tokens = (scores.shape[-1])
    grid_size = int(math.sqrt(num_tokens))
    if (grid_size * grid_size == num_tokens):
        return scores.reshape(scores.size(0), grid_size, grid_size)
    if num_tokens > 1:
        patch_tokens = (num_tokens - 1)
        patch_grid_size = int(math.sqrt(patch_tokens))
        if (patch_grid_size * patch_grid_size == patch_tokens):
            scores = (scores[:, 1:])
            return scores.reshape(scores.size(0), patch_grid_size, patch_grid_size)
    raise ValueError(f"{num_tokens} token scores "
    f"cannot form square grid.")

def create_topk_mask(token_scores, k):
    token_scores = (ensure_patch_scores(token_scores))
    k = min(max(int(k), 1), token_scores.numel())
    indices = torch.topk(token_scores, k=k, largest=True).indices
    result = torch.zeros_like(token_scores)
    result[indices] = 1.0
    return result

def upsample_grid(grid, mode="nearest"):
    if grid.dim() == 2:
        grid = (grid.unsqueeze(0).unsqueeze(0))
    elif grid.dim() == 3:
        grid = (grid.unsqueeze(1))
    if mode == "bilinear":
        result = F.interpolate(grid.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    else:
        result = F.interpolate(grid.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")
    return result.squeeze()

def unnormalize(image):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = (image.detach().cpu() * std + mean)
    image = torch.clamp(image, 0, 1)
    return (image.permute(1, 2, 0).numpy())

def binary_iou(prediction, target, eps=1e-6):
    target = target.to(prediction.device)
    prediction = (prediction.float())
    target = (target.float())
    intersection = (prediction * target).sum()
    union = ((prediction + target) > 0).float().sum()
    return ((intersection + eps) / (union + eps)).item()

def binary_dice(prediction, target, eps=1e-6):
    target = target.to(prediction.device)
    prediction = (prediction.float())
    target = (target.float())
    intersection = (prediction * target).sum()
    return ((2.0 * intersection + eps) / (prediction.sum() + target.sum() + eps)).item()

def anatomy_to_text(anatomy):
    if anatomy is None:
        return "None"
    if isinstance(anatomy, (list, tuple)):
        if len(anatomy) == 0:
            return "None"
        return ", ".join(str(x) for x in anatomy)
    return str(anatomy)

def visualize_sample(image, mask, question, answer, anatomy, img_name, token_scores, sample_number):
    token_scores = (ensure_patch_scores(token_scores))
    num_tokens = (token_scores.numel())
    grid_size = int(math.sqrt(num_tokens))
    if (grid_size * grid_size != num_tokens):
        raise ValueError("Grounding scores are not spatial.")
    image_np = (unnormalize(image))
    predicted_grid = (scores_to_grid(token_scores.unsqueeze(0))[0])
    gt_grid = (mask_to_token_grid(mask.unsqueeze(0), num_tokens)[0])
    gt_binary = (gt_grid > GT_THRESHOLD).float().to(token_scores.device)
    gt_k = int(gt_binary.sum().item())
    diagnostic_mask = (create_topk_mask(token_scores, max(gt_k, 1)))
    diagnostic_grid = (diagnostic_mask.reshape(grid_size, grid_size))
    diagnostic_iou = (binary_iou(diagnostic_grid, gt_binary))
    diagnostic_dice = (binary_dice(diagnostic_grid, gt_binary))
    candidate_mask = (create_topk_mask(token_scores, CANDIDATE_K))
    candidate_grid = (candidate_mask.reshape(grid_size, grid_size))
    candidate_iou = (binary_iou(candidate_grid, gt_binary))
    candidate_dice = (binary_dice(candidate_grid, gt_binary))
    gt_overlay = (upsample_grid(gt_binary, mode="nearest").detach().cpu().numpy())
    candidate_overlay = (upsample_grid(candidate_grid, mode="nearest").detach().cpu().numpy())
    anatomy_text = (anatomy_to_text(anatomy))
    fig, axes = plt.subplots(1, 6, figsize=(23, 4.7))
    axes[0].imshow(image_np)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    axes[1].imshow(image_np)
    axes[1].imshow(gt_overlay, alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("Weak Image-Derived\nPseudo-Region")
    axes[1].axis("off")
    axes[2].imshow(gt_binary.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1)
    axes[2].set_title(f"Weak Pseudo-Token Map\n"
    f"K={gt_k}")
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    prediction_image = (axes[3].imshow(predicted_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1))
    axes[3].set_title("Predicted Relevance\n14 × 14")
    axes[3].set_xticks([])
    axes[3].set_yticks([])
    fig.colorbar(prediction_image, ax=axes[3], fraction=0.046, pad=0.04)
    axes[4].imshow(diagnostic_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1)
    axes[4].set_title(f"Diagnostic Top-{max(gt_k, 1)}\n"
    f"IoU={diagnostic_iou:.3f}, "
    f"Dice={diagnostic_dice:.3f}")
    axes[4].set_xticks([])
    axes[4].set_yticks([])

    axes[5].imshow(image_np)
    axes[5].imshow(candidate_overlay, alpha=0.50, vmin=0, vmax=1)
    axes[5].set_title(f"CausalSplit-VQA Top-{CANDIDATE_K}\n"
    f"IoU={candidate_iou:.3f}, "
    f"Dice={candidate_dice:.3f}")
    axes[5].axis("off")

    fig.suptitle(f"Question: {question}\n"
    f"Answer: {answer} | "
    f"Supervision: {anatomy_text} | "
    f"Image: {img_name}", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    output_file = (OUTPUT_DIR / f"grounding_"
    f"{sample_number:03d}.png")
    plt.savefig(output_file, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\n------------------------------------------")
    print("Image:", img_name)
    print("Question:", question)
    print("Target:", anatomy_text)
    print("Visual patch tokens:", num_tokens)
    print("Weak-target relevant tokens:", gt_k)
    print("Diagnostic IoU:", round(diagnostic_iou, 4))
    print("Diagnostic Dice:", round(diagnostic_dice, 4))
    print("CausalSplit-VQA Top-K:", CANDIDATE_K)
    print("Pseudo-target IoU:", round(candidate_iou, 4))
    print("Pseudo-target Dice:", round(candidate_dice, 4))
    print("Saved:", output_file)

def find_multi_question_image(dataset):
    groups = defaultdict(list)
    for index in range(len(dataset)):
        sample = dataset[index]
        groups[sample["img_name"]].append(index)
    candidates = [(img_name, indices) for img_name, indices in groups.items() if len(indices) >= 3]
    if candidates:
        candidates.sort(key=lambda item: len(item[1]), reverse=True)
        return (candidates[0][0], candidates[0][1][:3])
    candidates = [(img_name, indices) for img_name, indices in groups.items() if len(indices) >= 2]
    if candidates:
        candidates.sort(key=lambda item: len(item[1]), reverse=True)
        return (candidates[0][0], candidates[0][1][:2])
    return (None, [])

def visualize_question_sensitivity(dataset, indices, model, device):
    if len(indices) < 2:
        return
    samples = [dataset[index] for index in indices]
    image = (samples[0]["image"].unsqueeze(0).to(device))
    questions = [sample["question"] for sample in samples]
    images = image.repeat(len(samples), 1, 1, 1)
    with torch.no_grad():
        scores = model(images, questions)
    rows = len(samples)
    fig, axes = plt.subplots(rows, 4, figsize=(15, 3.8 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    image_np = (unnormalize(samples[0]["image"]))
    for row, sample in enumerate(samples):
        token_scores = (ensure_patch_scores(scores[row]))
        num_tokens = (token_scores.numel())
        grid_size = int(math.sqrt(num_tokens))
        predicted_grid = (token_scores.reshape(grid_size, grid_size))
        candidate_mask = (create_topk_mask(token_scores, CANDIDATE_K))
        candidate_grid = (candidate_mask.reshape(grid_size, grid_size))

        continuous_overlay = (upsample_grid(predicted_grid, mode="bilinear").detach().cpu().numpy())
        candidate_overlay = (upsample_grid(candidate_grid, mode="nearest").detach().cpu().numpy())

        axes[row, 0].imshow(image_np)
        axes[row, 0].set_title(sample["question"])
        axes[row, 0].axis("off")

        axes[row, 1].imshow(predicted_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1)
        axes[row, 1].set_title("Predicted Relevance\n14 × 14")
        axes[row, 1].set_xticks([])
        axes[row, 1].set_yticks([])

        axes[row, 2].imshow(image_np)
        axes[row, 2].imshow(continuous_overlay, alpha=0.45, vmin=0, vmax=1)
        axes[row, 2].set_title("Relevance Heatmap")
        axes[row, 2].axis("off")
        axes[row, 3].imshow(image_np)
        axes[row, 3].imshow(candidate_overlay, alpha=0.50, vmin=0, vmax=1)
        axes[row, 3].set_title(f"CausalSplit-VQA Top-{CANDIDATE_K}")
        axes[row, 3].axis("off")
    fig.suptitle("Same Image — Different Questions\n"
                 "Question-specific grounding should change "
                 "according to the clinical question", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_file = (OUTPUT_DIR / "same_image_different_questions.png")
    plt.savefig(output_file, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("\nQuestion-sensitivity figure saved:")
    print(output_file)

def load_grounding_checkpoint(model, checkpoint_path, device):
    print("\nLoading grounding checkpoint:")
    print(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = (checkpoint["state_dict"])
        elif "model_state_dict" in checkpoint:
            checkpoint = (checkpoint["model_state_dict"])
        elif "grounder_state_dict" in checkpoint:
            checkpoint = (checkpoint["grounder_state_dict"])

    cleaned_state = {}
    for key, value in checkpoint.items():
        new_key = key
        if new_key.startswith("grounder."):
            new_key = new_key[len("grounder."):]
        cleaned_state[new_key] = value
    model.grounder.load_state_dict(cleaned_state, strict=True)
    print("Enhanced grounding checkpoint "
          "loaded successfully.")

def main():
    print("\n==========================================")
    print("CausalSplit-VQA - VQA-RAD Grounding Visualization")
    print("Pretrained timm ViT-S/16")
    print("==========================================\n")
    print("NOTE: VQA-RAD uses the same weak image-derived pseudo-target "
          "as the grounding training script.")
    print("IoU/Dice against this pseudo-target are diagnostic only; "
          "they are NOT manual grounding-GT metrics.\n")

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    if not GROUNDING_MODEL_PATH.is_file():
        raise FileNotFoundError("\nGrounding checkpoint not found:\n"
        f"{GROUNDING_MODEL_PATH}\n")

    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"VQA-RAD image folder not found:\n{IMAGE_FOLDER}")
    validation_records = load_fixed_validation_records()
    dataset = VQARadGroundingVisualizationDataset(validation_records)
    print("VQA-RAD validation samples:", len(dataset))
    print("\nBuilding grounding model...")
    print("DistilBERT source:", DISTILBERT_MODEL_NAME)
    print("DistilBERT will download from Hugging Face if it is not already cached.")
    model = (GroundingModel().to(device))
    load_grounding_checkpoint(model, GROUNDING_MODEL_PATH, device)
    model.eval()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator, num_workers=0, collate_fn=collate)
    print("\nGenerating grounding visualizations...")
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= NUM_RANDOM_IMAGES:
                break
            image = (batch["image"].to(device))
            scores = (model(image, batch["question"]))
            if index == 0:
                print("\nGrounding token count:", scores.shape[-1])
                print("Expected: 196")
            visualize_sample(image=image[0], mask=batch["mask"][0], question=batch["question"][0],
                answer=batch["answer"][0], anatomy=batch["grounding_labels"][0], img_name=batch["img_name"][0],
                token_scores=scores[0], sample_number=index + 1)
    img_name, indices = (find_multi_question_image(dataset))
    if img_name is not None:
        print("\nTesting question sensitivity on:")
        print(img_name)
        visualize_question_sensitivity(dataset, indices, model, device)

    print("\n==========================================")
    print("GROUNDING VISUALIZATION COMPLETE")
    print("==========================================")
    print("Saved in:")
    print(OUTPUT_DIR)
    print("\nPredicted Relevance = "
          "actual grounding output.")
    print("Weak-Target-Matched Top-K = "
          "evaluation only.")
    print(f"CausalSplit-VQA Top-{CANDIDATE_K} = "
    "actual candidate evidence selection.")
    print("==========================================\n")

if __name__ == "__main__":
    main()
