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
from torch.utils.data import DataLoader
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenQuestionEncoder

SLAKE_ROOT = r"C:\Users\csj5\Projects\Data\Slake\SLAKE"
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
GROUNDING_MODEL_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced.pth")
OUTPUT_DIR = (PROJECT_ROOT / "grounding_final_visualizations")
CANDIDATE_K = 12
NUM_RANDOM_IMAGES = 12
GT_THRESHOLD = 0.10
IMAGE_SIZE = 224
RANDOM_SEED = 42


def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "mask": torch.stack([sample["mask"] for sample in batch]), "question": [sample["question"] for sample in batch],
        "answer": [sample["answer"] for sample in batch],
        "grounding_labels": [sample["grounding_labels"] for sample in batch],
        "img_name": [sample["img_name"] for sample in batch]}


class FrozenVisionEncoder(nn.Module):
    def __init__(self, name="vit_small_patch16_224", pretrained=True):
        super().__init__()
        print("Loading vision encoder:", name)
        print("Using timm pretrained weights:", pretrained)
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()
        # ViT-S/16 feature dimension = 384
        self.dim = (self.backbone.num_features)
        print("Vision encoder dimension:", self.dim)

    @torch.no_grad()
    def forward(self, images):
        self.backbone.eval()
        features = (self.backbone.forward_features(images))
        return features


class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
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
        token_scores = torch.sigmoid(logits)
        return token_scores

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
    # Defensive CLS handling.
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
    axes[1].set_title("Question-Specific\nGT Region")
    axes[1].axis("off")

    axes[2].imshow(gt_binary.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1)
    axes[2].set_title(f"GT Token Map\n"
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
    axes[5].set_title(f"causalsplit Top-{CANDIDATE_K}\n"
    f"IoU={candidate_iou:.3f}, "
    f"Dice={candidate_dice:.3f}")
    axes[5].axis("off")

    fig.suptitle(f"Question: {question}\n"
    f"Answer: {answer} | "
    f"Target: {anatomy_text} | "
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
    print("GT relevant tokens:", gt_k)
    print("Diagnostic IoU:", round(diagnostic_iou, 4))
    print("Diagnostic Dice:", round(diagnostic_dice, 4))
    print("causalsplit Top-K:", CANDIDATE_K)
    print("causalsplit IoU:", round(candidate_iou, 4))
    print("causalsplit Dice:", round(candidate_dice, 4))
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
        axes[row, 3].set_title(f"causalsplit Top-{CANDIDATE_K}")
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
    print("causalsplit - Final Grounding Visualization")
    print("Pretrained timm ViT-S/16")
    print("==========================================\n")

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
    dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True,
        grounding_only=True)
    print("Groundable validation samples:", len(dataset))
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
    print("Diagnostic Top-K = "
          "evaluation only.")
    print(f"causalsplit Top-{CANDIDATE_K} = "
    "actual candidate evidence selection.")
    print("==========================================\n")

if __name__ == "__main__":
    main()
