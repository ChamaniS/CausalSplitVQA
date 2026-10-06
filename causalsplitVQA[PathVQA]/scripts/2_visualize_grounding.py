import sys
import math
import random
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder
PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")
GROUNDING_MODEL_PATH = PROJECT_ROOT / "grounding_question_specific_enhanced.pth"
PROXY_MODEL_PATH = PROJECT_ROOT / "proxy_attention_best.pth"
OUTPUT_DIR = PROJECT_ROOT / "grounding_final_visualizations_pathvqa"
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"

IMAGE_SIZE = 224
GRID_SIZE = 14
NUM_PATCH_TOKENS = GRID_SIZE * GRID_SIZE
PROXY_HIDDEN_DIM = 256
NUM_CLASSES = 2
PSEUDO_TOPK_RATIO = 0.15
PSEUDO_TOPK_TOKENS = max(1, int(round(PSEUDO_TOPK_RATIO * NUM_PATCH_TOKENS)))
CANDIDATE_K = 12
NUM_RANDOM_IMAGES = 12
RANDOM_SEED = 42
IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], ), ])


class PathVQADataset(Dataset):
    def __init__(self, dataset_dict, split="validation", transform=None):
        super().__init__()
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. Available: {list(dataset_dict.keys())}")
        self.dataset = dataset_dict[split]
        self.transform = transform
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for source_index, answer in enumerate(self.dataset["answer"]):
            answer_norm = self.normalize_answer(answer)
            if answer_norm == "yes":
                self.indices.append(source_index)
                self.labels.append(1)
                yes_count += 1
            elif answer_norm == "no":
                self.indices.append(source_index)
                self.labels.append(0)
                no_count += 1
        print(f"\nPathVQA {split}")
        print(f"Original QA pairs : {len(self.dataset):,}")
        print(f"Yes/No QA pairs   : {len(self.indices):,}")
        print(f"YES               : {yes_count:,}")
        print(f"NO                : {no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No samples found in split '{split}'.")
    @staticmethod
    def normalize_answer(answer):
        if answer is None:
            return None
        answer = str(answer).strip().lower().strip(" .,!?:;\"'")
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None
    @staticmethod
    def stable_image_id(pil_image):
        filename = getattr(pil_image, "filename", None)
        if filename:
            return Path(filename).name
        small = pil_image.convert("RGB").resize((64, 64))
        arr = np.asarray(small, dtype=np.uint8)
        digest = hashlib.md5(arr.tobytes()).hexdigest()
        return f"pathvqa_{digest}"
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        source_index = self.indices[index]
        sample = self.dataset[source_index]
        pil_image = sample["image"].convert("RGB")
        image_id = self.stable_image_id(pil_image)
        image = self.transform(pil_image) if self.transform is not None else pil_image
        return {"image": image, "question": str(sample["question"]).strip(), "answer": str(sample["answer"]).strip(),
            "label": torch.tensor(self.labels[index], dtype=torch.long), "image_id": image_id,
            "source_index": source_index, }
def collate(batch):
    return {"image": torch.stack([x["image"] for x in batch]), "question": [x["question"] for x in batch],
        "answer": [x["answer"] for x in batch], "label": torch.stack([x["label"] for x in batch]).long(),
        "image_id": [x["image_id"] for x in batch], "source_index": [x["source_index"] for x in batch], }

def patch_tokens_only(visual_tokens):
    if visual_tokens.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got {tuple(visual_tokens.shape)}")
    n = visual_tokens.size(1)
    if n == NUM_PATCH_TOKENS:
        return visual_tokens
    if n == NUM_PATCH_TOKENS + 1:
        return visual_tokens[:, 1:, :]
    raise RuntimeError(f"Unexpected ViT token count {n}. Expected 196 or 197.")
def scores_to_grid(scores):
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
    n = scores.shape[-1]
    g = int(math.sqrt(n))
    if g * g != n:
        raise ValueError(f"{n} token scores cannot form a square grid.")
    return scores.reshape(scores.size(0), g, g)
def create_topk_mask(token_scores, k):
    token_scores = token_scores.reshape(-1)
    k = min(max(int(k), 1), token_scores.numel())
    idx = torch.topk(token_scores, k=k, largest=True).indices
    mask = torch.zeros_like(token_scores)
    mask[idx] = 1.0
    return mask
def proxy_attention_to_target(proxy_attention):
    if proxy_attention.dim() == 1:
        proxy_attention = proxy_attention.unsqueeze(0)
    k = min(PSEUDO_TOPK_TOKENS, proxy_attention.size(1))
    idx = torch.topk(proxy_attention, k=k, dim=1, largest=True, sorted=False, ).indices
    target = torch.zeros_like(proxy_attention)
    target.scatter_(1, idx, 1.0)
    return target

class QuestionConditionedProxy(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(hidden_dim // 2, num_classes), )
    def forward(self, visual_tokens, question_embedding, return_attention=False):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        attn_logits = (v * q.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.hidden_dim)
        attention = F.softmax(attn_logits, dim=1)
        attended_visual = (attention.unsqueeze(-1) * v).sum(dim=1)
        interaction = attended_visual * q
        fused = torch.cat([attended_visual, q, interaction], dim=-1)
        logits = self.classifier(fused)
        if return_attention:
            return logits, attention
        return logits


class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid(), )
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1), )
    def forward(self, visual_tokens, question_embedding):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        qx = q.unsqueeze(1)
        gate = self.question_gate(q).unsqueeze(1)
        gated_v = v * gate
        mult = gated_v * qx
        diff = torch.abs(gated_v - qx)
        q_rep = qx.expand_as(gated_v)
        fused = torch.cat([gated_v, q_rep, mult, diff], dim=-1)
        logits = self.fusion(fused).squeeze(-1)
        return torch.sigmoid(logits)


class GroundingVisualizationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name=DISTILBERT_MODEL_NAME, )
        self.proxy = QuestionConditionedProxy(visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim, hidden_dim=PROXY_HIDDEN_DIM, num_classes=NUM_CLASSES, )
        self.grounder = EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim, hidden_dim=256, dropout=0.10, )
    @torch.no_grad()
    def forward(self, images, questions):
        raw_tokens = self.vision_encoder(images)
        visual_tokens = patch_tokens_only(raw_tokens)
        q = self.question_encoder(questions, images.device)
        proxy_logits, proxy_attention = self.proxy(visual_tokens, q, return_attention=True, )
        token_scores = self.grounder(visual_tokens, q)
        return {"token_scores": token_scores, "proxy_attention": proxy_attention, "proxy_logits": proxy_logits, }


def upsample_grid(grid, mode="nearest"):
    if grid.dim() == 2:
        grid = grid.unsqueeze(0).unsqueeze(0)
    elif grid.dim() == 3:
        grid = grid.unsqueeze(1)
    if mode == "bilinear":
        out = F.interpolate(grid.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, )
    else:
        out = F.interpolate(grid.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest", )
    return out.squeeze()
def unnormalize(image):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image.detach().cpu() * std + mean
    image = torch.clamp(image, 0, 1)
    return image.permute(1, 2, 0).numpy()
def binary_iou(prediction, target, eps=1e-6):
    prediction = prediction.float()
    target = target.to(prediction.device).float()
    intersection = (prediction * target).sum()
    union = ((prediction + target) > 0).float().sum()
    return ((intersection + eps) / (union + eps)).item()
def binary_dice(prediction, target, eps=1e-6):
    prediction = prediction.float()
    target = target.to(prediction.device).float()
    intersection = (prediction * target).sum()
    return ((2.0 * intersection + eps) / (prediction.sum() + target.sum() + eps)).item()


def visualize_sample(image, question, answer, image_id, token_scores, proxy_attention, proxy_logits, sample_number, ):
    token_scores = token_scores.reshape(-1)
    proxy_attention = proxy_attention.reshape(-1)
    n = token_scores.numel()
    g = int(math.sqrt(n))
    if g * g != n:
        raise ValueError("Grounding scores are not spatial.")
    image_np = unnormalize(image)
    predicted_grid = token_scores.reshape(g, g)
    pseudo_target = proxy_attention_to_target(proxy_attention.unsqueeze(0))[0]
    pseudo_grid = pseudo_target.reshape(g, g)
    pseudo_k = int(pseudo_target.sum().item())
    # Diagnostic: same K as pseudo target.
    diagnostic_mask = create_topk_mask(token_scores, max(pseudo_k, 1))
    diagnostic_grid = diagnostic_mask.reshape(g, g)
    diagnostic_iou = binary_iou(diagnostic_mask, pseudo_target)
    diagnostic_dice = binary_dice(diagnostic_mask, pseudo_target)
    # Actual fixed candidate evidence selection.
    candidate_mask = create_topk_mask(token_scores, CANDIDATE_K)
    candidate_grid = candidate_mask.reshape(g, g)
    candidate_iou = binary_iou(candidate_mask, pseudo_target)
    candidate_dice = binary_dice(candidate_mask, pseudo_target)
    pseudo_overlay = upsample_grid(pseudo_grid, mode="nearest").cpu().numpy()
    candidate_overlay = upsample_grid(candidate_grid, mode="nearest").cpu().numpy()
    proxy_pred = int(proxy_logits.argmax().item())
    proxy_pred_text = "YES" if proxy_pred == 1 else "NO"
    fig, axes = plt.subplots(1, 6, figsize=(23, 4.7))
    axes[0].imshow(image_np)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    axes[1].imshow(image_np)
    axes[1].imshow(pseudo_overlay, alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("Proxy Pseudo-\nGrounding Region")
    axes[1].axis("off")
    axes[2].imshow(pseudo_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1, )
    axes[2].set_title(f"Proxy Pseudo Token Map\nK={pseudo_k}")
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    pred_im = axes[3].imshow(predicted_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1, )
    axes[3].set_title("Predicted Relevance\n14 x 14")
    axes[3].set_xticks([])
    axes[3].set_yticks([])
    fig.colorbar(pred_im, ax=axes[3], fraction=0.046, pad=0.04)
    axes[4].imshow(diagnostic_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1, )
    axes[4].set_title(f"Diagnostic Top-{max(pseudo_k, 1)}\n"
    f"Proxy-IoU={diagnostic_iou:.3f}, Dice={diagnostic_dice:.3f}")
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    axes[5].imshow(image_np)
    axes[5].imshow(candidate_overlay, alpha=0.50, vmin=0, vmax=1)
    axes[5].set_title(f"GroundedCF Top-{CANDIDATE_K}\n"
    f"Proxy-IoU={candidate_iou:.3f}, Dice={candidate_dice:.3f}")
    axes[5].axis("off")
    fig.suptitle(f"Question: {question}\n"
    f"Ground-truth Answer: {answer} | Proxy Prediction: {proxy_pred_text} | Image ID: {image_id}", fontsize=11, )
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    output_file = OUTPUT_DIR / f"grounding_{sample_number:03d}.png"
    plt.savefig(output_file, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("\n------------------------------------------")
    print("Image ID:", image_id)
    print("Question:", question)
    print("Ground-truth answer:", answer)
    print("Proxy prediction:", proxy_pred_text)
    print("Visual patch tokens:", n)
    print("Pseudo relevant tokens:", pseudo_k)
    print("Diagnostic Proxy-IoU:", round(diagnostic_iou, 4))
    print("Diagnostic Dice:", round(diagnostic_dice, 4))
    print("GroundedCF Top-K:", CANDIDATE_K)
    print("GroundedCF Proxy-IoU:", round(candidate_iou, 4))
    print("GroundedCF Dice:", round(candidate_dice, 4))
    print("Saved:", output_file)


def find_multi_question_image(dataset):
    groups = defaultdict(list)
    print("\nSearching for same-image / different-question examples...")
    for index in range(len(dataset)):
        sample = dataset[index]
        groups[sample["image_id"]].append(index)
    candidates = [(k, v) for k, v in groups.items() if len(v) >= 3]
    if candidates:
        candidates.sort(key=lambda item: len(item[1]), reverse=True)
        return candidates[0][0], candidates[0][1][:3]
    candidates = [(k, v) for k, v in groups.items() if len(v) >= 2]
    if candidates:
        candidates.sort(key=lambda item: len(item[1]), reverse=True)
        return candidates[0][0], candidates[0][1][:2]
    return None, []
def visualize_question_sensitivity(dataset, indices, model, device):
    if len(indices) < 2:
        return
    samples = [dataset[index] for index in indices]
    base_image = samples[0]["image"].unsqueeze(0).to(device)
    questions = [sample["question"] for sample in samples]
    images = base_image.repeat(len(samples), 1, 1, 1)
    with torch.no_grad():
        outputs = model(images, questions)
    scores = outputs["token_scores"]
    proxy_attention = outputs["proxy_attention"]
    pseudo_targets = proxy_attention_to_target(proxy_attention)
    rows = len(samples)
    fig, axes = plt.subplots(rows, 5, figsize=(18, 3.8 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    image_np = unnormalize(samples[0]["image"])
    for row, sample in enumerate(samples):
        token_scores = scores[row].reshape(-1)
        pseudo_target = pseudo_targets[row].reshape(-1)
        g = int(math.sqrt(token_scores.numel()))
        predicted_grid = token_scores.reshape(g, g)
        pseudo_grid = pseudo_target.reshape(g, g)
        candidate_mask = create_topk_mask(token_scores, CANDIDATE_K)
        candidate_grid = candidate_mask.reshape(g, g)
        pseudo_overlay = upsample_grid(pseudo_grid, mode="nearest").cpu().numpy()
        continuous_overlay = upsample_grid(predicted_grid, mode="bilinear").cpu().numpy()
        candidate_overlay = upsample_grid(candidate_grid, mode="nearest").cpu().numpy()
        axes[row, 0].imshow(image_np)
        axes[row, 0].set_title(sample["question"])
        axes[row, 0].axis("off")
        axes[row, 1].imshow(image_np)
        axes[row, 1].imshow(pseudo_overlay, alpha=0.45, vmin=0, vmax=1)
        axes[row, 1].set_title("Proxy Pseudo Region")
        axes[row, 1].axis("off")
        axes[row, 2].imshow(predicted_grid.detach().cpu().numpy(), interpolation="nearest", vmin=0, vmax=1, )
        axes[row, 2].set_title("Predicted Relevance\n14 x 14")
        axes[row, 2].set_xticks([])
        axes[row, 2].set_yticks([])
        axes[row, 3].imshow(image_np)
        axes[row, 3].imshow(continuous_overlay, alpha=0.45, vmin=0, vmax=1)
        axes[row, 3].set_title("Learned Relevance Heatmap")
        axes[row, 3].axis("off")
        axes[row, 4].imshow(image_np)
        axes[row, 4].imshow(candidate_overlay, alpha=0.50, vmin=0, vmax=1)
        axes[row, 4].set_title(f"GroundedCF Top-{CANDIDATE_K}")
        axes[row, 4].axis("off")
    fig.suptitle("PathVQA — Same Image, Different Questions\n"
                 "Question-specific grounding should change with the question", fontsize=12, )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_file = OUTPUT_DIR / "same_image_different_questions.png"
    plt.savefig(output_file, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("\nQuestion-sensitivity figure saved:")
    print(output_file)


def unwrap_state_dict(checkpoint, preferred_keys):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in preferred_keys:
        if key in checkpoint:
            return checkpoint[key]
    # Plain state_dict case.
    if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return checkpoint
    raise RuntimeError("Could not identify state_dict in checkpoint.")
def load_grounding_checkpoint(model, checkpoint_path, device):
    print("\nLoading grounding checkpoint:")
    print(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint = unwrap_state_dict(checkpoint,
        preferred_keys=("grounder_state_dict", "state_dict", "model_state_dict"), )
    cleaned = {}
    for key, value in checkpoint.items():
        new_key = key[len("grounder."):] if key.startswith("grounder.") else key
        cleaned[new_key] = value
    model.grounder.load_state_dict(cleaned, strict=True)
    print("Enhanced grounding checkpoint loaded successfully.")
def load_proxy_checkpoint(model, checkpoint_path, device):
    print("\nLoading proxy checkpoint:")
    print(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint = unwrap_state_dict(checkpoint, preferred_keys=("proxy_state_dict", "model_state_dict", "state_dict"), )
    model.proxy.load_state_dict(checkpoint, strict=True)
    print("Question-conditioned proxy checkpoint loaded successfully.")


def main():
    print("\n==========================================")
    print("CausalSplit-VQA - PathVQA")
    print("Final Proxy-Supervised Grounding Visualization")
    print("==========================================\n")
    print("NOTE:")
    print("PathVQA has no GT grounding masks.")
    print("Proxy pseudo-grounding is the spatial reference used here.")
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError(f"PathVQA dataset not found:\n{PATHVQA_ROOT}")
    if not GROUNDING_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Grounding checkpoint not found:\n{GROUNDING_MODEL_PATH}")
    if not PROXY_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Proxy checkpoint not found:\n{PROXY_MODEL_PATH}")
    print("\nLoading PathVQA DatasetDict...")
    dataset_dict = load_from_disk(str(PATHVQA_ROOT))
    print("Available splits:", list(dataset_dict.keys()))
    dataset = PathVQADataset(dataset_dict=dataset_dict, split="validation", transform=IMAGE_TRANSFORM, )
    print("\nBinary validation samples:", len(dataset))
    print("\nBuilding visualization model...")
    model = GroundingVisualizationModel().to(device)
    load_proxy_checkpoint(model, PROXY_MODEL_PATH, device)
    load_grounding_checkpoint(model, GROUNDING_MODEL_PATH, device)
    model.eval()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator, num_workers=0, collate_fn=collate, )
    print("\nGenerating PathVQA grounding visualizations...")
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= NUM_RANDOM_IMAGES:
                break
            image = batch["image"].to(device)
            outputs = model(image, batch["question"])
            if index == 0:
                print("\nGrounding token count:", outputs["token_scores"].shape[-1])
                print("Expected:", NUM_PATCH_TOKENS)
                print("Pseudo target K:", PSEUDO_TOPK_TOKENS)
                print("Actual GroundedCF candidate K:", CANDIDATE_K)
            visualize_sample(image=image[0], question=batch["question"][0], answer=batch["answer"][0],
                image_id=batch["image_id"][0], token_scores=outputs["token_scores"][0],
                proxy_attention=outputs["proxy_attention"][0], proxy_logits=outputs["proxy_logits"][0],
                sample_number=index + 1, )
    image_id, indices = find_multi_question_image(dataset)
    if image_id is not None:
        print("\nTesting question sensitivity on:")
        print(image_id)
        visualize_question_sensitivity(dataset, indices, model, device, )
    else:
        print("\nNo repeated-image multi-question example was found.")
    print("\n==========================================")
    print("PATHVQA GROUNDING VISUALIZATION COMPLETE")
    print("==========================================")
    print("Saved in:")
    print(OUTPUT_DIR)
    print("\nPanel interpretation:")
    print("Proxy Pseudo Region = frozen proxy Top-K attention target.")
    print("Predicted Relevance = learned grounder output.")
    print("Diagnostic Top-K = same K as pseudo target; evaluation only.")
    print(f"GroundedCF Top-{CANDIDATE_K} = actual fixed candidate evidence selection.")
    print("\nIMPORTANT:")
    print("Proxy-IoU/Dice are proxy-alignment metrics, not GT localization metrics.")
    print("==========================================\n")

if __name__ == "__main__":
    main()
