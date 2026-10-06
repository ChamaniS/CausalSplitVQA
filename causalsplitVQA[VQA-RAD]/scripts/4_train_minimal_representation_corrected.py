# ============================================================
# 5_train_minimal_representation.py
#
# CausalSplit-VQA
# Stage 4: Minimal Causally Sufficient Representation Learning
#
# NEW LATENT-MCSR VERSION
#
# IMPORTANT DIFFERENCE FROM THE OLD CODE:
# ------------------------------------------------------------
# OLD:
#   196 ViT tokens -> learned binary selector -> variable subset
#
# NEW:
#   196 ViT tokens -> K learned question-conditioned latent
#   tokens using cross-attention.
#
# Therefore Z_min is a NEW latent representation:
#
#   Z_full : [B, 196, 384]
#      |
#      v
#   MCSR latent bottleneck
#      |
#      v
#   Z_min  : [B, K, 384]
#
# K is fixed for a given experiment, e.g. 4, 8, 16, 32.
#
# Minimality is implemented by searching over K and choosing
# the smallest K that preserves VQA utility.
#
# Grounding + proxy attention + counterfactual causal evidence
# are TRAINING GUIDANCE only. They are not used to directly
# select original ViT tokens.
# ============================================================
import sys
import math
import json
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
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms
from collections import Counter
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = (VQARAD_ROOT / "VQA_RAD Image Folder")
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]
SPLIT_INFO_PATH = (PROJECT_ROOT / "vqarad_single_split_seed42.json")

PROXY_CHECKPOINT = (PROJECT_ROOT / "proxy_attention_best.pth")
GROUNDING_CHECKPOINT = (PROJECT_ROOT / "grounding_question_specific_enhanced_vqarad.pth")

OUTPUT_DIR = (PROJECT_ROOT / "step4_minimal_representation_vqarad")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
BEST_MODEL_PATH = (OUTPUT_DIR / "minimal_representation_best.pth")
RESULTS_PATH = (OUTPUT_DIR / "minimal_representation_results.json")

TRAIN_SIGNAL_CACHE = (OUTPUT_DIR / "train_counterfactual_signal_cache.pt")
VAL_SIGNAL_CACHE = (OUTPUT_DIR / "val_counterfactual_signal_cache.pt")
GRID_SIZE = 14
NUM_VISUAL_TOKENS = GRID_SIZE * GRID_SIZE
NUM_CLASSES = 2
LATENT_BUDGETS = [1, 2, 3, 4, 8, 16, 32, ]

BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
NUM_HEADS = 4
DROPOUT = 0.10
PROXY_HIDDEN_DIM = 192
MINIMAL_VQA_HIDDEN_DIM = 192

LAMBDA_VQA = 1.0
LAMBDA_SUFF = 1.0
LAMBDA_CAUSAL = 0.15
# Guidance target =
# normalized weighted combination of:
# grounding + proxy attention + causal evidence
GUIDANCE_WEIGHT_GROUNDING = 0.30
GUIDANCE_WEIGHT_ATTENTION = 0.20
GUIDANCE_WEIGHT_CAUSAL = 0.50
# ------------------------------------------------------------
# Criteria for choosing the smallest sufficient K
# ------------------------------------------------------------
MIN_ACCURACY_RETENTION = 0.98
MIN_PREDICTION_AGREEMENT = 0.90
CF_GROUP_SIZE = 3
CF_GROUP_STRIDE = 2
TARGET_GROUNDING_FRACTION = 0.25
CONTROL_GROUNDING_FRACTION = 0.25
SEED = 42
EPS = 1e-8

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def normalize_text(text):
    return " ".join(str(text).strip().lower().split())


def answer_to_label(answer):
    a = normalize_text(answer)
    if a in {"no", "n", "false", }:
        return 0
    if a in {"yes", "y", "true", }:
        return 1
    return None


def first_available(row, keys, default=None, ):
    for key in keys:
        if (key in row and row[key] is not None):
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
    if isinstance(data, list, ):
        rows = data
    elif isinstance(data, dict, ):
        rows = None
        for key in ["data", "questions", "annotations", "records", "dataset", ]:
            if (key in data and isinstance(data[key], list, )):
                rows = data[key]
                break
        if rows is None:
            raise RuntimeError("Could not locate the record list in the VQA-RAD JSON.")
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
            matches = [p for key, p in image_lookup.items() if Path(key).stem.lower() == stem]
            if matches:
                image_path = matches[0]
        if image_path is None:
            skipped_missing_image += 1
            continue
        records.append({"image_name": basename, "image_path": str(image_path), "question": str(question),
                        "answer": "yes" if label == 1 else "no", "label": int(label), })
    print(f"Raw JSON records       : {len(rows)}")
    print(f"Closed YES/NO records : {len(records)}")
    print(f"Skipped open answers  : {skipped_open}")
    print(f"Skipped missing fields: {skipped_missing}")
    print(f"Skipped missing images: {skipped_missing_image}")
    return records


def load_fixed_split_records():
    if not SPLIT_INFO_PATH.exists():
        raise FileNotFoundError(f"Fixed split file not found:\n"
                                f"{SPLIT_INFO_PATH}\n\n"
                                "Run the VQA-RAD single-split Stage-1 baseline first.")
    with open(SPLIT_INFO_PATH, "r", encoding="utf-8", ) as f:
        split_info = json.load(f)
    records = load_closed_vqarad_records()
    train_images = set(str(x).lower() for x in split_info["train_images"])
    val_images = set(str(x).lower() for x in split_info["val_images"])
    test_images = set(str(x).lower() for x in split_info["test_images"])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [row for row in records if row["image_name"] in train_images]
    val_records = [row for row in records if row["image_name"] in val_images]
    test_records = [row for row in records if row["image_name"] in test_images]
    print("\nUsing EXACT Stage-1 fixed VQA-RAD split:")
    for split_name, split_records in [("Train", train_records), ("Validation", val_records), ("Test", test_records), ]:
        counts = Counter(row["label"] for row in split_records)
        print(f"  {split_name:<10}: "
              f"N={len(split_records)} | "
              f"NO={counts[0]} | YES={counts[1]}")
    return (train_records, val_records, test_records,)


class VQARadDataset(Dataset):
    def __init__(self, records, ):
        self.records = records
        self.resize = transforms.Resize((224, 224))
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], )

    def __len__(self, ):
        return len(self.records)

    def __getitem__(self, index, ):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.resize(image)
        image = transforms.functional.to_tensor(image)
        image = self.normalize(image)
        return {"image": image, "question": row["question"], "answer": row["answer"],
                "label": torch.tensor(row["label"], dtype=torch.long, ), "img_name": row["image_name"], }


class IndexedDataset(Dataset):
    def __init__(self, dataset, ):
        self.dataset = dataset

    def __len__(self, ):
        return len(self.dataset)

    def __getitem__(self, index, ):
        sample = dict(self.dataset[index])
        sample["_dataset_index"] = int(index)
        return sample


def collate_fn(batch, ):
    return {"image": torch.stack([sample["image"] for sample in batch]),
            "question": [sample["question"] for sample in batch], "answer": [sample["answer"] for sample in batch],
            "label": torch.stack([sample["label"] for sample in batch]),
            "img_name": [sample["img_name"] for sample in batch],
            "dataset_index": torch.tensor([sample["_dataset_index"] for sample in batch], dtype=torch.long, ), }


def keep_patch_tokens_only(x, ):
    if x.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got {tuple(x.shape)}")
    if x.size(1) == NUM_VISUAL_TOKENS:
        return x
    if x.size(1) == NUM_VISUAL_TOKENS + 1:
        return x[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 ViT tokens, got {x.size(1)}")


class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10, ):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim, ), nn.Sigmoid(), )
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim // 2, 1, ), )

    def forward(self, visual_tokens, question_embedding, ):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        q_exp = q.unsqueeze(1)
        gate = self.question_gate(q).unsqueeze(1)
        gated_v = (v * gate)
        fused = torch.cat([gated_v, q_exp.expand_as(gated_v), gated_v * q_exp, torch.abs(gated_v - q_exp), ], dim=-1, )
        logits = self.fusion(fused).squeeze(-1)
        return torch.sigmoid(logits)


class FrozenFeatureModel(nn.Module):
    def __init__(self, ):
        super().__init__()
        print("Loading pretrained ViT-S/16...")
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        print("Loading DistilBERT from Hugging Face/cache...")
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        self.grounder = (
            EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                                            hidden_dim=256, dropout=0.10, ))

    @torch.no_grad()
    def extract(self, images, questions, ):
        z = keep_patch_tokens_only(self.vision_encoder(images))
        q = self.question_encoder(questions, images.device, )
        g = self.grounder(z, q, )
        if z.size(1) != NUM_VISUAL_TOKENS:
            raise RuntimeError(f"Expected 196 visual tokens, got {z.shape}")
        return (z, q, g,)


class QuestionConditionedProxy(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=PROXY_HIDDEN_DIM, num_classes=2, ):
        super().__init__()
        self.hidden_dim = (hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(0.10),
                                        nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(0.10),
                                        nn.Linear(hidden_dim // 2, num_classes, ), )

    def forward(self, visual_tokens, question_embedding, return_attention=False, ):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(-1)
        scores = (scores / math.sqrt(self.hidden_dim))
        attention = F.softmax(scores, dim=1, )
        attended_visual = (attention.unsqueeze(-1) * v).sum(1)
        interaction = (attended_visual * q)
        fused = torch.cat([attended_visual, q, interaction, ], dim=-1, )
        logits = self.classifier(fused)
        if return_attention:
            return (logits, attention,)
        return logits


# ============================================================
# NEW LATENT MCSR LEARNER
#
# Input:
#   Z_full : [B,196,D]
#   q      : [B,Q]
#
# Architecture:
#   K learned latent tokens
# + question projection
# -> cross-attention over all 196 visual tokens
# -> residual + FFN
#
# Output:
#   Z_min : [B,K,D]
#   A     : [B,K,196]
#
# A shows which original visual tokens each learned latent used.
# ============================================================
class MinimalCausalRepresentationLearner(nn.Module):
    def __init__(self, visual_dim, question_dim, num_latents, num_heads=4, dropout=0.10, ):
        super().__init__()
        if (visual_dim % num_heads != 0):
            raise ValueError("visual_dim must be divisible by num_heads")
        self.visual_dim = int(visual_dim)
        self.question_dim = int(question_dim)
        self.num_latents = int(num_latents)
        # K learned latent queries
        self.latent_tokens = nn.Parameter(torch.randn(self.num_latents, self.visual_dim, ) * 0.02)
        # Condition the latent queries on the question
        self.question_projection = nn.Sequential(nn.Linear(self.question_dim, self.visual_dim, ),
                                                 nn.LayerNorm(self.visual_dim), )
        # Visual normalization before cross-attention
        self.visual_norm = nn.LayerNorm(self.visual_dim)
        # IMPORTANT:
        # No batch_first=True for compatibility with older
        # PyTorch versions.
        self.cross_attention = nn.MultiheadAttention(embed_dim=self.visual_dim, num_heads=num_heads, dropout=dropout, )
        self.attn_norm = nn.LayerNorm(self.visual_dim)
        self.ffn = nn.Sequential(nn.Linear(self.visual_dim, self.visual_dim * 2, ), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(self.visual_dim * 2, self.visual_dim, ), nn.Dropout(dropout), )
        self.ffn_norm = nn.LayerNorm(self.visual_dim)

    def forward(self, visual_tokens, question_embedding, ):
        # visual_tokens:
        # [B,N,D]
        batch_size = (visual_tokens.size(0))
        # [B,D]
        q = self.question_projection(question_embedding)
        # [B,K,D]
        latent_queries = (self.latent_tokens.unsqueeze(0).expand(batch_size, -1, -1, ) + q.unsqueeze(1))
        # MultiheadAttention expects:
        # [sequence, batch, feature]
        query = latent_queries.transpose(0, 1, )
        visual = self.visual_norm(visual_tokens)
        key_value = visual.transpose(0, 1, )
        # attn_out:
        # [K,B,D]
        #
        # attn_weights:
        # usually [B,K,N] when need_weights=True.
        (attn_out, attn_weights,) = self.cross_attention(query, key_value, key_value, need_weights=True, )
        # [B,K,D]
        attn_out = attn_out.transpose(0, 1, )
        z_min = self.attn_norm(latent_queries + attn_out)
        z_min = self.ffn_norm(z_min + self.ffn(z_min))
        # Defensively normalize attention shape.
        #
        # Expected [B,K,N].
        if attn_weights.dim() == 4:
            # [B,H,K,N] -> mean heads
            attn_weights = attn_weights.mean(dim=1)
        if (attn_weights.dim() != 3):
            raise RuntimeError("Unexpected cross-attention shape: "
                               f"{tuple(attn_weights.shape)}")
        return (z_min, attn_weights,)


class MinimalRepresentationVQAHead(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=MINIMAL_VQA_HIDDEN_DIM, num_classes=2, dropout=0.10, ):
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
        # z_min:
        # [B,K,D]
        v = self.visual_norm(self.visual_projection(z_min))
        q = self.question_norm(self.question_projection(question_embedding))
        # Question-conditioned pooling over latent tokens.
        scores = (v * q.unsqueeze(1)).sum(dim=-1)
        scores = (scores / math.sqrt(self.hidden_dim))
        alpha = F.softmax(scores, dim=1, )
        pooled_visual = (alpha.unsqueeze(-1) * v).sum(dim=1)
        interaction = (pooled_visual * q)
        fused = torch.cat([pooled_visual, q, interaction, ], dim=-1, )
        return self.classifier(fused)


def unwrap_state_dict(checkpoint, ):
    if isinstance(checkpoint, dict, ):
        for key in ["state_dict", "model_state_dict", "proxy_state_dict", "grounder_state_dict", ]:
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    return checkpoint


def load_grounder_checkpoint(feature_model, path, device, ):
    checkpoint = torch.load(str(path), map_location=device, )
    state = unwrap_state_dict(checkpoint)
    cleaned = {}
    for key, value in state.items():
        new_key = key
        if new_key.startswith("grounder."):
            new_key = new_key[len("grounder."):]
        cleaned[new_key] = value
    feature_model.grounder.load_state_dict(cleaned, strict=True, )


def load_proxy_checkpoint(proxy, path, device, ):
    checkpoint = torch.load(str(path), map_location=device, )
    state = unwrap_state_dict(checkpoint)
    cleaned = {}
    for key, value in state.items():
        new_key = key
        if new_key.startswith("proxy."):
            new_key = new_key[len("proxy."):]
        cleaned[new_key] = value
    proxy.load_state_dict(cleaned, strict=True, )


def build_cf_groups():
    groups = []
    for r0 in range(0, GRID_SIZE, CF_GROUP_STRIDE, ):
        for c0 in range(0, GRID_SIZE, CF_GROUP_STRIDE, ):
            group = []
            for r in range(r0, min(r0 + CF_GROUP_SIZE, GRID_SIZE, ), ):
                for c in range(c0, min(c0 + CF_GROUP_SIZE, GRID_SIZE, ), ):
                    group.append(r * GRID_SIZE + c)
            if group:
                groups.append(group)
    return groups


def compute_neutral_token(z, grounding, ):
    low_idx = torch.topk(grounding, k=max(1, z.size(0) // 2, ), largest=False, ).indices
    return z[low_idx].mean(dim=0, keepdim=True, )


def create_cf_batch(z, groups, neutral, ):
    batch = z.unsqueeze(0).repeat(len(groups), 1, 1, )
    for j, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=z.device, )
        batch[j, idx,] = neutral
    return batch


def aggregate_group_signal_to_tokens(group_signal, groups, ):
    token_sum = torch.zeros(NUM_VISUAL_TOKENS, dtype=group_signal.dtype, device=group_signal.device, )
    token_count = torch.zeros(NUM_VISUAL_TOKENS, dtype=group_signal.dtype, device=group_signal.device, )
    for gid, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=group_signal.device, )
        token_sum[idx] += group_signal[gid]
        token_count[idx] += 1.0
    return (token_sum / token_count.clamp_min(1.0))


def generate_signal_cache(dataset, feature_model, proxy, output_path, device, ):
    """
    Generate [N,196] grounding, proxy-attention, and
    counterfactual causal-evidence tensors.
    The causal signal follows the same principle as Stage 3:
        1. intervene on overlapping spatial groups,
        2. measure change in the proxy's original-class probability,
        3. subtract the mean low-grounding control effect,
        4. clamp at zero,
        5. aggregate group evidence back to 196 tokens.
    """
    print("\nGenerating guidance cache:")
    print(output_path)
    loader = DataLoader(IndexedDataset(dataset), batch_size=1, shuffle=False, num_workers=NUM_WORKERS,
                        collate_fn=collate_fn, )
    groups = build_cf_groups()
    grounding_all = torch.zeros(len(dataset), NUM_VISUAL_TOKENS, dtype=torch.float32, )
    attention_all = torch.zeros(len(dataset), NUM_VISUAL_TOKENS, dtype=torch.float32, )
    causal_all = torch.zeros(len(dataset), NUM_VISUAL_TOKENS, dtype=torch.float32, )
    feature_model.eval()
    proxy.eval()
    with torch.no_grad():
        for sample_number, batch in enumerate(loader, start=1, ):
            images = batch["image"].to(device)
            questions = batch["question"]
            dataset_index = int(batch["dataset_index"][0].item())
            (z_b, q_b, grounding_b,) = feature_model.extract(images, questions, )
            z = z_b[0]
            q = q_b[0]
            grounding = grounding_b[0]
            (original_logits, original_attention_b,) = proxy(z.unsqueeze(0), q.unsqueeze(0), return_attention=True, )
            original_probability = F.softmax(original_logits, dim=-1, )[0]
            original_attention = original_attention_b[0]
            original_class = int(original_probability.argmax().item())
            original_confidence = original_probability[original_class]
            neutral = compute_neutral_token(z, grounding, )
            cf_z = create_cf_batch(z, groups, neutral, )
            cf_q = q.unsqueeze(0).repeat(len(groups), 1, )
            cf_logits = proxy(cf_z, cf_q, )
            cf_probability = F.softmax(cf_logits, dim=-1, )
            group_effect = torch.abs(original_confidence - cf_probability[:, original_class, ])
            group_grounding = []
            for group in groups:
                idx = torch.tensor(group, dtype=torch.long, device=device, )
                group_grounding.append(grounding[idx].mean())
            group_grounding = torch.stack(group_grounding)
            num_low = max(1, int(math.ceil(group_grounding.numel() * CONTROL_GROUNDING_FRACTION)), )
            low_ids = torch.topk(group_grounding, k=num_low, largest=False, ).indices
            control_reference = group_effect[low_ids].mean()
            corrected_effect = torch.clamp(group_effect - control_reference, min=0.0, )
            token_causal = aggregate_group_signal_to_tokens(corrected_effect, groups, )
            grounding_all[dataset_index] = grounding.detach().cpu()
            attention_all[dataset_index] = original_attention.detach().cpu()
            causal_all[dataset_index] = token_causal.detach().cpu()
            if (sample_number == 1 or sample_number % 50 == 0 or sample_number == len(dataset)):
                print(f"  generated {sample_number}/{len(dataset)}")
    cache = {"grounding": grounding_all, "attention": attention_all, "causal": causal_all, "dataset": "VQA-RAD",
             "split_file": str(SPLIT_INFO_PATH), "num_samples": int(len(dataset)),
             "num_visual_tokens": int(NUM_VISUAL_TOKENS),
             "causal_definition": ("overlapping-group original-class probability change "
                                   "minus mean low-grounding control effect, clamped at zero "
                                   "and aggregated to 196 patch tokens"), }
    torch.save(cache, str(output_path), )
    print("Guidance cache saved:")
    print(output_path)
    return cache


def load_or_generate_signal_cache(path, dataset, feature_model, proxy, device, ):
    if path.exists():
        print("\nLoading existing guidance cache:")
        print(path)
        return load_signal_cache(path, len(dataset), )
    return generate_signal_cache(dataset=dataset, feature_model=feature_model, proxy=proxy, output_path=path,
                                 device=device, )


def load_signal_cache(path, expected_size, ):
    if not path.exists():
        raise FileNotFoundError("\nMissing guidance cache:\n"
                                f"{path}\n\n"
                                "The guidance cache should contain grounding, attention and causal tensors.")
    cache = torch.load(str(path), map_location="cpu", )
    required = ["grounding", "attention", "causal", ]
    for key in required:
        if key not in cache:
            raise RuntimeError(f"Signal cache missing key: {key}")
        tensor = cache[key]
        if (tensor.dim() != 2 or tensor.size(1) != NUM_VISUAL_TOKENS):
            raise RuntimeError(f"Cache '{key}' should be [N,196], "
                               f"got {tuple(tensor.shape)}")
        if tensor.size(0) != expected_size:
            raise RuntimeError(f"Cache '{key}' sample count mismatch: "
                               f"expected {expected_size}, got {tensor.size(0)}")
    return cache


def get_signal_batch(cache, dataset_indices, device, ):
    idx = dataset_indices.long()
    grounding = cache["grounding"][idx].to(device)
    attention = cache["attention"][idx].to(device)
    causal = cache["causal"][idx].to(device)
    return (grounding, attention, causal,)


def normalize_distribution(x, ):
    x = torch.clamp(x, min=0.0, )
    denominator = x.sum(dim=-1, keepdim=True, )
    # Uniform fallback for an all-zero signal.
    uniform = torch.full_like(x, 1.0 / x.size(-1), )
    normalized = (x / (denominator + EPS))
    zero_mask = (denominator <= EPS)
    if zero_mask.any():
        normalized = torch.where(zero_mask.expand_as(normalized), uniform, normalized, )
    return normalized


def build_guidance_target(grounding, attention, causal, ):
    g = normalize_distribution(grounding)
    a = normalize_distribution(attention)
    c = normalize_distribution(causal)
    combined = (GUIDANCE_WEIGHT_GROUNDING * g + GUIDANCE_WEIGHT_ATTENTION * a + GUIDANCE_WEIGHT_CAUSAL * c)
    return normalize_distribution(combined)


def sufficiency_kl_loss(full_logits, minimal_logits, ):
    # Teacher -> student KL
    return F.kl_div(F.log_softmax(minimal_logits, dim=-1, ), F.softmax(full_logits.detach(), dim=-1, ),
                    reduction="batchmean", )


def causal_guidance_loss(latent_attention, target_distribution, ):
    # latent_attention:
    # [B,K,196]
    #
    # Collapse K learned latents to one source-token
    # distribution.
    source_distribution = (latent_attention.mean(dim=1))
    source_distribution = normalize_distribution(source_distribution)
    return F.kl_div(torch.log(source_distribution + EPS), target_distribution.detach(), reduction="batchmean", )


def train_one_epoch(learner, vqa_head, feature_model, proxy, loader, signal_cache, optimizer, device, ):
    learner.train()
    vqa_head.train()
    total_loss = 0.0
    total_vqa = 0.0
    total_suff = 0.0
    total_causal = 0.0
    total_correct = 0
    total_agreement = 0
    total_samples = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        dataset_indices = batch["dataset_index"]
        with torch.no_grad():
            (z_full, q, grounding_current,) = feature_model.extract(images, questions, )
            full_logits = proxy(z_full, q, )
            (grounding, proxy_attention, causal,) = get_signal_batch(signal_cache, dataset_indices, device, )
            guidance_target = build_guidance_target(grounding, proxy_attention, causal, )
        (z_min, latent_attention,) = learner(z_full, q, )
        minimal_logits = vqa_head(z_min, q, )
        loss_vqa = F.cross_entropy(minimal_logits, labels, )
        loss_suff = sufficiency_kl_loss(full_logits, minimal_logits, )
        loss_causal = causal_guidance_loss(latent_attention, guidance_target, )
        loss = (LAMBDA_VQA * loss_vqa + LAMBDA_SUFF * loss_suff + LAMBDA_CAUSAL * loss_causal)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(learner.parameters()) + list(vqa_head.parameters()), max_norm=5.0, )
        optimizer.step()
        batch_size = labels.size(0)
        minimal_pred = minimal_logits.argmax(dim=-1)
        full_pred = full_logits.argmax(dim=-1)
        total_loss += float(loss.item()) * batch_size
        total_vqa += float(loss_vqa.item()) * batch_size
        total_suff += float(loss_suff.item()) * batch_size
        total_causal += float(loss_causal.item()) * batch_size
        total_correct += int((minimal_pred == labels).sum().item())
        total_agreement += int((minimal_pred == full_pred).sum().item())
        total_samples += batch_size
    return {"loss": total_loss / total_samples, "vqa_loss": total_vqa / total_samples,
            "sufficiency_loss": total_suff / total_samples, "causal_loss": total_causal / total_samples,
            "accuracy": total_correct / total_samples, "agreement": total_agreement / total_samples, }


@torch.no_grad()
def evaluate(learner, vqa_head, feature_model, proxy, loader, signal_cache, device, ):
    learner.eval()
    vqa_head.eval()
    total_samples = 0
    full_correct = 0
    minimal_correct = 0
    agreement = 0
    kl_sum = 0.0
    causal_kl_sum = 0.0
    full_true_prob_sum = 0.0
    minimal_true_prob_sum = 0.0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        dataset_indices = batch["dataset_index"]
        (z_full, q, grounding_current,) = feature_model.extract(images, questions, )
        full_logits = proxy(z_full, q, )
        (grounding, proxy_attention, causal,) = get_signal_batch(signal_cache, dataset_indices, device, )
        guidance_target = build_guidance_target(grounding, proxy_attention, causal, )
        (z_min, latent_attention,) = learner(z_full, q, )
        minimal_logits = vqa_head(z_min, q, )
        full_probs = F.softmax(full_logits, dim=-1, )
        minimal_probs = F.softmax(minimal_logits, dim=-1, )
        full_pred = full_logits.argmax(dim=-1)
        minimal_pred = minimal_logits.argmax(dim=-1)
        batch_size = labels.size(0)
        rows = torch.arange(batch_size, device=device, )
        sample_kl = F.kl_div(F.log_softmax(minimal_logits, dim=-1, ), F.softmax(full_logits, dim=-1, ),
                             reduction="none", ).sum(dim=-1)
        source_distribution = normalize_distribution(latent_attention.mean(dim=1))
        sample_causal_kl = F.kl_div(torch.log(source_distribution + EPS), guidance_target, reduction="none", ).sum(
            dim=-1)
        full_true_prob = full_probs[rows, labels,]
        minimal_true_prob = minimal_probs[rows, labels,]
        total_samples += batch_size
        full_correct += int((full_pred == labels).sum().item())
        minimal_correct += int((minimal_pred == labels).sum().item())
        agreement += int((minimal_pred == full_pred).sum().item())
        kl_sum += float(sample_kl.sum().item())
        causal_kl_sum += float(sample_causal_kl.sum().item())
        full_true_prob_sum += float(full_true_prob.sum().item())
        minimal_true_prob_sum += float(minimal_true_prob.sum().item())
    full_accuracy = (full_correct / total_samples)
    minimal_accuracy = (minimal_correct / total_samples)
    return {"full_accuracy": full_accuracy, "minimal_accuracy": minimal_accuracy,
            "accuracy_retention": (minimal_accuracy / full_accuracy if full_accuracy > 0 else 0.0),
            "prediction_agreement": agreement / total_samples, "sufficiency_kl": kl_sum / total_samples,
            "causal_guidance_kl": causal_kl_sum / total_samples,
            "full_true_class_probability": full_true_prob_sum / total_samples,
            "minimal_true_class_probability": minimal_true_prob_sum / total_samples, }


def train_latent_budget(num_latents, feature_model, proxy, train_loader, val_loader, train_cache, val_cache, visual_dim,
                        question_dim, device, ):
    print("\n" + "=" * 96)
    print(f"TRAINING LATENT MCSR | K={num_latents}")
    print("=" * 96)
    learner = (
        MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=num_latents,
                                           num_heads=NUM_HEADS, dropout=DROPOUT, ).to(device))
    vqa_head = (MinimalRepresentationVQAHead(visual_dim=visual_dim, question_dim=question_dim,
                                             hidden_dim=MINIMAL_VQA_HIDDEN_DIM, num_classes=NUM_CLASSES,
                                             dropout=DROPOUT, ).to(device))
    optimizer = torch.optim.AdamW(list(learner.parameters()) + list(vqa_head.parameters()), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY, )
    best_val_score = None
    best_epoch = -1
    per_k_checkpoint = (OUTPUT_DIR / f"latent_mcsr_K{num_latents}_best.pth")
    epochs_without_improvement = 0
    for epoch in range(1, NUM_EPOCHS + 1, ):
        train_metrics = train_one_epoch(learner, vqa_head, feature_model, proxy, train_loader, train_cache, optimizer,
                                        device, )
        val_metrics = evaluate(learner, vqa_head, feature_model, proxy, val_loader, val_cache, device, )
        # Prioritize prediction agreement + accuracy retention,
        # mildly penalize sufficiency KL.
        val_score = (val_metrics["prediction_agreement"] + val_metrics["accuracy_retention"] - 0.10 * val_metrics[
            "sufficiency_kl"])
        print(f"\nEpoch {epoch:03d}/{NUM_EPOCHS}")
        print(f"  Train loss        : "f"{train_metrics['loss']:.5f}")
        print(f"  Train acc         : "f"{train_metrics['accuracy']:.4f}")
        print(f"  Train agreement   : "f"{train_metrics['agreement']:.4f}")
        print(f"  Val full acc      : "f"{val_metrics['full_accuracy']:.4f}")
        print(f"  Val Z_min acc     : "f"{val_metrics['minimal_accuracy']:.4f}")
        print(f"  Val retention     : "f"{100.0 * val_metrics['accuracy_retention']:.2f}%")
        print(f"  Val agreement     : "f"{val_metrics['prediction_agreement']:.4f}")
        print(f"  Sufficiency KL    : "f"{val_metrics['sufficiency_kl']:.6f}")
        print(f"  Causal guidance KL: "f"{val_metrics['causal_guidance_kl']:.6f}")
        if (best_val_score is None or val_score > best_val_score):
            best_val_score = float(val_score)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"architecture": "latent_mcsr", "dataset": "VQA-RAD", "split_file": str(SPLIT_INFO_PATH),
                        "num_latents": int(num_latents), "best_epoch": int(epoch),
                        "learner_state_dict": learner.state_dict(), "vqa_head_state_dict": vqa_head.state_dict(),
                        "model_config": {"visual_dim": int(visual_dim), "question_dim": int(question_dim),
                                         "num_latents": int(num_latents), "num_heads": int(NUM_HEADS),
                                         "dropout": float(DROPOUT), }, "validation": val_metrics, },
                       str(per_k_checkpoint), )
            print("  >>> Saved new best latent checkpoint:")
            print(f"      {per_k_checkpoint}")
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping for "
                  f"K={num_latents}.")
            break
    checkpoint = torch.load(str(per_k_checkpoint), map_location=device, )
    learner.load_state_dict(checkpoint["learner_state_dict"])
    vqa_head.load_state_dict(checkpoint["vqa_head_state_dict"])
    final_metrics = evaluate(learner, vqa_head, feature_model, proxy, val_loader, val_cache, device, )
    final_metrics["num_latents"] = int(num_latents)
    final_metrics["best_epoch"] = int(checkpoint["best_epoch"])
    final_metrics["latent_fraction"] = (num_latents / NUM_VISUAL_TOKENS)
    final_metrics["nominal_token_reduction"] = (1.0 - num_latents / NUM_VISUAL_TOKENS)
    final_metrics["eligible"] = bool(final_metrics["accuracy_retention"] >= MIN_ACCURACY_RETENTION and final_metrics[
        "prediction_agreement"] >= MIN_PREDICTION_AGREEMENT)
    print("\n" + "-" * 96)
    print(f"FINAL K={num_latents}")
    print("-" * 96)
    print(f"Full accuracy            : "
          f"{final_metrics['full_accuracy']:.4f}")
    print(f"Latent Z_min accuracy    : "
          f"{final_metrics['minimal_accuracy']:.4f}")
    print(f"Accuracy retention       : "
          f"{100.0 * final_metrics['accuracy_retention']:.2f}%")
    print(f"Prediction agreement     : "
          f"{final_metrics['prediction_agreement']:.4f}")
    print(f"Latent tokens            : "
          f"{num_latents} / {NUM_VISUAL_TOKENS}")
    print(f"Nominal token reduction  : "
          f"{100.0 * final_metrics['nominal_token_reduction']:.2f}%")
    print(f"Sufficiency KL           : "
          f"{final_metrics['sufficiency_kl']:.6f}")
    print(f"Causal guidance KL       : "
          f"{final_metrics['causal_guidance_kl']:.6f}")
    print(f"Eligible                 : "
          f"{final_metrics['eligible']}")
    return (final_metrics, per_k_checkpoint,)


def main():
    print("\n" + "=" * 96)
    print("CAUSALSPLIT-VQA - VQA-RAD STAGE 4")
    print("LATENT MINIMAL CAUSALLY SUFFICIENT REPRESENTATION LEARNING")
    print("=" * 96)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("VQA-RAD root:", VQARAD_ROOT, )
    print("\nLatent budgets:", LATENT_BUDGETS, )
    print("\nLoading VQA-RAD fixed single-split datasets...")
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"VQA-RAD image folder not found:\n{IMAGE_FOLDER}")
    (train_records, val_records, test_records,) = load_fixed_split_records()
    train_base = VQARadDataset(train_records)
    val_base = VQARadDataset(val_records)
    train_dataset = IndexedDataset(train_base)
    val_dataset = IndexedDataset(val_base)
    print("Train samples:", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              collate_fn=collate_fn, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            collate_fn=collate_fn, )
    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = (FrozenFeatureModel().to(device))
    load_grounder_checkpoint(feature_model, GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for parameter in feature_model.parameters():
        parameter.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    print("\nVisual dimension:", visual_dim, )
    print("Question dimension:", question_dim, )
    print("\nLoading frozen Step-2 proxy...")
    proxy = (QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=PROXY_HIDDEN_DIM,
                                      num_classes=NUM_CLASSES, ).to(device))
    load_proxy_checkpoint(proxy, PROXY_CHECKPOINT, device, )
    proxy.eval()
    for parameter in proxy.parameters():
        parameter.requires_grad = False
    print("\nPreparing VQA-RAD guidance caches...")
    train_cache = load_or_generate_signal_cache(path=TRAIN_SIGNAL_CACHE, dataset=train_base,
                                                feature_model=feature_model, proxy=proxy, device=device, )
    val_cache = load_or_generate_signal_cache(path=VAL_SIGNAL_CACHE, dataset=val_base, feature_model=feature_model,
                                              proxy=proxy, device=device, )
    print("Train cache:", TRAIN_SIGNAL_CACHE, )
    print("Validation cache:", VAL_SIGNAL_CACHE, )
    all_results = []
    checkpoints = {}
    for num_latents in LATENT_BUDGETS:
        metrics, checkpoint_path = train_latent_budget(num_latents=num_latents, feature_model=feature_model,
                                                       proxy=proxy, train_loader=train_loader, val_loader=val_loader,
                                                       train_cache=train_cache, val_cache=val_cache,
                                                       visual_dim=visual_dim, question_dim=question_dim,
                                                       device=device, )
        all_results.append(metrics)
        checkpoints[int(num_latents)] = checkpoint_path
    eligible_results = [result for result in all_results if result["eligible"]]
    if eligible_results:
        selected_result = sorted(eligible_results, key=lambda x: x["num_latents"], )[0]
        selection_reason = ("smallest_eligible_latent_budget")
    else:
        selected_result = max(all_results, key=lambda x: (
                    x["accuracy_retention"] + x["prediction_agreement"] - 0.10 * x["sufficiency_kl"]), )
        selection_reason = ("fallback_best_utility")
    selected_k = int(selected_result["num_latents"])
    selected_checkpoint_path = checkpoints[selected_k]
    selected_checkpoint = torch.load(str(selected_checkpoint_path), map_location="cpu", )
    torch.save(selected_checkpoint, str(BEST_MODEL_PATH), )
    summary = {"architecture": "latent_mcsr", "dataset": "VQA-RAD", "split_file": str(SPLIT_INFO_PATH),
               "proxy_checkpoint": str(PROXY_CHECKPOINT), "grounding_checkpoint": str(GROUNDING_CHECKPOINT),
               "original_visual_tokens": int(NUM_VISUAL_TOKENS),
               "tested_latent_budgets": [int(x) for x in LATENT_BUDGETS],
               "minimum_accuracy_retention": float(MIN_ACCURACY_RETENTION),
               "minimum_prediction_agreement": float(MIN_PREDICTION_AGREEMENT), "selection_reason": selection_reason,
               "selected_k": int(selected_k), "selected_result": selected_result, "all_results": all_results,
               "best_model_path": str(BEST_MODEL_PATH), }
    with open(RESULTS_PATH, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    print("\n" + "=" * 96)
    print("FINAL LATENT-MCSR STAGE-4 RESULTS")
    print("=" * 96)
    print("\nBudget comparison:")
    print("K    FullAcc   ZminAcc   Retention   Agreement   KL        Reduction   Eligible")
    print("-" * 90)
    for result in all_results:
        print(f"{result['num_latents']:<4d} "
              f"{result['full_accuracy']:<9.4f} "
              f"{result['minimal_accuracy']:<9.4f} "
              f"{100.0 * result['accuracy_retention']:<10.2f}% "
              f"{result['prediction_agreement']:<11.4f} "
              f"{result['sufficiency_kl']:<9.5f} "
              f"{100.0 * result['nominal_token_reduction']:<10.2f}% "
              f"{str(result['eligible'])}")
    print("\nSelected latent budget K :", selected_k, )
    print("Selection reason         :", selection_reason, )
    print("Selected Z_min shape     : "f"[B, {selected_k}, {visual_dim}]")
    print("Original Z shape         : "f"[B, {NUM_VISUAL_TOKENS}, {visual_dim}]")
    print("Nominal token reduction  : "f"{100.0 * selected_result['nominal_token_reduction']:.2f}%")
    print("Full accuracy            : "f"{selected_result['full_accuracy']:.4f}")
    print("Z_min accuracy           : "f"{selected_result['minimal_accuracy']:.4f}")
    print("Prediction agreement     : "f"{selected_result['prediction_agreement']:.4f}")
    print("Sufficiency KL           : "f"{selected_result['sufficiency_kl']:.6f}")
    print("\nBest latent model saved:")
    print(BEST_MODEL_PATH)
    print("\nResults saved:")
    print(RESULTS_PATH)
    print("\nIMPORTANT:")
    print("This result is the NEW latent-MCSR result.")
    print("You should NOT see 'selected token range' or a "
          "variable selected-token count.")
    print("The next code step is causal sufficiency/necessity "
          "verification using 6_verify_latent_mcsr.py.")
    print("=" * 96 + "\n")


if __name__ == "__main__":
    main()
