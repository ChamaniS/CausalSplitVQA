# ============================================================
# 3_test_counterfactuals.py
#
# CausalSplit-VQA - PathVQA
#
# TARGET + MATCHED CONTROL COUNTERFACTUAL CAUSAL-EVIDENCE ANALYSIS
#
# Adapted from the SLAKE version for the PathVQA pipeline.
#
# INPUTS
# ------
# 1) PathVQA Hugging Face DatasetDict saved on disk
# 2) proxy_attention_best.pth
# 3) grounding_question_specific_enhanced.pth
#
# IMPORTANT
# ---------
# The PathVQA grounding model was trained with proxy-attention
# pseudo-grounding because PathVQA has no pixel-level grounding masks.
#
# This counterfactual stage itself does NOT use pseudo GT masks.
# It uses:
#
#   - learned question-guided grounding G_i
#   - frozen proxy VQA response
#   - target vs matched-control feature interventions
#
# For each sample:
#
#   1) Compute ViT patch tokens Z, question embedding q,
#      and learned grounding G.
#
#   2) Build overlapping spatial groups on the 14x14 token grid.
#
#   3) Replace each candidate group by a neutral token feature.
#
#   4) Measure how much the frozen proxy's probability,
#      distribution, and attention change.
#
#   5) Target group:
#      strongest counterfactual effect among high-grounding groups.
#
#   6) Control group:
#      matched non-overlapping low-grounding group.
#
#   7) Correct the group effect by the mean low-grounding
#      control reference.
#
#   8) Aggregate overlapping group effects into a 196-token
#      causal-evidence signal for the next minimal-representation stage.
#
# OUTPUTS
# -------
# counterfactual_evidence_results_pathvqa.json
# counterfactual_signals_for_minimal_representation_pathvqa.json
# step4_counterfactual_evidence_visualizations_pathvqa/
# ============================================================
import sys
import math
import json
import random
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = (SCRIPT_DIR if (SCRIPT_DIR / "causalsplit").exists() else SCRIPT_DIR.parent)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

PATHVQA_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")
PROXY_MODEL_PATH = (PROJECT_ROOT / "proxy_attention_best.pth")
GROUNDING_MODEL_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced.pth")
OUTPUT_FILE = (PROJECT_ROOT / "counterfactual_evidence_results_pathvqa.json")
VIS_DIR = (PROJECT_ROOT / "step4_counterfactual_evidence_visualizations_pathvqa")
STEP5_SIGNAL_FILE = (PROJECT_ROOT / "counterfactual_signals_for_minimal_representation_pathvqa.json")

GRID_SIZE = 14
NUM_VISUAL_TOKENS = (GRID_SIZE * GRID_SIZE)
IMAGE_SIZE = 224
GROUP_SIZE = 3
GROUP_STRIDE = 2
TARGET_GROUNDING_FRACTION = 0.25
CONTROL_GROUNDING_FRACTION = 0.25
SAVE_VISUALIZATIONS = True
NUM_VISUALIZATIONS = 5
NUM_SAMPLES = None
BATCH_SIZE = 1
NUM_WORKERS = 0
SEED = 42
EPS = 1e-8
PROXY_HIDDEN_DIM = 256
NUM_CLASSES = 2
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"

IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE,)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406, ], std=[0.229, 0.224, 0.225, ], ), ])

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class PathVQADataset(Dataset):
    """
    PathVQA binary Yes/No dataset.
    Expected Hugging Face DatasetDict fields:
        image
        question
        answer
    Label mapping:
        NO  -> 0
        YES -> 1
    """
    def __init__(self, dataset_dict, split, transform=None, ):
        super().__init__()
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
            f"Available splits: "
            f"{list(dataset_dict.keys())}")
        self.dataset = dataset_dict[split]
        self.split = split
        self.transform = transform
        required_columns = {"image", "question", "answer", }
        missing_columns = (required_columns - set(self.dataset.column_names))
        if missing_columns:
            raise KeyError(f"PathVQA split '{split}' "
            f"is missing required columns: "
            f"{sorted(missing_columns)}\n"
            f"Available columns: "
            f"{self.dataset.column_names}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for source_index, answer in enumerate(self.dataset["answer"]):
            answer = self.normalize_answer(answer)
            if answer == "yes":
                self.indices.append(source_index)
                self.labels.append(1)
                yes_count += 1
            elif answer == "no":
                self.indices.append(source_index)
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
    @staticmethod
    def stable_image_id(pil_image, source_index, ):
        filename = getattr(pil_image, "filename", None, )
        if filename:
            return Path(filename).name
        small = (pil_image.convert("RGB").resize((64, 64)))
        array = np.asarray(small, dtype=np.uint8, )
        digest = hashlib.md5(array.tobytes()).hexdigest()
        return (f"pathvqa_{digest}")
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        source_index = (self.indices[index])
        sample = (self.dataset[source_index])
        pil_image = (sample["image"].convert("RGB"))
        image_id = (self.stable_image_id(pil_image, source_index, ))
        image = pil_image
        if self.transform is not None:
            image = (self.transform(image))
        question = (str(sample["question"]).strip())
        answer = (str(sample["answer"]).strip())
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {"image": image, "question": question, "answer": answer, "label": label, "image_id": image_id,
            "source_index": source_index, }


def collate(batch):
    return {"image": torch.stack([x["image"] for x in batch]), "question": [x["question"] for x in batch],
        "answer": [x["answer"] for x in batch], "label": torch.stack([x["label"] for x in batch]).long(),
        "image_id": [x["image_id"] for x in batch], "source_index": [x["source_index"] for x in batch], }


def keep_patch_tokens_only(x):
    if x.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], "
        f"got {tuple(x.shape)}")
    if x.size(1) == NUM_VISUAL_TOKENS:
        return x
    if x.size(1) == NUM_VISUAL_TOKENS + 1:
        return x[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 ViT tokens, "
    f"got {x.size(1)}")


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
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        q_exp = q.unsqueeze(1)
        gated_v = (v * self.question_gate(q).unsqueeze(1))
        fused = torch.cat([gated_v, q_exp.expand_as(gated_v), gated_v * q_exp, torch.abs(gated_v - q_exp), ], dim=-1, )
        return torch.sigmoid(self.fusion(fused).squeeze(-1))


class GroundingFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name=DISTILBERT_MODEL_NAME))
        self.grounder = (
            EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                hidden_dim=256, dropout=0.10, ))
    def forward(self, images, questions, ):
        with torch.no_grad():
            z = (keep_patch_tokens_only(self.vision_encoder(images)))
            q = (self.question_encoder(questions, images.device, ))
        g = self.grounder(z, q, )
        if (z.size(1) != NUM_VISUAL_TOKENS or g.size(1) != NUM_VISUAL_TOKENS):
            raise RuntimeError(f"Expected 196 spatial "
            f"tokens/scores, got "
            f"z={z.shape}, "
            f"g={g.shape}")
        return (z, q, g,)


class QuestionConditionedProxy(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, ):
        super().__init__()
        self.hidden_dim = (hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes, ), )
    def forward(self, visual_tokens, question_embedding, return_attention=False, ):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = ((v * q.unsqueeze(1)).sum(-1) / math.sqrt(self.hidden_dim))
        attn = F.softmax(scores, dim=1, )
        v_att = (attn.unsqueeze(-1) * v).sum(1)
        fused = torch.cat([v_att, q, v_att * q, ], dim=-1, )
        logits = self.classifier(fused)
        return ((logits, attn,) if return_attention else logits)


def unwrap_state_dict(checkpoint, preferred_keys, ):
    if not isinstance(checkpoint, dict, ):
        return checkpoint
    for key in preferred_keys:
        if key in checkpoint:
            return checkpoint[key]
    tensor_values = sum(isinstance(value, torch.Tensor, ) for value in checkpoint.items())
    if (len(checkpoint) > 0 and all(isinstance(value, torch.Tensor, ) for value in checkpoint.values())):
        return checkpoint
    raise RuntimeError("Could not identify a state_dict "
                       "inside checkpoint.")

def clean_optional_prefix(state_dict, prefix, ):
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith(prefix):
            new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned

def load_grounding_checkpoint(model, path, device, ):
    checkpoint = torch.load(path, map_location=device, )
    if isinstance(checkpoint, dict, ):
        if ("grounder_state_dict" in checkpoint):
            checkpoint = (checkpoint["grounder_state_dict"])
        elif ("state_dict" in checkpoint):
            checkpoint = (checkpoint["state_dict"])
        elif ("model_state_dict" in checkpoint):
            checkpoint = (checkpoint["model_state_dict"])
    checkpoint = (clean_optional_prefix(checkpoint, "grounder.", ))
    model.grounder.load_state_dict(checkpoint, strict=True, )

def load_proxy_checkpoint(proxy, path, device, ):
    checkpoint = torch.load(path, map_location=device, )
    if isinstance(checkpoint, dict, ):
        if ("proxy_state_dict" in checkpoint):
            checkpoint = checkpoint["proxy_state_dict"]
        elif ("model_state_dict" in checkpoint):
            checkpoint = checkpoint["model_state_dict"]
        elif ("state_dict" in checkpoint):
            checkpoint = checkpoint["state_dict"]
    proxy.load_state_dict(checkpoint, strict=True, )


def build_overlapping_groups():
    groups = []
    for r0 in range(0, GRID_SIZE, GROUP_STRIDE, ):
        for c0 in range(0, GRID_SIZE, GROUP_STRIDE, ):
            group = []
            for r in range(r0, min(r0 + GROUP_SIZE, GRID_SIZE, ), ):
                for c in range(c0, min(c0 + GROUP_SIZE, GRID_SIZE, ), ):
                    group.append(r * GRID_SIZE + c)
            if group:
                groups.append(group)
    return groups

def compute_neutral_token(z, grounding, ):
    """
    Neutral token = mean feature of the lowest-grounding half
    of the 196 spatial tokens.
    """
    low_idx = torch.topk(grounding, k=z.size(0) // 2, largest=False, ).indices
    return (z[low_idx].mean(0, keepdim=True, ))

def create_cf_batch(z, groups, neutral, ):
    batch = (z.unsqueeze(0).repeat(len(groups), 1, 1, ))
    for j, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=z.device, )
        batch[j, idx] = neutral
    return batch

def group_grounding_scores(grounding, groups, ):
    out = []
    for group in groups:
        idx = torch.tensor(group, dtype=torch.long, device=grounding.device, )
        out.append(grounding[idx].mean())
    return torch.stack(out)

def fraction_ids(values, fraction, largest, ):
    k = max(1, int(math.ceil(values.numel() * fraction)), )
    return torch.topk(values, k=k, largest=largest, ).indices

def choose_target(groups, group_effect, group_grounding, ):
    """
    First restrict to high-grounding groups.
    Then choose the strongest counterfactual effect.
    """
    high_ids = fraction_ids(group_grounding, TARGET_GROUNDING_FRACTION, True, )
    best_local = torch.argmax(group_effect[high_ids])
    target_id = int(high_ids[best_local].item())
    return (target_id, high_ids,)

def choose_control(groups, target_id, group_effect, group_grounding, ):
    """
    Low-grounding matched control.
    Preference:
    1) same size
    2) non-overlapping
    3) among valid controls choose the largest-effect one
    """
    low_ids = fraction_ids(group_grounding, CONTROL_GROUNDING_FRACTION, False, )
    target = groups[target_id]
    target_set = set(target)
    valid = []
    for gid in (low_ids.detach().cpu().tolist()):
        if gid == target_id:
            continue
        group = groups[gid]
        if (len(group) == len(target) and len(target_set.intersection(set(group))) == 0):
            valid.append(gid)
    if not valid:
        for gid in (low_ids.detach().cpu().tolist()):
            if (gid != target_id and len(groups[gid]) == len(target)):
                valid.append(gid)
    if not valid:
        valid = [gid for gid in (low_ids.detach().cpu().tolist()) if gid != target_id]
    if not valid:
        raise RuntimeError("No control group found.")
    ids = torch.tensor(valid, device=group_effect.device, dtype=torch.long, )
    control_id = int(ids[torch.argmax(group_effect[ids])].item())
    return (control_id, low_ids,)

def js_divergence_batch(p, q, ):
    p = torch.clamp(p, min=EPS, )
    q = torch.clamp(q, min=EPS, )
    p = (p / p.sum())
    q = (q / q.sum(-1, keepdim=True, ))
    p = (p.unsqueeze(0).expand_as(q))
    m = (0.5 * (p + q))
    return (0.5 * ((p * torch.log(p / m)).sum(-1) + (q * torch.log(q / m)).sum(-1)))

def normalize(x):
    return ((x - x.min()) / (x.max() - x.min() + EPS))

def aggregate_group_signal_to_tokens(group_signal, groups, num_tokens=NUM_VISUAL_TOKENS, ):
    """
    Convert overlapping group-level counterfactual evidence into
    one token-level causal signal.
    Each token receives the mean corrected effect of all groups
    containing that token.
    """
    token_sum = torch.zeros(num_tokens, dtype=group_signal.dtype, device=group_signal.device, )
    token_count = torch.zeros(num_tokens, dtype=group_signal.dtype, device=group_signal.device, )
    for gid, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=group_signal.device, )
        token_sum[idx] += group_signal[gid]
        token_count[idx] += 1.0
    return (token_sum / token_count.clamp_min(1.0))

def unnormalize_image(image):
    mean = torch.tensor([0.485, 0.456, 0.406, ]).view(3, 1, 1, )
    std = torch.tensor([0.229, 0.224, 0.225, ]).view(3, 1, 1, )
    x = torch.clamp(image.detach().cpu() * std + mean, 0, 1, )
    return (x.permute(1, 2, 0, ).numpy())

def mask_from_indices(indices):
    x = torch.zeros(NUM_VISUAL_TOKENS)
    x[torch.tensor(indices, dtype=torch.long, )] = 1.0
    return x.view(GRID_SIZE, GRID_SIZE, )

def upsample(grid, mode="nearest", ):
    x = (grid.float().unsqueeze(0).unsqueeze(0))
    if mode == "bilinear":
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE,), mode="bilinear", align_corners=False, )
    else:
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE,), mode="nearest", )
    return (x[0, 0].cpu().numpy())

def save_figure(candidate, rank, ):
    image = unnormalize_image(candidate["image"])
    gmap = upsample(candidate["grounding"].view(GRID_SIZE, GRID_SIZE, ), "bilinear", )
    tmap = upsample(mask_from_indices(candidate["target_indices"]))
    cmap = upsample(mask_from_indices(candidate["control_indices"]))
    fig, ax = plt.subplots(1, 5, figsize=(18, 4.5,), )
    ax[0].imshow(image)
    ax[0].set_title("Original")
    ax[0].axis("off")
    ax[1].imshow(image)
    ax[1].imshow(gmap, alpha=0.5, vmin=0, vmax=1, )
    ax[1].set_title("Question-Guided\nGrounding")
    ax[1].axis("off")
    ax[2].imshow(image)
    ax[2].imshow(tmap, alpha=0.55, vmin=0, vmax=1, )
    ax[2].set_title(f"Grounded Target CF\n"
    f"Δt={candidate['dt']:.4f}")
    ax[2].axis("off")
    ax[3].imshow(image)
    ax[3].imshow(cmap, alpha=0.55, vmin=0, vmax=1, )
    ax[3].set_title(f"Low-Grounding Control CF\n"
    f"Δc={candidate['dc']:.4f}")
    ax[3].axis("off")
    ax[4].bar(["Original", "Target CF", "Control CF", ], candidate["probs"], )
    ax[4].set_ylim(0, 1, )
    ax[4].set_ylabel("Proxy P(original class)")
    ax[4].set_title(f"Counterfactual Response\n"
    f"Δt-Δc="
    f"{candidate['gap']:.4f}")
    ax[4].tick_params(axis="x", rotation=20, )
    fig.suptitle(f"CausalSplit-VQA Counterfactual Analysis | "
    f"PathVQA\n"
    f"Q: {candidate['question']}\n"
    f"GT={candidate['answer']} | "
    f"Proxy={candidate['pred_name']} | "
    f"{candidate['image_id']}", fontsize=10, )
    plt.tight_layout(rect=[0, 0, 1, 0.82, ])
    VIS_DIR.mkdir(parents=True, exist_ok=True, )
    path = (VIS_DIR / f"rank_{rank:02d}_"
    f"gap_{candidate['gap']:.4f}.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", )
    plt.close(fig)
    return str(path)

def label_name(index):
    return ("Yes" if int(index) == 1 else "No")

def main():
    print("\n" + "=" * 78)
    print("CausalSplit-VQA - PathVQA Counterfactual Analysis")
    print("TARGET + MATCHED CONTROL COUNTERFACTUAL "
          "CAUSAL-EVIDENCE ANALYSIS")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    if not PATHVQA_ROOT.exists():
        raise FileNotFoundError(f"Missing PathVQA dataset:\n"
        f"{PATHVQA_ROOT}")
    for path in [PROXY_MODEL_PATH, GROUNDING_MODEL_PATH, ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint: "
            f"{path}")

    print("\nLoading PathVQA DatasetDict...")
    dataset_dict = load_from_disk(str(PATHVQA_ROOT))
    print("Available splits:", list(dataset_dict.keys()))
    dataset = PathVQADataset(dataset_dict=dataset_dict, split="validation", transform=IMAGE_TRANSFORM, )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate,
        pin_memory=torch.cuda.is_available(), )
    print("\nBinary validation samples:", len(dataset))

    feature_model = (GroundingFeatureModel().to(device))
    load_grounding_checkpoint(feature_model, GROUNDING_MODEL_PATH, device, )
    feature_model.eval()
    for parameter in (feature_model.parameters()):
        parameter.requires_grad = False

    proxy = (QuestionConditionedProxy(visual_dim=feature_model.vision_encoder.dim,
        question_dim=feature_model.question_encoder.dim, hidden_dim=PROXY_HIDDEN_DIM, num_classes=NUM_CLASSES, ).to(
        device))
    load_proxy_checkpoint(proxy, PROXY_MODEL_PATH, device, )
    proxy.eval()
    for parameter in (proxy.parameters()):
        parameter.requires_grad = False

    groups = build_overlapping_groups()
    print("Counterfactual groups:", len(groups))
    rows = []
    vis_candidates = []
    stats = {"n": 0, "correct": 0, "dt": 0.0, "dc": 0.0, "tjs": 0.0, "cjs": 0.0, "tatt": 0.0, "catt": 0.0, "tflip": 0,
        "cflip": 0, "t_gt_c": 0, "high": 0.0, "low": 0.0, "ctrl_ref": 0.0, "corr_mean": 0.0, "corr_max": 0.0, }
    correct_stats = {"n": 0, "dt": 0.0, "dc": 0.0, "tflip": 0, "cflip": 0, "t_gt_c": 0, }

    with torch.no_grad():
        for sample_idx, batch in enumerate(loader):
            if (NUM_SAMPLES is not None and sample_idx >= NUM_SAMPLES):
                break
            images = (batch["image"].to(device, non_blocking=True, ))
            questions = (batch["question"])
            (z_b, q_b, g_b,) = feature_model(images, questions, )
            z = z_b[0]
            q = q_b[0]
            grounding = g_b[0]

            neutral = compute_neutral_token(z, grounding, )
            (orig_logits, orig_attn_b,) = proxy(z.unsqueeze(0), q.unsqueeze(0), return_attention=True, )
            orig_prob = F.softmax(orig_logits, dim=-1, )[0]
            orig_attn = orig_attn_b[0]
            orig_class = int(orig_prob.argmax().item())
            orig_conf = (orig_prob[orig_class])

            cf_z = create_cf_batch(z, groups, neutral, )
            cf_q = (q.unsqueeze(0).repeat(len(groups), 1, ))
            (cf_logits, cf_attn,) = proxy(cf_z, cf_q, return_attention=True, )
            cf_prob = F.softmax(cf_logits, dim=-1, )

            group_effect = torch.abs(orig_conf - cf_prob[:, orig_class])
            group_js = js_divergence_batch(orig_prob, cf_prob, )
            group_attn_change = torch.abs(cf_attn - orig_attn.unsqueeze(0)).mean(1)
            group_grounding = (group_grounding_scores(grounding, groups, ))

            (target_id, high_ids,) = choose_target(groups, group_effect, group_grounding, )
            (control_id, low_ids,) = choose_control(groups, target_id, group_effect, group_grounding, )

            control_reference = (group_effect[low_ids].mean())
            corrected_effect = torch.clamp(group_effect - control_reference, min=0.0, )
            normalized_corrected_effect = (normalize(corrected_effect))
            token_causal_evidence = (aggregate_group_signal_to_tokens(corrected_effect, groups, ))
            token_causal_evidence_norm = (normalize(token_causal_evidence))

            dt = float(group_effect[target_id].item())
            dc = float(group_effect[control_id].item())
            gap = (dt - dc)
            tjs = float(group_js[target_id].item())
            cjs = float(group_js[control_id].item())
            tatt = float(group_attn_change[target_id].item())
            catt = float(group_attn_change[control_id].item())
            target_pred = int(cf_prob[target_id].argmax().item())
            control_pred = int(cf_prob[control_id].argmax().item())
            tflip = (target_pred != orig_class)
            cflip = (control_pred != orig_class)
            true_label = int(batch["label"][0].item())
            correct = (orig_class == true_label)
            high_mean = float(group_effect[high_ids].mean().item())
            low_mean = float(group_effect[low_ids].mean().item())

            stats["n"] += 1
            stats["correct"] += int(correct)
            stats["dt"] += dt
            stats["dc"] += dc
            stats["tjs"] += tjs
            stats["cjs"] += cjs
            stats["tatt"] += tatt
            stats["catt"] += catt
            stats["tflip"] += int(tflip)
            stats["cflip"] += int(cflip)
            stats["t_gt_c"] += int(dt > dc)
            stats["high"] += high_mean
            stats["low"] += low_mean
            stats["ctrl_ref"] += float(control_reference.item())
            stats["corr_mean"] += float(corrected_effect.mean().item())
            stats["corr_max"] += float(corrected_effect.max().item())
            if correct:
                correct_stats["n"] += 1
                correct_stats["dt"] += dt
                correct_stats["dc"] += dc
                correct_stats["tflip"] += int(tflip)
                correct_stats["cflip"] += int(cflip)
                correct_stats["t_gt_c"] += int(dt > dc)

            row = {"sample_index": sample_idx, "source_index": batch["source_index"][0],
                "image_id": batch["image_id"][0], # Compatibility alias for later code adapted
                # from SLAKE.
                "img_name": batch["image_id"][0], "question": batch["question"][0], "answer": batch["answer"][0],
                "true_label": true_label, "proxy_prediction": orig_class,
                "proxy_prediction_name": label_name(orig_class), "original_correct": bool(correct),
                "original_probability": orig_prob.cpu().tolist(), "target_group_id": target_id,
                "target_indices": groups[target_id], "target_grounding": float(group_grounding[target_id].item()),
                "control_group_id": control_id, "control_indices": groups[control_id],
                "control_grounding": float(group_grounding[control_id].item()), "delta_target": dt, "delta_control": dc,
                "delta_gap": gap, "target_js": tjs, "control_js": cjs, "target_attention_change": tatt,
                "control_attention_change": catt, "target_flip": bool(tflip), "control_flip": bool(cflip),
                "mean_high_grounding_group_effect": high_mean, "mean_low_grounding_group_effect": low_mean,
                "control_reference_effect": float(control_reference.item()), # Group-level diagnostics.
                "group_grounding": group_grounding.cpu().tolist(), "group_effect": group_effect.cpu().tolist(),
                "corrected_group_effect": corrected_effect.cpu().tolist(),
                "normalized_corrected_group_effect": normalized_corrected_effect.cpu().tolist(),
                # 196-token signals for the next stage.
                "token_grounding": grounding.cpu().tolist(), "token_proxy_attention": orig_attn.cpu().tolist(),
                "token_causal_evidence": token_causal_evidence.cpu().tolist(),
                "token_causal_evidence_normalized": token_causal_evidence_norm.cpu().tolist(), }
            rows.append(row)

            vis_candidates.append(
                {"gap": gap, "dt": dt, "dc": dc, "image": images[0].cpu(), "grounding": grounding.cpu(),
                    "target_indices": groups[target_id], "control_indices": groups[control_id],
                    "probs": [float(orig_prob[orig_class].item()), float(cf_prob[target_id, orig_class].item()),
                        float(cf_prob[control_id, orig_class].item()), ], "question": batch["question"][0],
                    "answer": batch["answer"][0], "image_id": batch["image_id"][0],
                    "pred_name": label_name(orig_class), })
            print(f"[{sample_idx + 1:04d}/"
            f"{len(dataset)}] "
            f"correct={correct} | "
            f"target_g="
            f"{group_grounding[target_id].item():.4f} | "
            f"control_g="
            f"{group_grounding[control_id].item():.4f} | "
            f"Δt={dt:.5f} | "
            f"Δc={dc:.5f} | "
            f"gap={gap:.5f}")
    n = stats["n"]
    if n == 0:
        raise RuntimeError("No samples evaluated.")
    mean_dt = (stats["dt"] / n)
    mean_dc = (stats["dc"] / n)
    mean_high = (stats["high"] / n)
    mean_low = (stats["low"] / n)
    summary = {"samples_evaluated": n, "original_proxy_accuracy": stats["correct"] / n,
        "mean_target_probability_change": mean_dt, "mean_control_probability_change": mean_dc,
        "target_control_ratio": mean_dt / (mean_dc + EPS), "target_beats_control_fraction": stats["t_gt_c"] / n,
        "target_flip_rate": stats["tflip"] / n, "control_flip_rate": stats["cflip"] / n,
        "mean_target_js": stats["tjs"] / n, "mean_control_js": stats["cjs"] / n,
        "mean_target_attention_change": stats["tatt"] / n, "mean_control_attention_change": stats["catt"] / n,
        "mean_high_grounding_group_effect": mean_high, "mean_low_grounding_group_effect": mean_low,
        "high_low_effect_ratio": mean_high / (mean_low + EPS), "mean_control_reference_effect": stats["ctrl_ref"] / n,
        "mean_corrected_group_effect": stats["corr_mean"] / n,
        "mean_max_corrected_group_effect": stats["corr_max"] / n, }

    correct_summary = None
    correct_n = (correct_stats["n"])
    if correct_n > 0:
        correct_dt = (correct_stats["dt"] / correct_n)
        correct_dc = (correct_stats["dc"] / correct_n)
        correct_summary = {"samples": correct_n, "mean_target_probability_change": correct_dt,
            "mean_control_probability_change": correct_dc, "target_control_ratio": correct_dt / (correct_dc + EPS),
            "target_beats_control_fraction": correct_stats["t_gt_c"] / correct_n,
            "target_flip_rate": correct_stats["tflip"] / correct_n,
            "control_flip_rate": correct_stats["cflip"] / correct_n, }

    saved_visualizations = []
    if SAVE_VISUALIZATIONS:
        vis_candidates.sort(key=lambda x: x["gap"], reverse=True, )
        for rank, candidate in enumerate(vis_candidates[:NUM_VISUALIZATIONS], 1, ):
            saved_visualizations.append(save_figure(candidate, rank, ))

    output = {"experiment": ("CausalSplit-VQA PathVQA "
                             "target/control counterfactual "
                             "causal-evidence analysis"), "dataset": "PathVQA", "task": "binary_yes_no",
        "grounding_note": ("The learned grounder was trained using "
                           "proxy-attention pseudo-grounding because "
                           "PathVQA has no pixel-level grounding masks. "
                           "This counterfactual stage uses the learned "
                           "grounding scores and proxy response directly."),
        "settings": {"grid_size": GRID_SIZE, "num_visual_tokens": NUM_VISUAL_TOKENS, "group_size": GROUP_SIZE,
            "group_stride": GROUP_STRIDE, "num_groups": len(groups),
            "target_grounding_fraction": TARGET_GROUNDING_FRACTION,
            "control_grounding_fraction": CONTROL_GROUNDING_FRACTION,
            "target_definition": ("largest counterfactual effect "
                                  "among top-grounding candidate groups"),
            "control_definition": ("largest-effect matched group "
                                   "among low-grounding controls"),
            "next_stage_role": ("Grounding, proxy attention, and "
                                "counterfactual evidence are saved "
                                "as input/supervisory signals for "
                                "learning Z_min."), "proxy_checkpoint": str(PROXY_MODEL_PATH),
            "grounding_checkpoint": str(GROUNDING_MODEL_PATH), }, "summary": summary,
        "correct_original_only": correct_summary, "visualizations": saved_visualizations, "samples": rows, }
    with open(OUTPUT_FILE, "w", encoding="utf-8", ) as file:
        json.dump(output, file, indent=2, )

    next_stage_samples = []
    for row in rows:
        next_stage_samples.append(
            {"sample_index": row["sample_index"], "source_index": row["source_index"], "image_id": row["image_id"],
                # Compatibility alias.
                "img_name": row["img_name"], "question": row["question"], "answer": row["answer"],
                "true_label": row["true_label"], "proxy_prediction": row["proxy_prediction"],
                "original_correct": row["original_correct"], # 196-token signals.
                "token_grounding": row["token_grounding"], "token_proxy_attention": row["token_proxy_attention"],
                "token_causal_evidence": row["token_causal_evidence"],
                "token_causal_evidence_normalized": row["token_causal_evidence_normalized"],
                # Target/control diagnostics.
                "target_indices": row["target_indices"], "control_indices": row["control_indices"],
                "delta_target": row["delta_target"], "delta_control": row["delta_control"],
                "delta_gap": row["delta_gap"], })
    next_stage_output = {"experiment": ("CausalSplit-VQA PathVQA signals "
                                        "for minimal causally sufficient "
                                        "representation learning"),
        "description": ("Question-guided grounding, proxy attention, "
                        "and token-aligned counterfactual causal "
                        "evidence generated by target/control "
                        "interventions. These signals are intended "
                        "as inputs or supervision for "
                        "4_train_minimal_representation.py."), "dataset": "PathVQA", "task": "binary_yes_no",
        "num_visual_tokens": NUM_VISUAL_TOKENS, "num_samples": len(next_stage_samples),
        "signal_definitions": {"token_grounding": ("Learned question-guided "
                                                   "grounding relevance G_i."),
            "token_proxy_attention": ("Frozen question-conditioned "
                                      "proxy attention A_i."),
            "token_causal_evidence": ("Mean corrected counterfactual "
                                      "effect of all overlapping groups "
                                      "containing token i."),
            "token_causal_evidence_normalized": ("Per-sample min-max normalized "
                                                 "causal evidence in [0,1]."), }, "samples": next_stage_samples, }
    with open(STEP5_SIGNAL_FILE, "w", encoding="utf-8", ) as file:
        json.dump(next_stage_output, file, indent=2, )

    print("\n" + "=" * 78)
    print("PATHVQA COUNTERFACTUAL CAUSAL-EVIDENCE RESULTS")
    print("=" * 78)
    print(f"Samples evaluated                : "
    f"{n}")
    print(f"Original proxy accuracy          : "
    f"{summary['original_proxy_accuracy']:.4f}")
    print(f"Counterfactual groups            : "
    f"{len(groups)}")
    print("\n--- Grounded target vs matched control ---")
    print(f"Mean target probability change   : "
    f"{mean_dt:.6f}")
    print(f"Mean control probability change  : "
    f"{mean_dc:.6f}")
    print(f"Target / control ratio           : "
    f"{summary['target_control_ratio']:.3f}")
    print(f"Target > control fraction        : "
    f"{summary['target_beats_control_fraction']:.4f}")
    print(f"Target flip rate                 : "
    f"{summary['target_flip_rate']:.4f}")
    print(f"Control flip rate                : "
    f"{summary['control_flip_rate']:.4f}")
    print("\n--- Group-pool separation ---")
    print(f"Mean high-grounding effect       : "
    f"{mean_high:.6f}")
    print(f"Mean low-grounding effect        : "
    f"{mean_low:.6f}")
    print(f"High / low effect ratio          : "
    f"{summary['high_low_effect_ratio']:.3f}")
    print("\n--- Causal evidence signal prepared "
          "for minimal representation ---")
    print(f"Mean low-grounding control ref   : "
    f"{summary['mean_control_reference_effect']:.6f}")
    print(f"Mean corrected causal effect     : "
    f"{summary['mean_corrected_group_effect']:.6f}")
    print(f"Mean max corrected causal effect : "
    f"{summary['mean_max_corrected_group_effect']:.6f}")
    if correct_summary:
        print("\n" + "=" * 78)
        print("CORRECT ORIGINAL PROXY PREDICTIONS ONLY")
        print("=" * 78)
        print(f"Correct samples                  : "
        f"{correct_summary['samples']}")
        print(f"Target probability change        : "
        f"{correct_summary['mean_target_probability_change']:.6f}")
        print(f"Control probability change       : "
        f"{correct_summary['mean_control_probability_change']:.6f}")
        print(f"Target / control ratio           : "
        f"{correct_summary['target_control_ratio']:.3f}")
        print(f"Target > control fraction        : "
        f"{correct_summary['target_beats_control_fraction']:.4f}")
        print(f"Target flip rate                 : "
        f"{correct_summary['target_flip_rate']:.4f}")
        print(f"Control flip rate                : "
        f"{correct_summary['control_flip_rate']:.4f}")
    print("\nFull diagnostic results saved:")
    print(OUTPUT_FILE)
    print("\nMinimal-representation signal file saved:")
    print(STEP5_SIGNAL_FILE)
    if SAVE_VISUALIZATIONS:
        print("\nVisualizations:")
        print(VIS_DIR)

if __name__ == "__main__":
    main()
