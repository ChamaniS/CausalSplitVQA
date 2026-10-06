
import sys, math, json
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR if (SCRIPT_DIR/"causalsplit").exists() else SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from collections import Counter
import matplotlib.pyplot as plt
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = VQARAD_ROOT / "VQA_RAD Image Folder"

JSON_CANDIDATES = [
    VQARAD_ROOT / "VQA_RAD Dataset Public.json",
    VQARAD_ROOT / "VQA_RAD Dataset Public",]

SPLIT_INFO_PATH = PROJECT_ROOT / "vqarad_single_split_seed42.json"
PROXY_MODEL_PATH = PROJECT_ROOT / "proxy_attention_best.pth"
GROUNDING_MODEL_PATH = PROJECT_ROOT / "grounding_question_specific_enhanced_vqarad.pth"
OUTPUT_FILE = PROJECT_ROOT / "counterfactual_evidence_results_vqarad.json"
VIS_DIR = PROJECT_ROOT / "step3_counterfactual_evidence_visualizations_vqarad"
STAGE4_SIGNAL_FILE = PROJECT_ROOT / "counterfactual_signals_for_minimal_representation_vqarad.json"

GRID_SIZE = 14
NUM_VISUAL_TOKENS = 196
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
PROXY_HIDDEN_DIM = 192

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
    preferred = [p for p in json_files if "vqa_rad" in p.name.lower() and "public" in p.name.lower()]
    if preferred:
        return preferred[0]
    if len(json_files) == 1:
        return json_files[0]
    raise FileNotFoundError(f"Could not find VQA-RAD JSON inside:\n{VQARAD_ROOT}")


def build_image_lookup():
    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    lookup = {}
    for path in IMAGE_FOLDER.rglob("*"):
        if path.is_file() and path.suffix.lower() in valid_extensions:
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
        for key in ["data", "questions", "annotations", "records", "dataset"]:
            if key in data and isinstance(data[key], list):
                rows = data[key]
                break
        if rows is None:
            raise RuntimeError("Could not locate the VQA-RAD record list.")
    else:
        raise RuntimeError("Unexpected VQA-RAD JSON structure.")

    image_lookup = build_image_lookup()
    records = []
    skipped_open = 0
    skipped_missing = 0
    skipped_missing_image = 0

    for row in rows:
        image_name = first_available(row, ["image_name", "img_name", "image", "image_id", "img"])
        question = first_available(row, ["question", "Question", "query"])
        answer = first_available(row, ["answer", "Answer", "label"])

        if image_name is None or question is None or answer is None:
            skipped_missing += 1
            continue

        label = answer_to_label(answer)
        if label is None:
            skipped_open += 1
            continue

        basename = Path(str(image_name)).name.lower()
        image_path = image_lookup.get(basename)
        if image_path is None:
            stem = Path(basename).stem.lower()
            matches = [p for key, p in image_lookup.items() if Path(key).stem.lower() == stem]
            if matches:
                image_path = matches[0]
        if image_path is None:
            skipped_missing_image += 1
            continue

        records.append({
            "image_name": basename,
            "image_path": str(image_path),
            "question": str(question),
            "answer": "yes" if label == 1 else "no",
            "label": int(label),
        })

    print(f"Raw JSON records       : {len(rows)}")
    print(f"Closed YES/NO records : {len(records)}")
    print(f"Skipped open answers  : {skipped_open}")
    print(f"Skipped missing fields: {skipped_missing}")
    print(f"Skipped missing images: {skipped_missing_image}")
    return records

def load_fixed_validation_records():
    if not SPLIT_INFO_PATH.exists():
        raise FileNotFoundError(f"Stage-1 fixed split file not found:\n{SPLIT_INFO_PATH}")
    with open(SPLIT_INFO_PATH, "r", encoding="utf-8") as f:
        split_info = json.load(f)
    validation_images = set(str(x).lower() for x in split_info["val_images"])
    all_records = load_closed_vqarad_records()
    validation_records = [r for r in all_records if r["image_name"] in validation_images]
    counts = Counter(r["label"] for r in validation_records)
    print("\nUsing EXACT Stage-1 validation split:")
    print(f"Validation images : {len(validation_images)}")
    print(f"Validation QA     : {len(validation_records)}")
    print(f"NO={counts[0]} | YES={counts[1]}")
    return validation_records

class VQARadCounterfactualDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.resize = transforms.Resize((224, 224))
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.resize(image)
        image = transforms.functional.to_tensor(image)
        image = self.normalize(image)
        return {
            "image": image,
            "question": row["question"],
            "answer": row["answer"],
            "label": torch.tensor(row["label"], dtype=torch.long),
            "grounding_labels": ["VQA-RAD weak grounding candidate"],
            "img_name": row["image_name"],
        }

def collate(batch):
    return {
        "image": torch.stack([x["image"] for x in batch]),
        "question": [x["question"] for x in batch],
        "answer": [x["answer"] for x in batch],
        "label": torch.stack([x["label"] for x in batch]),
        "grounding_labels": [x["grounding_labels"] for x in batch],
        "img_name": [x["img_name"] for x in batch],
    }

def keep_patch_tokens_only(x):
    if x.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got {tuple(x.shape)}")
    if x.size(1) == 196:
        return x
    if x.size(1) == 197:
        return x[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 ViT tokens, got {x.size(1)}")


class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, visual_tokens, question_embedding):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        q_exp = q.unsqueeze(1)
        gated_v = v * self.question_gate(q).unsqueeze(1)
        fused = torch.cat(
            [gated_v, q_exp.expand_as(gated_v), gated_v * q_exp, torch.abs(gated_v - q_exp)],
            dim=-1
        )
        return torch.sigmoid(self.fusion(fused).squeeze(-1))


class GroundingFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224",pretrained=True)
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        self.grounder = EnhancedQuestionGuidedGrounding(
            visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim,
            hidden_dim=256,
            dropout=0.10)
    def forward(self, images, questions):
        with torch.no_grad():
            z = keep_patch_tokens_only(self.vision_encoder(images))
            q = self.question_encoder(questions, images.device)
        g = self.grounder(z, q)
        if z.size(1) != 196 or g.size(1) != 196:
            raise RuntimeError(f"Expected 196 spatial tokens/scores, got z={z.shape}, g={g.shape}")
        return z, q, g

class QuestionConditionedProxy(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=PROXY_HIDDEN_DIM, num_classes=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_projection = nn.Linear(question_dim, hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, visual_tokens, question_embedding, return_attention=False):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(-1) / math.sqrt(self.hidden_dim)
        attn = F.softmax(scores, dim=1)
        v_att = (attn.unsqueeze(-1) * v).sum(1)
        fused = torch.cat([v_att, q, v_att * q], dim=-1)
        logits = self.classifier(fused)
        return (logits, attn) if return_attention else logits

def build_overlapping_groups():
    groups = []
    for r0 in range(0, GRID_SIZE, GROUP_STRIDE):
        for c0 in range(0, GRID_SIZE, GROUP_STRIDE):
            group = []
            for r in range(r0, min(r0 + GROUP_SIZE, GRID_SIZE)):
                for c in range(c0, min(c0 + GROUP_SIZE, GRID_SIZE)):
                    group.append(r * GRID_SIZE + c)
            if group:
                groups.append(group)
    return groups

def compute_neutral_token(z, grounding):
    low_idx = torch.topk(grounding, k=z.size(0)//2, largest=False).indices
    return z[low_idx].mean(0, keepdim=True)

def create_cf_batch(z, groups, neutral):
    batch = z.unsqueeze(0).repeat(len(groups), 1, 1)
    for j, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=z.device)
        batch[j, idx] = neutral
    return batch

def group_grounding_scores(grounding, groups):
    out = []
    for group in groups:
        idx = torch.tensor(group, dtype=torch.long, device=grounding.device)
        out.append(grounding[idx].mean())
    return torch.stack(out)

def fraction_ids(values, fraction, largest):
    k = max(1, int(math.ceil(values.numel() * fraction)))
    return torch.topk(values, k=k, largest=largest).indices

def choose_target(groups, group_effect, group_grounding):
    """
    Corrected target:
    first restrict to high-grounding groups,
    then choose the strongest counterfactual effect.
    """
    high_ids = fraction_ids(group_grounding, TARGET_GROUNDING_FRACTION, True)
    best_local = torch.argmax(group_effect[high_ids])
    target_id = int(high_ids[best_local].item())
    return target_id, high_ids

def choose_control(groups, target_id, group_effect, group_grounding):
    """
    Conservative control:
    low grounding, preferably same size and non-overlapping.
    Among valid controls choose the largest-effect one.
    """
    low_ids = fraction_ids(group_grounding, CONTROL_GROUNDING_FRACTION, False)
    target = groups[target_id]
    target_set = set(target)

    valid = []
    for gid in low_ids.detach().cpu().tolist():
        if gid == target_id:
            continue
        g = groups[gid]
        if len(g) == len(target) and len(target_set.intersection(set(g))) == 0:
            valid.append(gid)

    if not valid:
        for gid in low_ids.detach().cpu().tolist():
            if gid != target_id and len(groups[gid]) == len(target):
                valid.append(gid)

    if not valid:
        valid = [gid for gid in low_ids.detach().cpu().tolist() if gid != target_id]

    if not valid:
        raise RuntimeError("No control group found.")

    ids = torch.tensor(valid, device=group_effect.device, dtype=torch.long)
    control_id = int(ids[torch.argmax(group_effect[ids])].item())
    return control_id, low_ids

def js_divergence_batch(p, q):
    p = torch.clamp(p, min=EPS)
    q = torch.clamp(q, min=EPS)
    p = p / p.sum()
    q = q / q.sum(-1, keepdim=True)
    p = p.unsqueeze(0).expand_as(q)
    m = 0.5 * (p + q)
    return 0.5 * (
        (p * torch.log(p/m)).sum(-1) +
        (q * torch.log(q/m)).sum(-1) )

def normalize(x):
    return (x - x.min()) / (x.max() - x.min() + EPS)

def aggregate_group_signal_to_tokens(group_signal, groups, num_tokens=NUM_VISUAL_TOKENS):
    """
    Convert overlapping group-level counterfactual evidence to a token-level signal.

    Each token receives the mean corrected counterfactual evidence of all
    overlapping spatial groups containing that token.
    """
    token_sum = torch.zeros(num_tokens, dtype=group_signal.dtype, device=group_signal.device)
    token_count = torch.zeros(num_tokens, dtype=group_signal.dtype, device=group_signal.device )

    for gid, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=group_signal.device)
        token_sum[idx] += group_signal[gid]
        token_count[idx] += 1.0
    return token_sum / token_count.clamp_min(1.0)


def unnormalize_image(image):
    mean = torch.tensor([0.485,0.456,0.406]).view(3,1,1)
    std = torch.tensor([0.229,0.224,0.225]).view(3,1,1)
    x = torch.clamp(image.detach().cpu()*std + mean, 0, 1)
    return x.permute(1,2,0).numpy()

def mask_from_indices(indices):
    x = torch.zeros(NUM_VISUAL_TOKENS)
    x[torch.tensor(indices, dtype=torch.long)] = 1.0
    return x.view(GRID_SIZE, GRID_SIZE)

def upsample(grid, mode="nearest"):
    x = grid.float().unsqueeze(0).unsqueeze(0)
    if mode == "bilinear":
        x = F.interpolate(x, size=(IMAGE_SIZE,IMAGE_SIZE), mode="bilinear", align_corners=False)
    else:
        x = F.interpolate(x, size=(IMAGE_SIZE,IMAGE_SIZE), mode="nearest")
    return x[0,0].cpu().numpy()

def save_figure(c, rank):
    image = unnormalize_image(c["image"])
    gmap = upsample(c["grounding"].view(14,14), "bilinear")
    tmap = upsample(mask_from_indices(c["target_indices"]))
    cmap = upsample(mask_from_indices(c["control_indices"]))

    fig, ax = plt.subplots(1,5,figsize=(18,4.5))
    ax[0].imshow(image); ax[0].set_title("Original"); ax[0].axis("off")
    ax[1].imshow(image); ax[1].imshow(gmap,alpha=.5,vmin=0,vmax=1)
    ax[1].set_title("Question-Guided\nGrounding"); ax[1].axis("off")
    ax[2].imshow(image); ax[2].imshow(tmap,alpha=.55,vmin=0,vmax=1)
    ax[2].set_title(f"Grounded Target CF\nΔt={c['dt']:.4f}"); ax[2].axis("off")
    ax[3].imshow(image); ax[3].imshow(cmap,alpha=.55,vmin=0,vmax=1)
    ax[3].set_title(f"Low-Grounding Control CF\nΔc={c['dc']:.4f}"); ax[3].axis("off")

    ax[4].bar(["Original","Target CF","Control CF"], c["probs"])
    ax[4].set_ylim(0,1)
    ax[4].set_ylabel("Proxy P(original class)")
    ax[4].set_title(f"Counterfactual Response\nΔt-Δc={c['gap']:.4f}")
    ax[4].tick_params(axis="x", rotation=20)

    fig.suptitle(
        f"CausalSplit-VQA VQA-RAD Stage 3 | {c['question']}\n"
        f"GT={c['answer']} | Proxy={c['pred_name']} | {c['img_name']}",
        fontsize=10
    )
    plt.tight_layout(rect=[0,0,1,.85])
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    path = VIS_DIR / f"rank_{rank:02d}_gap_{c['gap']:.4f}.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)

def label_name(i):
    return "Yes" if int(i) == 1 else "No"

def unwrap_state_dict(checkpoint, preferred_keys=()):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in preferred_keys:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    for key in ["state_dict", "model_state_dict", "proxy_state_dict", "grounder_state_dict"]:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    if all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint
    raise RuntimeError("Could not identify a state_dict inside checkpoint.")


def load_grounder_checkpoint(grounder, path, device):
    checkpoint = torch.load(path, map_location=device)
    state = unwrap_state_dict(checkpoint, preferred_keys=("grounder_state_dict",))
    cleaned = {}
    for key, value in state.items():
        new_key = key[len("grounder."):] if key.startswith("grounder.") else key
        cleaned[new_key] = value
    grounder.load_state_dict(cleaned, strict=True)


def load_proxy_checkpoint(proxy, path, device):
    checkpoint = torch.load(path, map_location=device)
    state = unwrap_state_dict(checkpoint, preferred_keys=("proxy_state_dict",))
    cleaned = {}
    for key, value in state.items():
        new_key = key[len("proxy."):] if key.startswith("proxy.") else key
        cleaned[new_key] = value
    proxy.load_state_dict(cleaned, strict=True)


def main():
    print("\n" + "="*78)
    print("CausalSplit-VQA - VQA-RAD Stage 3")
    print("TARGET + MATCHED CONTROL COUNTERFACTUAL CAUSAL-EVIDENCE ANALYSIS")
    print("="*78)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    for p in [PROXY_MODEL_PATH, GROUNDING_MODEL_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")

    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")

    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"VQA-RAD image folder not found:\n{IMAGE_FOLDER}")

    validation_records = load_fixed_validation_records()
    dataset = VQARadCounterfactualDataset(validation_records)
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate
    )

    print("VQA-RAD validation samples:", len(dataset))

    feature_model = GroundingFeatureModel().to(device)
    load_grounder_checkpoint(
        feature_model.grounder,
        GROUNDING_MODEL_PATH,
        device,
    )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False

    proxy = QuestionConditionedProxy(
        visual_dim=feature_model.vision_encoder.dim,
        question_dim=feature_model.question_encoder.dim,
        hidden_dim=PROXY_HIDDEN_DIM,
        num_classes=2
    ).to(device)
    load_proxy_checkpoint(
        proxy,
        PROXY_MODEL_PATH,
        device,
    )
    proxy.eval()
    for p in proxy.parameters():
        p.requires_grad = False

    groups = build_overlapping_groups()
    print("Counterfactual groups:", len(groups))

    rows = []
    vis_candidates = []

    stats = {
        "n":0, "correct":0,
        "dt":0., "dc":0., "tjs":0., "cjs":0.,
        "tatt":0., "catt":0.,
        "tflip":0, "cflip":0, "t_gt_c":0,
        "high":0., "low":0.,
        "ctrl_ref":0., "corr_mean":0., "corr_max":0.,
    }

    correct_stats = {
        "n":0, "dt":0., "dc":0., "tflip":0, "cflip":0, "t_gt_c":0
    }

    with torch.no_grad():
        for sample_idx, batch in enumerate(loader):
            if NUM_SAMPLES is not None and sample_idx >= NUM_SAMPLES:
                break

            images = batch["image"].to(device)
            questions = batch["question"]
            z_b, q_b, g_b = feature_model(images, questions)
            z, q, grounding = z_b[0], q_b[0], g_b[0]

            neutral = compute_neutral_token(z, grounding)

            orig_logits, orig_attn_b = proxy(
                z.unsqueeze(0), q.unsqueeze(0), return_attention=True
            )
            orig_prob = F.softmax(orig_logits, dim=-1)[0]
            orig_attn = orig_attn_b[0]
            orig_class = int(orig_prob.argmax().item())
            orig_conf = orig_prob[orig_class]

            cf_z = create_cf_batch(z, groups, neutral)
            cf_q = q.unsqueeze(0).repeat(len(groups),1)
            cf_logits, cf_attn = proxy(cf_z, cf_q, return_attention=True)
            cf_prob = F.softmax(cf_logits, dim=-1)

            group_effect = torch.abs(orig_conf - cf_prob[:, orig_class])
            group_js = js_divergence_batch(orig_prob, cf_prob)
            group_attn_change = torch.abs(cf_attn - orig_attn.unsqueeze(0)).mean(1)
            group_grounding = group_grounding_scores(grounding, groups)

            target_id, high_ids = choose_target(
                groups, group_effect, group_grounding
            )
            control_id, low_ids = choose_control(
                groups, target_id, group_effect, group_grounding
            )

            # ----------------------------------------------------------
            # Causal evidence signal prepared for Stage 4:
            #
            # E_j = max(0, Delta_j - mean low-grounding control effect)
            #
            # This is no longer treated as a final CPS score.
            # It is saved as a causal supervisory/input signal for
            # learning the minimal representation Z_min in Stage 4.
            # ----------------------------------------------------------
            control_reference = group_effect[low_ids].mean()

            corrected_effect = torch.clamp(
                group_effect - control_reference,
                min=0.0
            )

            normalized_corrected_effect = normalize(corrected_effect)

            # Convert overlapping group evidence into one causal-evidence
            # value per ViT patch token.
            token_causal_evidence = aggregate_group_signal_to_tokens(
                corrected_effect,
                groups
            )
            token_causal_evidence_norm = normalize(
                token_causal_evidence
            )

            dt = float(group_effect[target_id].item())
            dc = float(group_effect[control_id].item())
            gap = dt - dc

            tjs = float(group_js[target_id].item())
            cjs = float(group_js[control_id].item())
            tatt = float(group_attn_change[target_id].item())
            catt = float(group_attn_change[control_id].item())

            target_pred = int(cf_prob[target_id].argmax().item())
            control_pred = int(cf_prob[control_id].argmax().item())
            tflip = target_pred != orig_class
            cflip = control_pred != orig_class

            true_label = int(batch["label"][0].item())
            correct = orig_class == true_label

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

            row = {
                "sample_index": sample_idx,
                "img_name": batch["img_name"][0],
                "question": batch["question"][0],
                "answer": batch["answer"][0],
                "grounding_labels": batch["grounding_labels"][0],
                "true_label": true_label,
                "proxy_prediction": orig_class,
                "proxy_prediction_name": label_name(orig_class),
                "original_correct": bool(correct),
                "original_probability": orig_prob.cpu().tolist(),
                "target_group_id": target_id,
                "target_indices": groups[target_id],
                "target_grounding": float(group_grounding[target_id].item()),
                "control_group_id": control_id,
                "control_indices": groups[control_id],
                "control_grounding": float(group_grounding[control_id].item()),
                "delta_target": dt,
                "delta_control": dc,
                "delta_gap": gap,
                "target_js": tjs,
                "control_js": cjs,
                "target_attention_change": tatt,
                "control_attention_change": catt,
                "target_flip": bool(tflip),
                "control_flip": bool(cflip),
                "mean_high_grounding_group_effect": high_mean,
                "mean_low_grounding_group_effect": low_mean,
                "control_reference_effect": float(control_reference.item()),
                # Group-level counterfactual diagnostics
                "group_grounding": group_grounding.cpu().tolist(),
                "group_effect": group_effect.cpu().tolist(),
                "corrected_group_effect": corrected_effect.cpu().tolist(),
                "normalized_corrected_group_effect":
                    normalized_corrected_effect.cpu().tolist(),

                # 196-token signals for Stage 4
                "token_grounding": grounding.cpu().tolist(),
                "token_proxy_attention": orig_attn.cpu().tolist(),
                "token_causal_evidence": token_causal_evidence.cpu().tolist(),
                "token_causal_evidence_normalized":
                    token_causal_evidence_norm.cpu().tolist(),
            }
            rows.append(row)

            vis_candidates.append({
                "gap":gap, "dt":dt, "dc":dc,
                "image":images[0].cpu(),
                "grounding":grounding.cpu(),
                "target_indices":groups[target_id],
                "control_indices":groups[control_id],
                "probs":[
                    float(orig_prob[orig_class].item()),
                    float(cf_prob[target_id,orig_class].item()),
                    float(cf_prob[control_id,orig_class].item()),
                ],
                "question":batch["question"][0],
                "answer":batch["answer"][0],
                "img_name":batch["img_name"][0],
                "pred_name":label_name(orig_class),
            })

            print(
                f"[{sample_idx+1:02d}/{len(dataset)}] "
                f"correct={correct} | "
                f"target_g={group_grounding[target_id].item():.4f} | "
                f"control_g={group_grounding[control_id].item():.4f} | "
                f"Δt={dt:.5f} | Δc={dc:.5f} | gap={gap:.5f}"
            )

    n = stats["n"]
    if n == 0:
        raise RuntimeError("No samples evaluated.")

    mean_dt = stats["dt"]/n
    mean_dc = stats["dc"]/n
    mean_high = stats["high"]/n
    mean_low = stats["low"]/n

    summary = {
        "samples_evaluated": n,
        "original_proxy_accuracy": stats["correct"]/n,
        "mean_target_probability_change": mean_dt,
        "mean_control_probability_change": mean_dc,
        "target_control_ratio": mean_dt/(mean_dc+EPS),
        "target_beats_control_fraction": stats["t_gt_c"]/n,
        "target_flip_rate": stats["tflip"]/n,
        "control_flip_rate": stats["cflip"]/n,
        "mean_target_js": stats["tjs"]/n,
        "mean_control_js": stats["cjs"]/n,
        "mean_target_attention_change": stats["tatt"]/n,
        "mean_control_attention_change": stats["catt"]/n,
        "mean_high_grounding_group_effect": mean_high,
        "mean_low_grounding_group_effect": mean_low,
        "high_low_effect_ratio": mean_high/(mean_low+EPS),
        "mean_control_reference_effect": stats["ctrl_ref"]/n,
        "mean_corrected_group_effect": stats["corr_mean"]/n,
        "mean_max_corrected_group_effect": stats["corr_max"]/n,
    }

    csummary = None
    cn = correct_stats["n"]
    if cn > 0:
        cdt = correct_stats["dt"]/cn
        cdc = correct_stats["dc"]/cn
        csummary = {
            "samples":cn,
            "mean_target_probability_change":cdt,
            "mean_control_probability_change":cdc,
            "target_control_ratio":cdt/(cdc+EPS),
            "target_beats_control_fraction":correct_stats["t_gt_c"]/cn,
            "target_flip_rate":correct_stats["tflip"]/cn,
            "control_flip_rate":correct_stats["cflip"]/cn,
        }

    saved = []
    if SAVE_VISUALIZATIONS:
        vis_candidates.sort(key=lambda x:x["gap"], reverse=True)
        for rank, c in enumerate(vis_candidates[:NUM_VISUALIZATIONS], 1):
            saved.append(save_figure(c, rank))

    output = {
        "experiment":"CausalSplit-VQA VQA-RAD Stage 3 target/control counterfactual causal-evidence analysis",
        "settings":{
            "grid_size":14,
            "num_visual_tokens":196,
            "group_size":GROUP_SIZE,
            "group_stride":GROUP_STRIDE,
            "num_groups":len(groups),
            "target_grounding_fraction":TARGET_GROUNDING_FRACTION,
            "control_grounding_fraction":CONTROL_GROUNDING_FRACTION,
            "target_definition":"largest counterfactual effect among top-grounding candidate groups",
             "control_definition":"largest-effect matched group among low-grounding controls",
            "stage4_role":(
                "Weakly supervised grounding, proxy attention, and counterfactual evidence are "
                "saved as supervisory/input signals for learning Z_min; "
                "they are not a fixed KEEP/COMPRESS/DROP policy."
            ),
            "proxy_checkpoint":str(PROXY_MODEL_PATH),
            "grounding_checkpoint":str(GROUNDING_MODEL_PATH),
            "dataset":"VQA-RAD",
            "split_file":str(SPLIT_INFO_PATH),
            "split":"fixed_validation_seed42",
            "proxy_hidden_dim":PROXY_HIDDEN_DIM,
            "grounding_supervision":"weak_image_derived_pseudo_target",
        },
        "summary":summary,
        "correct_original_only":csummary,
        "visualizations":saved,
        "samples":rows,
    }

    with open(OUTPUT_FILE,"w",encoding="utf-8") as f:
        json.dump(output,f,indent=2)
    stage4_samples = []
    for row in rows:
        stage4_samples.append({
            "sample_index": row["sample_index"],
            "img_name": row["img_name"],
            "question": row["question"],
            "answer": row["answer"],
            "true_label": row["true_label"],
            "proxy_prediction": row["proxy_prediction"],
            "original_correct": row["original_correct"],

            # 196-token signals
            "token_grounding": row["token_grounding"],
            "token_proxy_attention": row["token_proxy_attention"],
            "token_causal_evidence": row["token_causal_evidence"],
            "token_causal_evidence_normalized":
                row["token_causal_evidence_normalized"],

            # Target/control diagnostics
            "target_indices": row["target_indices"],
            "control_indices": row["control_indices"],
            "delta_target": row["delta_target"],
            "delta_control": row["delta_control"],
            "delta_gap": row["delta_gap"],
        })

    stage4_output = {
        "experiment":
            "CausalSplit-VQA signals for minimal causally sufficient representation learning",

        "description":(
            "Question-guided grounding, proxy attention, and token-aligned "
            "counterfactual causal evidence generated by target/control "
            "interventions. These signals are intended as inputs or "
            "supervision for train_minimal_representation.py."
        ),

        "num_visual_tokens": NUM_VISUAL_TOKENS,
        "num_samples": len(stage4_samples),

        "signal_definitions":{
            "token_grounding":
                "Question-guided grounding relevance G_i.",
            "token_proxy_attention":
                "Question-conditioned proxy attention A_i.",
            "token_causal_evidence":
                (
                    "Mean corrected counterfactual effect of all overlapping "
                    "groups containing token i."
                ),
            "token_causal_evidence_normalized":
                "Per-sample min-max normalized causal evidence in [0,1]."
        },

        "samples": stage4_samples,
    }

    with open(STAGE4_SIGNAL_FILE,"w",encoding="utf-8") as f:
        json.dump(stage4_output,f,indent=2)

    print("\n" + "="*78)
    print("STEP 4 COUNTERFACTUAL CAUSAL-EVIDENCE RESULTS")
    print("="*78)
    print(f"Samples evaluated                : {n}")
    print(f"Original proxy accuracy          : {summary['original_proxy_accuracy']:.4f}")
    print(f"Counterfactual groups            : {len(groups)}")
    print("\n--- Grounded target vs matched control ---")
    print(f"Mean target probability change   : {mean_dt:.6f}")
    print(f"Mean control probability change  : {mean_dc:.6f}")
    print(f"Target / control ratio           : {summary['target_control_ratio']:.3f}")
    print(f"Target > control fraction        : {summary['target_beats_control_fraction']:.4f}")
    print(f"Target flip rate                 : {summary['target_flip_rate']:.4f}")
    print(f"Control flip rate                : {summary['control_flip_rate']:.4f}")
    print("\n--- Group-pool separation ---")
    print(f"Mean high-grounding effect       : {mean_high:.6f}")
    print(f"Mean low-grounding effect        : {mean_low:.6f}")
    print(f"High / low effect ratio          : {summary['high_low_effect_ratio']:.3f}")
    print("\n--- Causal evidence signal prepared for Stage 4 ---")
    print(f"Mean low-grounding control ref   : {summary['mean_control_reference_effect']:.6f}")
    print(f"Mean corrected causal effect     : {summary['mean_corrected_group_effect']:.6f}")
    print(f"Mean max corrected causal effect : {summary['mean_max_corrected_group_effect']:.6f}")

    if csummary:
        print("\n" + "="*78)
        print("CORRECT ORIGINAL PROXY PREDICTIONS ONLY")
        print("="*78)
        print(f"Correct samples                  : {csummary['samples']}")
        print(f"Target probability change        : {csummary['mean_target_probability_change']:.6f}")
        print(f"Control probability change       : {csummary['mean_control_probability_change']:.6f}")
        print(f"Target / control ratio           : {csummary['target_control_ratio']:.3f}")
        print(f"Target > control fraction        : {csummary['target_beats_control_fraction']:.4f}")
        print(f"Target flip rate                 : {csummary['target_flip_rate']:.4f}")
        print(f"Control flip rate                : {csummary['control_flip_rate']:.4f}")

    print("\nFull diagnostic results saved:", OUTPUT_FILE)
    print("Step-5 signal file saved       :", STAGE4_SIGNAL_FILE)
    if SAVE_VISUALIZATIONS:
        print("Visualizations:", VIS_DIR)

if __name__ == "__main__":
    main()
