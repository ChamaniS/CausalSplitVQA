# ============================================================
# 9_splitfed_3client_modality_ce.py
#
# CausalSplit-VQA
# 3-CLIENT MODALITY-PARTITIONED SPLITFED BASELINE
#
# CLIENTS:
#   Client 1 = MRI
#   Client 2 = X-Ray
#   Client 3 = Other
#
# CURRENT VERSION:
#   - NO privacy attacker yet
#   - Frozen ViT
#   - Frozen DistilBERT
#   - Frozen grounding module
#   - Frozen latent MCSR
#   - ONLY the server-side VQA model is trained
#   - CE loss only
#
# ------------------------------------------------------------
# Training logic
# ------------------------------------------------------------
#
# Each hospital owns a non-IID modality partition:
#
#   Hospital 1 (MRI)
#   Hospital 2 (X-Ray)
#   Hospital 3 (Other)
#
# At each round:
#
#   1. Global server weights are copied to every client.
#
#   2. Each client locally produces:
#
#        x,q
#         |
#         v
#      Frozen encoders
#         |
#         v
#      Z_full
#         |
#         v
#      Frozen MCSR
#         |
#         v
#      Z_min [K,384]
#
#   3. Each client trains a LOCAL COPY of the server VQA
#      using only its local Z_min representations:
#
#        L_server = CrossEntropy(y_hat, y)
#
#   4. Local server weights are sent for aggregation.
#
#   5. Weighted FedAvg:
#
#        theta^(t+1)
#          =
#        sum_k N_k / sum_j N_j * theta_k^(t+1)
#
#   6. Aggregated global server is broadcast for the next round.
#
# IMPORTANT:
# Raw images and Z_full are never used for aggregation.
# Only model parameters are aggregated.
#
# Because all client-side components are frozen, this is the
# simplest distributed baseline before jointly training the
# MCSR/client side.
# ============================================================
import sys
import json
import copy
import random
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import textwrap
from PIL import Image
from torch.utils.data import (DataLoader, Dataset, )

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
                            SCRIPT_DIR / "4_train_minimal_representation_LATENT_MCSR.py",
                            SCRIPT_DIR / "5_train_minimal_representation_LATENT_MCSR.py",
                            SCRIPT_DIR / "5_train_minimal_representation.py", ]

STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]
MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation" / "minimal_representation_best.pth",
                              PROJECT_ROOT / "step5_minimal_representation" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break
if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]

OUTPUT_DIR = (PROJECT_ROOT / "step7_splitfed_3client_modality_ce")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
BEST_GLOBAL_SERVER_PATH = (OUTPUT_DIR / "splitfed_3client_ce_best_global_server.pth")
RESULTS_PATH = (OUTPUT_DIR / "splitfed_3client_ce_results.json")
TEST_PER_SAMPLE_PATH = (OUTPUT_DIR / "splitfed_3client_ce_test_per_sample.json")
VISUALIZATION_PATH = (OUTPUT_DIR / "splitfed_random_client_tensor_visualization.png")
VISUALIZATION_METADATA_PATH = (OUTPUT_DIR / "splitfed_random_client_tensor_visualization.json")
VISUALIZATION_TENSORS_PATH = (OUTPUT_DIR / "splitfed_random_client_tensor_visualization_tensors.npz")

SEED = 42
FEATURE_BATCH_SIZE = 8
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
NUM_WORKERS = 0
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 7
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 256
DROPOUT = 0.10
INITIALIZE_GLOBAL_SERVER_FROM_FULL_PROXY = True
CLIENT_ORDER = ["MRI", "X-Ray", "Other", ]
# One deterministic random TEST sample per client for visualization.
VISUALIZATION_SEED = 123
SAVE_TENSOR_VISUALIZATION = True
VISUALIZATION_DPI = 220

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_python_module(module_name, file_path, ):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def safe_torch_load(path, device, ):
    return torch.load(str(path), map_location=device, )
def normalize_text(text, ):
    return " ".join(str(text).strip().lower().split())
def normalize_image_name(image_name, ):
    return Path(str(image_name)).name.lower()

def canonical_client_modality(raw_modality, ):
    """
    Map raw SLAKE modality labels into exactly three clients:
      MRI
      X-Ray
      Other
    """
    m = normalize_text(raw_modality)
    if "mri" in m or "mr" == m:
        return "MRI"
    if ("x-ray" in m or "xray" in m or "x ray" in m or "radiograph" in m):
        return "X-Ray"
    return "Other"

def find_split_json(slake_root, split, ):
    """
    SLAKE normally uses:
      train.json
      validate.json
      test.json
    """
    candidates = [Path(slake_root) / f"{split}.json", ]
    if split == "validate":
        candidates += [Path(slake_root) / "validation.json", Path(slake_root) / "val.json", ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find raw SLAKE JSON for split '{split}'.\n"
                            f"Tried:\n" + "\n".join(str(p) for p in candidates))

def load_raw_slake_metadata(slake_root, split, ):
    json_path = find_split_json(slake_root, split, )
    with open(json_path, "r", encoding="utf-8", ) as f:
        rows = json.load(f)
    if not isinstance(rows, list, ):
        raise RuntimeError(f"Expected a list in {json_path}")
    return rows

class ModalityResolver:
    def __init__(self, raw_rows, ):
        self.by_image_question = {}
        self.by_question = defaultdict(list)
        self.by_image = defaultdict(list)
        self.raw_modality_counter = Counter()
        for row in raw_rows:
            image_name = normalize_image_name(row.get("img_name", ""))
            question = normalize_text(row.get("question", ""))
            modality = str(row.get("modality", "Other"))
            self.raw_modality_counter[modality] += 1
            key = (image_name, question,)
            self.by_image_question[key] = modality
            if question:
                self.by_question[question].append(modality)
            if image_name:
                self.by_image[image_name].append(modality)
    def resolve(self, img_name, question, ):
        image_name = normalize_image_name(img_name)
        question_norm = normalize_text(question)
        key = (image_name, question_norm,)
        if key in self.by_image_question:
            return self.by_image_question[key]
        # Safe fallback if the question uniquely maps to one modality.
        question_modalities = self.by_question.get(question_norm, [])
        if question_modalities:
            unique_q = set(question_modalities)
            if len(unique_q) == 1:
                return next(iter(unique_q))
        # Safe fallback if the image uniquely maps to one modality.
        image_modalities = self.by_image.get(image_name, [])
        if image_modalities:
            unique_i = set(image_modalities)
            if len(unique_i) == 1:
                return next(iter(unique_i))
        return "Other"

def build_original_loader(s4, split, ):
    base = s4.SlakeDataset(slake_root=s4.SLAKE_ROOT, split=split, english_only=True, closed_only=True, )
    dataset = s4.IndexedDataset(base)
    loader = DataLoader(dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, )
    return (dataset, loader,)

class CachedRepresentationDataset(Dataset):
    def __init__(self, z_min, question_embedding, labels, modalities, img_names, questions, dataset_indices, ):
        self.z_min = z_min
        self.question_embedding = question_embedding
        self.labels = labels
        self.modalities = list(modalities)
        self.img_names = list(img_names)
        self.questions = list(questions)
        self.dataset_indices = list(dataset_indices)
    def __len__(self, ):
        return self.labels.size(0)
    def __getitem__(self, index, ):
        return {"z_min": self.z_min[index],
            "question_embedding": self.question_embedding[index],
            "label": self.labels[index],
            "modality": self.modalities[index],
            "img_name": self.img_names[index],
            "question": self.questions[index],
            "dataset_index": int(self.dataset_indices[index]), }

class CachedSubsetDataset(Dataset):
    def __init__(self, parent_dataset, indices, ):
        self.parent = parent_dataset
        self.indices = list(indices)
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        return self.parent[self.indices[index]]

def cached_collate_fn(batch, ):
    return {"z_min": torch.stack([x["z_min"] for x in batch]),
        "question_embedding": torch.stack([x["question_embedding"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(),
        "modality": [x["modality"] for x in batch],
        "img_name": [x["img_name"] for x in batch],
        "question": [x["question"] for x in batch],
        "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }

@torch.no_grad()
def precompute_split_representations(split, s4, feature_model, mcsr, device, ):
    dataset, loader = build_original_loader(s4, split, )
    raw_rows = load_raw_slake_metadata(s4.SLAKE_ROOT, split, )
    resolver = ModalityResolver(raw_rows)
    z_min_all = []
    q_all = []
    labels_all = []
    modalities_all = []
    image_names_all = []
    questions_all = []
    dataset_indices_all = []
    print(f"\nPrecomputing frozen Z_min for split '{split}'...")
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1)
        questions = batch["question"]
        image_names = batch["img_name"]
        dataset_indices = batch["dataset_index"]
        (z_full, q, grounding,) = feature_model.extract(images, questions, )
        (z_min, latent_attention,) = mcsr(z_full, q, )
        z_min_all.append(z_min.detach().cpu())
        q_all.append(q.detach().cpu())
        labels_all.append(labels.detach().cpu())
        for b in range(len(questions)):
            raw_modality = resolver.resolve(image_names[b], questions[b], )
            client_modality = canonical_client_modality(raw_modality)
            modalities_all.append(client_modality)
            image_names_all.append(str(image_names[b]))
            questions_all.append(str(questions[b]))
            dataset_indices_all.append(int(dataset_indices[b]))
        if ((batch_idx + 1) % 25 == 0):
            done = sum(x.size(0) for x in z_min_all)
            print(f"  {done}/{len(dataset)}")
    cached_dataset = CachedRepresentationDataset(z_min=torch.cat(z_min_all, dim=0, ),
        question_embedding=torch.cat(q_all, dim=0, ),
        labels=torch.cat(labels_all, dim=0, ),
        modalities=modalities_all, img_names=image_names_all, questions=questions_all,
        dataset_indices=dataset_indices_all, )
    client_indices = {client: [] for client in CLIENT_ORDER}
    for idx, modality in enumerate(modalities_all):
        client_indices[modality].append(idx)
    print(f"\n{split.upper()} modality partition:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "
        f"{len(client_indices[client])}")
    print("  Total   :", len(cached_dataset), )
    if (sum(len(client_indices[c]) for c in CLIENT_ORDER) != len(cached_dataset)):
        raise RuntimeError("Client partition does not cover all samples.")
    return (cached_dataset, client_indices,)
# ============================================================
# SERVER MODEL
# ============================================================
class SplitFedMinimalServerVQA(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, dropout=0.10, ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2, ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes, ), )
    def forward(self, z_min, question_embedding, ):
        v = self.visual_norm(self.visual_projection(z_min))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(dim=-1)
        scores = (scores / (self.hidden_dim ** 0.5))
        attention = F.softmax(scores, dim=1, )
        pooled_visual = (attention.unsqueeze(-1) * v).sum(dim=1)
        interaction = (pooled_visual * q)
        fused = torch.cat([pooled_visual, q, interaction, ], dim=-1, )
        return self.classifier(fused)

def weighted_fedavg(local_state_dicts, local_sample_counts, ):
    if len(local_state_dicts) == 0:
        raise RuntimeError("No client updates available for FedAvg.")
    total_samples = float(sum(local_sample_counts))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero total samples.")
    global_state = {}
    reference_state = local_state_dicts[0]
    for key in reference_state.keys():
        first_tensor = reference_state[key]
        # Non-floating buffers should not be averaged.
        if not torch.is_floating_point(first_tensor):
            global_state[key] = first_tensor.clone()
            continue
        averaged = torch.zeros_like(first_tensor)
        for state_dict, n_k in zip(local_state_dicts, local_sample_counts, ):
            weight = float(n_k) / total_samples
            averaged += (state_dict[key] * weight)
        global_state[key] = averaged
    return global_state

def train_local_server(global_server, client_dataset, visual_dim, question_dim, num_classes, dropout, device,
        client_seed, ):
    """
    Start from the current global server,
    train locally using CE,
    return local state + metrics.
    """
    torch.manual_seed(client_seed)
    local_server = (
        SplitFedMinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=num_classes, dropout=dropout, ).to(device))
    local_server.load_state_dict(copy.deepcopy(global_server.state_dict()), strict=True, )
    optimizer = torch.optim.AdamW(local_server.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(client_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=cached_collate_fn, )
    local_server.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for local_epoch in range(LOCAL_EPOCHS):
        for batch in loader:
            z_min = batch["z_min"].to(device)
            q = batch["question_embedding"].to(device)
            labels = batch["label"].to(device)
            logits = local_server(z_min, q, )
            loss = criterion(logits, labels, )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_server.parameters(), max_norm=5.0, )
            optimizer.step()
            pred = logits.argmax(dim=-1)
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((pred == labels).sum().item())
            total_samples += batch_size
    state_dict_cpu = {key: value.detach().cpu().clone()
        for key, value in local_server.state_dict().items()}
    metrics = {"loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "num_training_examples": len(client_dataset), }
    del local_server
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (state_dict_cpu, metrics,)

@torch.no_grad()
def evaluate_server(server, dataset, device, save_per_sample=False, ):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=cached_collate_fn, )
    criterion = nn.CrossEntropyLoss()
    server.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    true_prob_sum = 0.0
    per_client = {client: {"correct": 0,
        "count": 0, } for client in CLIENT_ORDER}
    per_sample = []
    for batch in loader:
        z_min = batch["z_min"].to(device)
        q = batch["question_embedding"].to(device)
        labels = batch["label"].to(device)
        modalities = batch["modality"]
        logits = server(z_min, q, )
        loss = criterion(logits, labels, )
        probs = F.softmax(logits, dim=-1, )
        pred = logits.argmax(dim=-1)
        rows = torch.arange(labels.size(0), device=device, )
        true_prob = probs[rows, labels,]
        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((pred == labels).sum().item())
        true_prob_sum += float(true_prob.sum().item())
        total_samples += batch_size
        for b in range(batch_size):
            client = modalities[b]
            per_client[client]["count"] += 1
            if (pred[b].item() == labels[b].item()):
                per_client[client]["correct"] += 1
            if save_per_sample:
                per_sample.append({"dataset_index": int(batch["dataset_index"][b].item()),
                    "img_name": str(batch["img_name"][b]),
                    "question": str(batch["question"][b]),
                    "client_modality": str(client),
                    "true_label": int(labels[b].item()),
                    "prediction": int(pred[b].item()),
                    "correct": bool(pred[b].item() == labels[b].item()),
                    "true_class_probability": float(true_prob[b].item()), })
    client_metrics = {}
    for client in CLIENT_ORDER:
        count = per_client[client]["count"]
        correct = per_client[client]["correct"]
        client_metrics[client] = {"num_samples": int(count),
            "accuracy": float(correct / count if count > 0 else 0.0), }
    metrics = {"loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "true_class_probability": true_prob_sum / total_samples,
        "per_client": client_metrics, }
    return (metrics, per_sample,)

def build_raw_sample_lookup(raw_rows):
    """Exact SLAKE metadata lookup by (image name, normalized question)."""
    lookup = {}
    for row in raw_rows:
        key = (normalize_image_name(row.get("img_name", "", )), normalize_text(row.get("question", "", )),)
        lookup[key] = row
    return lookup

def build_label_to_answer_map(cached_dataset, raw_rows, ):
    """
    Infer the textual answer corresponding to each numeric class label.
    This is mainly useful for the current closed-answer SLAKE setup.
    """
    raw_lookup = build_raw_sample_lookup(raw_rows)
    answer_counts = defaultdict(Counter)
    for idx in range(len(cached_dataset)):
        sample = cached_dataset[idx]
        key = (normalize_image_name(sample["img_name"]), normalize_text(sample["question"]),)
        row = raw_lookup.get(key, None, )
        if row is None:
            continue
        answer = row.get("answer", None, )
        if answer is None:
            continue
        numeric_label = int(sample["label"].item())
        answer_counts[numeric_label][str(answer)] += 1
    label_to_answer = {}
    for label, counts in answer_counts.items():
        if len(counts) > 0:
            label_to_answer[int(label)] = counts.most_common(1)[0][0]
    return label_to_answer

def get_expected_answer_text(raw_lookup, img_name, question, fallback_label, ):
    """
    Return the SLAKE ground-truth answer text for this exact sample.
    """
    key = (normalize_image_name(img_name), normalize_text(question),)
    row = raw_lookup.get(key, None, )
    if row is not None:
        answer = row.get("answer", None, )
        if answer is not None:
            return str(answer)
    return f"Class {int(fallback_label)}"

def collect_transformed_test_images(s4, target_dataset_indices, ):
    """
    Retrieve transformed model-input tensors for selected samples.
    These are only used as a fallback if the original image file
    cannot be found on disk.
    """
    _, loader = build_original_loader(s4, "test", )
    targets = set(int(x) for x in target_dataset_indices)
    found = {}
    for batch in loader:
        indices = batch["dataset_index"]
        images = batch["image"]
        questions = batch["question"]
        image_names = batch["img_name"]
        labels = batch["label"].long().view(-1)
        for b in range(len(questions)):
            dataset_index = int(indices[b])
            if dataset_index not in targets:
                continue
            found[dataset_index] = {"image": images[b].detach().cpu(),
                "question": str(questions[b]),
                "img_name": str(image_names[b]),
                "label": int(labels[b].item()), }
        if len(found) == len(targets):
            break
    missing = targets.difference(set(found.keys()))
    if len(missing) > 0:
        raise RuntimeError("Could not retrieve transformed images for dataset indices: " + str(sorted(missing)))
    return found
def image_tensor_for_display(image_tensor, ):
    """
    Convert transformed model-input CHW tensor into displayable HWC.
    This is used only if the original image file cannot be found.
    """
    image = image_tensor.detach().cpu().float()
    if image.dim() != 3:
        raise RuntimeError(f"Expected CHW image, got shape {tuple(image.shape)}")
    image = image.permute(1, 2, 0, ).numpy()
    image_min = float(image.min())
    image_max = float(image.max())
    if image_max > image_min:
        image = (image - image_min) / (image_max - image_min)
    else:
        image = np.zeros_like(image)
    return np.clip(image, 0.0, 1.0, )

def find_original_image_path(slake_root, img_name, ):
    """
    Try to locate the original SLAKE image without resizing it.
    The function first tries common SLAKE folders and then falls
    back to a recursive basename search.
    """
    root = Path(slake_root)
    img_path = Path(str(img_name))
    candidates = [root / img_path, root / "imgs" / img_path, root / "images" / img_path, root / "train" / img_path,
                  root / "validate" / img_path, root / "validation" / img_path, root / "test" / img_path,
                  root / "imgs" / "train" / img_path, root / "imgs" / "validate" / img_path,
                  root / "imgs" / "test" / img_path, root / "images" / "train" / img_path,
                  root / "images" / "validate" / img_path, root / "images" / "test" / img_path, ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    basename = img_path.name
    try:
        matches = list(root.rglob(basename))
        image_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", }
        matches = [p for p in matches if (p.is_file() and p.suffix.lower() in image_suffixes)]
        if len(matches) > 0:
            return matches[0]
    except Exception:
        pass
    return None

def load_original_image_for_display(slake_root, img_name, fallback_tensor, ):
    """
    Load the original image from disk at its native resolution.
    No resizing or cropping is applied for visualization.
    If it cannot be found, use the transformed model-input tensor.
    """
    image_path = find_original_image_path(slake_root, img_name, )
    if image_path is not None:
        with Image.open(image_path) as img:
            original_size = (int(img.width), int(img.height),)
            display_image = np.asarray(img.convert("RGB"))
        return (display_image, original_size, str(image_path),)
    fallback_image = image_tensor_for_display(fallback_tensor)
    fallback_size = (int(fallback_image.shape[1]), int(fallback_image.shape[0]),)
    return (fallback_image, fallback_size, None,)

def style_table_axis(ax, ):
    """
    Give each subplot a visible table-cell border.
    """
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
@torch.no_grad()

def find_correct_test_candidates_by_client(global_server, test_dataset, test_client_indices, device, ):
    """
    Find test samples for which the trained CausalSplit-VQA
    prediction exactly matches the expected numeric label.
    Returns correct cached-dataset indices separately for
    MRI, X-Ray, and Other.
    """
    global_server.eval()
    correct_candidates = {client: [] for client in CLIENT_ORDER}
    for client in CLIENT_ORDER:
        for cached_index in test_client_indices[client]:
            sample = test_dataset[cached_index]
            z_min = sample["z_min"].unsqueeze(0).to(device)
            q = sample["question_embedding"].unsqueeze(0).to(device)
            true_label = int(sample["label"].item())
            logits = global_server(z_min, q, )
            predicted_label = int(logits.argmax(dim=-1)[0].item())
            if predicted_label == true_label:
                correct_candidates[client].append(int(cached_index))
    print("\nCorrect TEST samples available for visualization:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "
        f"{len(correct_candidates[client])}")
        if len(correct_candidates[client]) == 0:
            raise RuntimeError(f"No correctly predicted TEST sample was found for {client}. "
            "Cannot create the requested correct-only visualization.")
    return correct_candidates
@torch.no_grad()

def create_random_client_tensor_visualization(s4, feature_model, mcsr, global_server, test_dataset, test_client_indices,
        device, ):
    """
    Create exactly 3 visualization examples:
        C1 = MRI
        C2 = X-Ray
        C3 = Other
    IMPORTANT:
        Only samples where
            predicted answer == expected answer
        are eligible.
    Layout:
    ----------------------------------------------------------------------
    | C1 | Original image + question | Z     | Expected answer           |
    |    |                           | Z_min | Predicted Answer          |
    ----------------------------------------------------------------------
    | C2 | Original image + question | Z     | Expected answer           |
    |    |                           | Z_min | Predicted Answer          |
    ----------------------------------------------------------------------
    | C3 | Original image + question | Z     | Expected answer           |
    |    |                           | Z_min | Predicted Answer          |
    ----------------------------------------------------------------------
    The question / image-size text is NOT drawn on top of the image.
    It is placed in a separate area above the image.
    The original image aspect ratio is preserved.
    """
    rng = random.Random(VISUALIZATION_SEED)
    correct_candidates = find_correct_test_candidates_by_client(global_server=global_server, test_dataset=test_dataset,
        test_client_indices=test_client_indices, device=device, )
    selected_cached_indices = {}
    for client in CLIENT_ORDER:
        candidates = correct_candidates[client]
        if len(candidates) == 0:
            raise RuntimeError(f"No correctly predicted TEST samples found for {client}.")
        selected_cached_indices[client] = rng.choice(candidates)
    selected_cached_samples = {client: test_dataset[cached_index]
        for client, cached_index in selected_cached_indices.items()}
    target_dataset_indices = [int(sample["dataset_index"])
        for sample in selected_cached_samples.values()]

    transformed_samples = collect_transformed_test_images(s4, target_dataset_indices, )
    raw_test_rows = load_raw_slake_metadata(s4.SLAKE_ROOT, "test", )
    raw_lookup = build_raw_sample_lookup(raw_test_rows)
    label_to_answer = build_label_to_answer_map(test_dataset, raw_test_rows, )
    feature_model.eval()
    mcsr.eval()
    global_server.eval()
    visualization_rows = []
    tensor_archive = {}

    for client_number, client in enumerate(CLIENT_ORDER, start=1, ):
        cached_sample = selected_cached_samples[client]
        dataset_index = int(cached_sample["dataset_index"])
        transformed_source = transformed_samples[dataset_index]
        image_for_model = transformed_source["image"].unsqueeze(0).to(device)
        question = str(cached_sample["question"])
        true_label = int(cached_sample["label"].item())
        (z_full, q, grounding,) = feature_model.extract(image_for_model, [question], )
        (z_min, latent_attention,) = mcsr(z_full, q, )
        logits = global_server(z_min, q, )
        probabilities = F.softmax(logits, dim=-1, )
        predicted_label = int(logits.argmax(dim=-1)[0].item())
        predicted_probability = float(probabilities[0, predicted_label,].item())
        if predicted_label != true_label:
            raise RuntimeError(f"Selected sample for {client} is not correctly predicted.")
        expected_answer = get_expected_answer_text(raw_lookup=raw_lookup, img_name=cached_sample["img_name"],
            question=question, fallback_label=true_label, )
        if predicted_label == true_label:
            predicted_answer = expected_answer
        else:
            predicted_answer = label_to_answer.get(predicted_label, f"Class {predicted_label}", )

        (display_image, original_image_size, original_image_path,) = load_original_image_for_display(
            slake_root=s4.SLAKE_ROOT, img_name=cached_sample["img_name"], fallback_tensor=transformed_source["image"], )
        row = {
            "client": client,
            "client_id": f"C{client_number}",
            "cached_index": int(selected_cached_indices[client]),
            "dataset_index": dataset_index,
            "img_name": str(cached_sample["img_name"]),
            "original_image_path": original_image_path,
            "original_image_size": [int(original_image_size[0]), int(original_image_size[1]), ],
            "question": question,
            "true_label": true_label,
            "expected_answer": expected_answer,
            "predicted_label": predicted_label,
            "predicted_answer": predicted_answer,
            "predicted_probability": predicted_probability,
            "correct": True,
            "z_shape": [int(x) for x in z_full[0].shape],
            "z_min_shape": [int(x) for x in z_min[0].shape], }
        visualization_rows.append({**row,
            "display_image": display_image,
            "z_full": z_full[0].detach().cpu().float().numpy(),
            "z_min": z_min[0].detach().cpu().float().numpy(), })
        tensor_archive[f"{row['client_id']}_Z"] = (z_full[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_Z_min"] = (z_min[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_grounding"] = (grounding[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_latent_attention"] = (latent_attention[0].detach().cpu().float().numpy())
    fig = plt.figure(figsize=(19, 14,))
    grid = fig.add_gridspec(
        nrows=6, ncols=4,
        width_ratios=[0.28,  # Client ID
            1.65,  # Original image
            1.65,  # Z / Z_min
            1.55,  # Answers
        ],
        height_ratios=[1.0, 0.10, 1.0, 0.10, 1.0, 0.10, ],
        hspace=0.50,
        wspace=0.01, )
    for client_index, row in enumerate(visualization_rows):
        r0 = 2 * client_index
        r1 = r0 + 1
        ax_client = fig.add_subplot(grid[r0:r1 + 1, 0, ])
        ax_client.set_xticks([])
        ax_client.set_yticks([])
        ax_client.text(0.5, 0.55, row["client_id"], ha="center", va="center", fontsize=16, fontweight="bold",
            transform=ax_client.transAxes, )
        ax_client.text(0.5, 0.45, f"({row['client']})", ha="center", va="center", fontsize=10,
            transform=ax_client.transAxes, )
        style_table_axis(ax_client)
        image_grid = grid[r0:r1 + 1, 1, ].subgridspec(
            nrows=2, ncols=1,
            height_ratios=[0.24, 1.76, ],
            hspace=0.12, )
        ax_question = fig.add_subplot(image_grid[0, 0,])
        ax_question.axis("off")
        wrapped_question = textwrap.fill(row["question"], width=40, )
        original_w = row["original_image_size"][0]
        original_h = row["original_image_size"][1]
        question_text = (
                "Original image and the question\n" + wrapped_question + "\n" + f"Original size: {original_w}×{original_h}")
        ax_question.text(0.5, 0.50, question_text, ha="center", va="center", fontsize=9,
            transform=ax_question.transAxes, )
        ax_image = fig.add_subplot(image_grid[1, 0,])
        ax_image.set_xticks([])
        ax_image.set_yticks([])
        # No title.
        # No question.
        # No size text.
        # NOTHING is written on the image.
        ax_image.imshow(row["display_image"],
            # Preserve original aspect ratio.
            aspect="equal", )
        # Remove extra plot padding around the actual image
        ax_image.margins(0)
        style_table_axis(ax_image)
        ax_z = fig.add_subplot(grid[r0, 2,])
        ax_z.imshow(row["z_full"], aspect="auto", )
        ax_z.set_title(f"Z   {tuple(row['z_shape'])}", fontsize=11, fontweight="bold", pad=8, )
        ax_z.set_xlabel("Feature dimension", fontsize=8, )
        ax_z.set_ylabel("Visual token", fontsize=8, )
        ax_z.tick_params(labelsize=7, )
        style_table_axis(ax_z)
        ax_zmin = fig.add_subplot(grid[r1, 2,])
        ax_zmin.imshow(row["z_min"], aspect="auto", )
        ax_zmin.set_title(f"Z min   {tuple(row['z_min_shape'])}", fontsize=11, fontweight="bold", pad=8, )
        ax_zmin.set_xlabel("Feature dimension", fontsize=8, )
        ax_zmin.set_ylabel("Latent token", fontsize=8, )
        ax_zmin.tick_params(labelsize=7, )
        style_table_axis(ax_zmin)
        ax_expected = fig.add_subplot(grid[r0, 3])
        ax_expected.axis("off")
        ax_expected.text(0.5, 0.5, f"Expected answer - {row['expected_answer']}", ha="center", va="center", fontsize=13,
            fontweight="bold", transform=ax_expected.transAxes, )
        ax_predicted = fig.add_subplot(grid[r1, 3])
        ax_predicted.axis("off")
        ax_predicted.text(0.5, 0.5, f"Predicted Answer - {row['predicted_answer']} "
        f"(Confidence: {row['predicted_probability']:.3f})", ha="center", va="center", fontsize=11, fontweight="bold",
            transform=ax_predicted.transAxes, )
    fig.savefig(VISUALIZATION_PATH, dpi=VISUALIZATION_DPI, bbox_inches="tight", pad_inches=0.25, )
    plt.close(fig)
    np.savez_compressed(VISUALIZATION_TENSORS_PATH, **tensor_archive, )
    metadata_to_save = []
    for row in visualization_rows:
        metadata_to_save.append({key: value
            for key, value in row.items()
            if key not in {"display_image", "z_full", "z_min", }})
    with open(VISUALIZATION_METADATA_PATH, "w", encoding="utf-8", ) as f:
        json.dump(metadata_to_save, f, indent=2, )
    print("\n" + "=" * 80)
    print("CORRECT-ONLY CAUSALSPLIT-VQA VISUALIZATION")
    print("=" * 80)
    for row in metadata_to_save:
        print(f"\n{row['client_id']} ({row['client']})")
        print(f"  Question   : {row['question']}")
        print(f"  Expected   : {row['expected_answer']}")
        print(f"  Predicted  : {row['predicted_answer']}")
        print(f"  Confidence : {row['predicted_probability']:.4f}")
        print(f"  Z          : {tuple(row['z_shape'])}")
        print(f"  Z_min      : {tuple(row['z_min_shape'])}")
        print(f"  Image size : "
        f"{row['original_image_size'][0]}"
        f"×"
        f"{row['original_image_size'][1]}")
    print("\nVisualization saved:")
    print(VISUALIZATION_PATH)
    print("\nMetadata saved:")
    print(VISUALIZATION_METADATA_PATH)
    print("\nRaw tensors saved:")
    print(VISUALIZATION_TENSORS_PATH)
    return metadata_to_save

def main():
    print("\n" + "=" * 112)
    print("CAUSALSPLIT-VQA - 3-CLIENT SPLITFED")
    print("MODALITY PARTITION | MRI / X-RAY / OTHER | CE ONLY")
    print("FROZEN ENCODERS + FROZEN MCSR + FEDERATED SERVER TRAINING")
    print("=" * 112)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("Stage-4 latent script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )

    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find the latent-MCSR Stage-4 script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")
    s4 = load_python_module("causalsplit_stage4_latent", STAGE4_SCRIPT, )
    mcsr_checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if mcsr_checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("This script requires the NEW latent-MCSR checkpoint.")
    num_latents = int(mcsr_checkpoint["num_latents"])
    config = mcsr_checkpoint.get("model_config", {}, )
    visual_dim_ckpt = int(config.get("visual_dim", 384, ))
    question_dim_ckpt = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(config.get("dropout", DROPOUT, ))
    print("\nLatent budget K:", num_latents, )
    print("Expected Z_min:", f"[B, {num_latents}, {visual_dim_ckpt}]", )

    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dim mismatch: "
        f"{visual_dim} vs {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dim mismatch: "
        f"{question_dim} vs {question_dim_ckpt}")

    print("\nLoading frozen latent MCSR...")
    mcsr = (
        s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=num_latents,
            num_heads=num_heads, dropout=dropout, ).to(device))
    mcsr.load_state_dict(mcsr_checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    print("\n" + "=" * 112)
    print("PRECOMPUTING FROZEN CLIENT REPRESENTATIONS")
    print("=" * 112)
    train_dataset, train_client_indices = (
        precompute_split_representations(split="train", s4=s4, feature_model=feature_model, mcsr=mcsr, device=device, ))
    val_dataset, val_client_indices = (
        precompute_split_representations(split="validate", s4=s4, feature_model=feature_model, mcsr=mcsr,
            device=device, ))
    test_dataset, test_client_indices = (
        precompute_split_representations(split="test", s4=s4, feature_model=feature_model, mcsr=mcsr, device=device, ))

    client_train_datasets = {}
    for client in CLIENT_ORDER:
        indices = train_client_indices[client]
        if len(indices) == 0:
            raise RuntimeError(f"Client '{client}' has 0 training samples.")
        client_train_datasets[client] = CachedSubsetDataset(train_dataset, indices, )

    print("\nBuilding global server VQA...")
    global_server = (
        SplitFedMinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(device))

    if INITIALIZE_GLOBAL_SERVER_FROM_FULL_PROXY:
        print("Initializing global server from Step-2 proxy...")
        initial_proxy = (
            s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
                num_classes=s4.NUM_CLASSES, ).to(device))
        s4.load_proxy_checkpoint(initial_proxy, s4.PROXY_CHECKPOINT, device, )
        global_server.load_state_dict(initial_proxy.state_dict(), strict=True, )
        del initial_proxy
    else:
        print("Global server initialized randomly.")

    initial_val, _ = evaluate_server(global_server, val_dataset, device, save_per_sample=False, )
    print("\nInitial global validation accuracy:", f"{initial_val['accuracy']:.4f}", )
    print("Initial validation by client:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "
        f"{initial_val['per_client'][client]['accuracy']:.4f} "
        f"(N={initial_val['per_client'][client]['num_samples']})")

    print("\n" + "=" * 112)
    print("STARTING 3-CLIENT SPLITFED TRAINING")
    print("=" * 112)
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    rounds_without_improvement = 0
    history = []
    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "-" * 112)
        print(f"ROUND {round_idx:03d}/{NUM_ROUNDS}")
        print("-" * 112)
        local_states = []
        local_counts = []
        client_round_metrics = {}

        for client_index, client_name in enumerate(CLIENT_ORDER):
            local_dataset = client_train_datasets[client_name]
            local_state, local_metrics = train_local_server(global_server=global_server, client_dataset=local_dataset,
                visual_dim=visual_dim, question_dim=question_dim, num_classes=s4.NUM_CLASSES, dropout=dropout,
                device=device, client_seed=(SEED + round_idx * 100 + client_index), )
            local_states.append(local_state)
            local_counts.append(len(local_dataset))
            client_round_metrics[client_name] = local_metrics
            print(f"  {client_name:<8} "
            f"N={len(local_dataset):4d} | "
            f"loss={local_metrics['loss']:.5f} | "
            f"acc={local_metrics['accuracy']:.4f}")

        aggregated_state_cpu = weighted_fedavg(local_state_dicts=local_states, local_sample_counts=local_counts, )
        aggregated_state_device = {key: value.to(device)
            for key, value in aggregated_state_cpu.items()}
        global_server.load_state_dict(aggregated_state_device, strict=True, )

        val_metrics, _ = evaluate_server(global_server, val_dataset, device, save_per_sample=False, )
        print(f"\n  Global validation loss : "
        f"{val_metrics['loss']:.5f}")
        print(f"  Global validation acc  : "
        f"{val_metrics['accuracy']:.4f}")
        for client in CLIENT_ORDER:
            print(f"    {client:<8}: "
            f"{val_metrics['per_client'][client]['accuracy']:.4f} "
            f"(N={val_metrics['per_client'][client]['num_samples']})")
        history.append({"round": int(round_idx),
            "client_training": client_round_metrics,
            "global_validation": val_metrics, })

        improved = False
        if (val_metrics["accuracy"] > best_val_accuracy + 1e-8):
            improved = True
        elif (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-8 and val_metrics["loss"] < best_val_loss):
            improved = True
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_idx)
            rounds_without_improvement = 0
            torch.save({"architecture": "splitfed_3client_modality_server_ce",
                "best_round": int(best_round),
                "client_partition": {"client_1": "MRI",
                    "client_2": "X-Ray",
                    "client_3": "Other", },
                "num_latents": int(num_latents),
                "global_server_state_dict": global_server.state_dict(),
                "server_config": {"visual_dim": int(visual_dim),
                    "question_dim": int(question_dim),
                    "hidden_dim": int(SERVER_HIDDEN_DIM),
                    "num_classes": int(s4.NUM_CLASSES),
                    "dropout": float(dropout), },
                "training_config": {"loss": "cross_entropy_only",
                    "local_epochs": int(LOCAL_EPOCHS),
                    "learning_rate": float(LEARNING_RATE),
                    "weight_decay": float(WEIGHT_DECAY),
                    "aggregation": "weighted_fedavg",
                    "client_side_frozen": True,
                    "mcsr_frozen": True, },
                "best_validation": val_metrics, }, str(BEST_GLOBAL_SERVER_PATH), )
            print("  >>> Saved new best global SplitFed server")
        else:
            rounds_without_improvement += 1
        if (rounds_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping:")
            print(f"No validation improvement for "
            f"{EARLY_STOPPING_PATIENCE} rounds.")
            break

    print("\nLoading best global SplitFed server...")
    best_checkpoint = safe_torch_load(BEST_GLOBAL_SERVER_PATH, device, )
    global_server.load_state_dict(best_checkpoint["global_server_state_dict"], strict=True, )
    global_server.eval()

    final_val, _ = evaluate_server(global_server, val_dataset, device, save_per_sample=False, )
    final_test, test_per_sample = evaluate_server(global_server, test_dataset, device, save_per_sample=True, )

    visualization_metadata = None
    if SAVE_TENSOR_VISUALIZATION:
        visualization_metadata = create_random_client_tensor_visualization(s4=s4, feature_model=feature_model,
            mcsr=mcsr, global_server=global_server, test_dataset=test_dataset, test_client_indices=test_client_indices,
            device=device, )

    train_partition_counts = {client: int(len(train_client_indices[client]))
        for client in CLIENT_ORDER}
    val_partition_counts = {client: int(len(val_client_indices[client]))
        for client in CLIENT_ORDER}
    test_partition_counts = {client: int(len(test_client_indices[client]))
        for client in CLIENT_ORDER}
    results = {"experiment": "splitfed_3client_modality_ce",
        "num_clients": 3,
        "clients": CLIENT_ORDER,
        "partition": "modality",
        "client_side_frozen": True,
        "mcsr_frozen": True,
        "server_federated": True,
        "loss": "cross_entropy_only",
        "aggregation": "weighted_fedavg",
        "num_latents": int(num_latents),
        "z_min_shape": ["B", int(num_latents), int(visual_dim), ],
        "nominal_token_count_reduction_percentage": float(100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS)),
        "partition_counts": {"train": train_partition_counts,
            "validate": val_partition_counts,
            "test": test_partition_counts, },
        "initial_validation": initial_val,
        "best_round": int(best_round),
        "final_validation": final_val,
        "final_test": final_test,
        "history": history,
        "best_global_server_path": str(BEST_GLOBAL_SERVER_PATH),
        "visualization": {"enabled": bool(SAVE_TENSOR_VISUALIZATION),
            "figure_path": str(VISUALIZATION_PATH),
            "metadata_path": str(VISUALIZATION_METADATA_PATH),
            "tensor_archive_path": str(VISUALIZATION_TENSORS_PATH),
            "selected_samples": visualization_metadata, }, }
    with open(RESULTS_PATH, "w", encoding="utf-8", ) as f:
        json.dump(results, f, indent=2, )
    with open(TEST_PER_SAMPLE_PATH, "w", encoding="utf-8", ) as f:
        json.dump(test_per_sample, f, indent=2, )

    print("\n" + "=" * 112)
    print("FINAL 3-CLIENT SPLITFED RESULTS")
    print("=" * 112)
    print(f"\nBest round                  : "f"{best_round}")
    print(f"Latent budget K             : "f"{num_latents}")
    print(f"Z_min                       : "f"[B, {num_latents}, {visual_dim}]")
    print(f"Nominal token reduction     : "f"{results['nominal_token_count_reduction_percentage']:.2f}%")
    print("\nTraining partition:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "f"{train_partition_counts[client]}")
    print("\nValidation:")
    print(f"  Overall accuracy          : "f"{final_val['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  {client:<8} accuracy     : "f"{final_val['per_client'][client]['accuracy']:.4f} "f"(N={final_val['per_client'][client]['num_samples']})")
    print("\nTest:")
    print(f"  Overall accuracy          : "f"{final_test['accuracy']:.4f}")
    print(f"  True-class probability    : "f"{final_test['true_class_probability']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  {client:<8} accuracy     : "
        f"{final_test['per_client'][client]['accuracy']:.4f} "
        f"(N={final_test['per_client'][client]['num_samples']})")
    print("\nBest global server saved:")
    print(BEST_GLOBAL_SERVER_PATH)
    print("\nResults saved:")
    print(RESULTS_PATH)
    print("\nTest per-sample results:")
    print(TEST_PER_SAMPLE_PATH)
    if SAVE_TENSOR_VISUALIZATION:
        print("\nRandom client visualization:")
        print(VISUALIZATION_PATH)
    print("\nInterpretation:")
    print("  Compare this SplitFed CE-only test accuracy against "
          " centralized CE-only test accuracy.")
    print("  If the distributed result remains reasonably close, "
          "the fixed-MCSR 3-client pipeline is working.")
    print("  Next experiment: keep the same modality partition and "
          "add client-side full-Z teacher logits for CE+KD.")
    print("=" * 112 + "\n")

if __name__ == "__main__":
    main()
