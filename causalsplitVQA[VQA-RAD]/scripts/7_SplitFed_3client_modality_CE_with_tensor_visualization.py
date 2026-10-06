# ============================================================
# 7_splitfed_3client_id_ce_vqarad.py
#
# CausalSplit-VQA
# VQA-RAD 3-CLIENT UNIFORM RANDOM-PARTITION SPLITFED BASELINE
#
# CLIENTS:
#   C1 = random one-third of the split
#   C2 = random one-third of the split
#   C3 = random one-third of the split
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
# Each hospital owns a non-IID uniform random partition:
#
#   Hospital 1 = C1
#   Hospital 2 = C2
#   Hospital 3 = C3
# The data partition is IID-style / uniform random:
# samples are shuffled deterministically and divided as evenly
# as possible across the three clients.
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
import csv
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
                            PROJECT_ROOT / "4_train_minimal_representation_corrected.py", ]
STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]
# MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation_vqarad" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation_vqarad" / "latent_mcsr_K4_best.pth", ]
MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break
if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]
# OUTPUT_DIR = (PROJECT_ROOT / "step7_splitfed_3client_id_ce_vqarad")
OUTPUT_DIR = (PROJECT_ROOT / "step7_splitfed_3client_id_ce_vqarad_K4")
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
# ------------------------------------------------------------
# MANUAL MODALITY OVERRIDES FOR UNRESOLVED VQA-RAD IMAGES
# ------------------------------------------------------------
#
# On the first run, if some images cannot be resolved automatically,
# the script writes a CSV template here and stops.
#
# Fill ONLY the "assigned_modality" column using:
#       MRI
#       X-Ray
#       CT
#
# Then rerun the script.
# ------------------------------------------------------------
# MANUAL_MODALITY_CSV = (OUTPUT_DIR / "vqarad_manual_modality_overrides.csv")
# BEST_GLOBAL_SERVER_PATH = (OUTPUT_DIR / "splitfed_3client_ce_best_global_server_vqarad.pth")
# RESULTS_PATH = (OUTPUT_DIR / "splitfed_3client_ce_results_vqarad.json")
# TEST_PER_SAMPLE_PATH = (OUTPUT_DIR / "splitfed_3client_ce_test_per_sample_vqarad.json")
# VISUALIZATION_PATH = (OUTPUT_DIR / "splitfed_vqarad_random_client_tensor_visualization.png")
# VISUALIZATION_METADATA_PATH = (OUTPUT_DIR / "splitfed_vqarad_random_client_tensor_visualization.json")
# VISUALIZATION_TENSORS_PATH = (OUTPUT_DIR / "splitfed_vqarad_random_client_tensor_visualization_tensors.npz")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
MANUAL_MODALITY_CSV = (OUTPUT_DIR / "vqarad_manual_modality_overrides.csv")
BEST_GLOBAL_SERVER_PATH = (OUTPUT_DIR / "splitfed_3client_ce_best_global_server_vqarad_K4.pth")
RESULTS_PATH = (OUTPUT_DIR / "splitfed_3client_ce_results_vqarad_K4.json")
TEST_PER_SAMPLE_PATH = (OUTPUT_DIR / "splitfed_3client_ce_test_per_sample_vqarad_K4.json")
VISUALIZATION_PATH = (OUTPUT_DIR / "splitfed_vqarad_K4_random_client_tensor_visualization.png")
VISUALIZATION_METADATA_PATH = (OUTPUT_DIR / "splitfed_vqarad_K4_random_client_tensor_visualization.json")
VISUALIZATION_TENSORS_PATH = (OUTPUT_DIR / "splitfed_vqarad_K4_random_client_tensor_visualization_tensors.npz")
SEED = 42
CLIENT_PARTITION_SEED = 42
FEATURE_BATCH_SIZE = 8
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
NUM_WORKERS = 0
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 7
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
DROPOUT = 0.10
INITIALIZE_GLOBAL_SERVER_FROM_FULL_PROXY = True
CLIENT_ORDER = ["C1", "C2", "C3", ]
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
# ============================================================
# VQA-RAD MODALITY LOOKUP
# ============================================================
#
# CLIENTS:
#   C1 = MRI
#   C2 = X-Ray
#   C3 = CT
#
# VQA-RAD does not provide a clean modality column for every
# QA pair. Therefore modality is resolved PER IMAGE by combining:
#
#   1) explicit modality-like metadata fields, if present
#   2) MODALITY questions and their answers
#   3) modality statements in question_rephrase
#   4) YES/NO modality questions
#   5) negative modality questions to eliminate possibilities
#   6) strong image-organ fallback:
#         CHEST -> X-Ray
#         ABD   -> CT
#
# HEAD is not assigned from anatomy alone because it can be CT
# or MRI. For HEAD images the resolver uses positive evidence,
# negative evidence, modality answers, rephrases, and elimination.
#
# The resolver NEVER silently places an unresolved image into
# the wrong client. If an image remains ambiguous, it prints the
# evidence and raises an informative error.
# ============================================================
VALID_MODALITIES = ("MRI", "X-Ray", "CT",)
def canonical_client_id(raw_modality, ):
    """
    Convert free-text modality wording to one of:
        MRI
        X-Ray
        CT
    Return None if no modality can be identified.
    """
    if raw_modality is None:
        return None
    m = normalize_text(raw_modality)
    compact = (m.replace("-", "").replace("_", "").replace(" ", ""))
    # MRI
    if (
            "mri" in compact or "magneticresonance" in compact or "diffusionweighted" in compact or "dwi" == compact or compact in {
        "mr", "t1", "t2", "flair", }):
        return "MRI"
    # CT
    if (
            compact == "ct" or "ctscan" in compact or "ctimage" in compact or "computedtomography" in compact or "catscan" in compact or "computedaxialtomography" in compact):
        return "CT"
    # X-Ray
    if ("xray" in compact or "radiograph" in compact or "chestxray" in compact or compact in {"cxr", "xr", }):
        return "X-Ray"
    return None
def modality_mentions_in_text(text, ):
    """
    Return every modality explicitly mentioned in text.
    """
    if text is None:
        return set()
    t = normalize_text(text)
    mentions = set()
    # MRI
    if any(phrase in t for phrase in
           ["mri", "magnetic resonance", "diffusion weighted", "diffusion-weighted", "dwi", ]):
        mentions.add("MRI")
    # CT
    if any(phrase in t for phrase in
           [" ct ", "ct image", "ct scan", "computed tomography", "computed axial tomography", "cat scan",
            "ct radiograph", ]):
        mentions.add("CT")
    # Handle text beginning/ending with CT.
    stripped = t.strip()
    if (stripped == "ct" or stripped.startswith("ct ") or stripped.endswith(" ct")):
        mentions.add("CT")
    # X-Ray
    if any(phrase in t for phrase in ["x-ray", "x ray", "xray", "radiograph", "chest x-ray", "chest x ray", "cxr", ]):
        mentions.add("X-Ray")
    return mentions
def load_raw_vqarad_metadata(s4, ):
    """
    Load the complete VQA-RAD public JSON.
    """
    if hasattr(s4, "find_vqarad_json", ):
        json_path = s4.find_vqarad_json()
    else:
        candidates = [Path(s4.VQARAD_ROOT) / "VQA_RAD Dataset Public.json", ]
        json_path = next((p for p in candidates if p.exists()), None, )
        if json_path is None:
            raise FileNotFoundError("Could not locate VQA_RAD Dataset Public.json")
    with open(json_path, "r", encoding="utf-8", ) as f:
        data = json.load(f)
    if isinstance(data, list, ):
        return data
    if isinstance(data, dict, ):
        for key in ["data", "questions", "annotations", "records", "dataset", ]:
            if (key in data and isinstance(data[key], list, )):
                return data[key]
    raise RuntimeError("Unexpected VQA-RAD JSON structure.")
def raw_row_image_name(row, ):
    for key in ["image_name", "img_name", "image", "image_id", "img", ]:
        if (key in row and row[key] is not None):
            return normalize_image_name(row[key])
    return ""
def raw_row_question(row, ):
    for key in ["question", "Question", "query", ]:
        if (key in row and row[key] is not None):
            return str(row[key])
    return ""
def raw_row_question_rephrase(row, ):
    for key in ["question_rephrase", "Question_Rephrase", "rephrase", "question_paraphrase", ]:
        if (key in row and row[key] is not None):
            value = str(row[key])
            if normalize_text(value) not in {"", "null", "none", "nan", }:
                return value
    return ""
def raw_row_question_frame(row, ):
    for key in ["question_frame", "Question_Frame", "q_frame", ]:
        if (key in row and row[key] is not None):
            value = str(row[key])
            if normalize_text(value) not in {"", "null", "none", "nan", }:
                return value
    return ""
def raw_row_answer(row, ):
    for key in ["answer", "Answer", "label", ]:
        if (key in row and row[key] is not None):
            return str(row[key])
    return ""
def raw_row_question_type(row, ):
    for key in ["question_type_primary", "question_type", "question_type_raw", "q_type", ]:
        if (key in row and row[key] is not None):
            return normalize_text(row[key])
    return ""
def raw_row_image_organ(row, ):
    for key in ["image_organ", "organ", "body_region", "anatomy", ]:
        if (key in row and row[key] is not None):
            return normalize_text(row[key])
    return ""
def normalize_yes_no(answer, ):
    a = normalize_text(answer)
    if a in {"yes", "y", "true", "1", }:
        return True
    if a in {"no", "n", "false", "0", }:
        return False
    return None
def looks_like_negative_modality_question(text, ):
    """
    Detect wording such as:
        'What type of imaging does this not represent?'
        'Which modality is this not?'
    """
    t = normalize_text(text)
    return (" not " in f" {t} " and any(phrase in t for phrase in
                                        ["modality", "type of imaging", "type of image", "type of scan",
                                         "kind of image", "kind of scan", "represent", ]))
def looks_like_modality_question(row, ):
    qtype = raw_row_question_type(row)
    q = normalize_text(raw_row_question(row))
    qr = normalize_text(raw_row_question_rephrase(row))
    combined = (q + " " + qr)
    return ("modality" in qtype or any(phrase in combined for phrase in
                                       ["what type of imaging", "what type of image", "what type of scan",
                                        "what imaging modality", "which modality", "what modality",
                                        "what kind of image", "what kind of scan", "is this a mri", "is this an mri",
                                        "is this a ct", "is this an ct", "is this an x-ray", "is this a x-ray",
                                        "is this an x ray", "is this a x ray", ]))
def collect_modality_evidence_from_row(row, ):
    """
    Return:
        positive_evidence: Counter
        negative_evidence: Counter
    Positive evidence means the image IS likely this modality.
    Negative evidence means the image is explicitly NOT this modality.
    """
    positive = Counter()
    negative = Counter()
    q = raw_row_question(row)
    qr = raw_row_question_rephrase(row)
    qf = raw_row_question_frame(row)
    answer = raw_row_answer(row)
    answer_yes_no = normalize_yes_no(answer)
    q_mentions = modality_mentions_in_text(q)
    qr_mentions = modality_mentions_in_text(qr)
    qf_mentions = modality_mentions_in_text(qf)
    answer_modality = canonical_client_id(answer)
    is_modality_question = looks_like_modality_question(row)
    for key in ["modality", "image_modality", "modality_type", "scan_type", ]:
        if (key in row and row[key] is not None):
            modality = canonical_client_id(row[key])
            if modality is not None:
                positive[modality] += 10
    if answer_modality is not None:
        if (is_modality_question and (
                looks_like_negative_modality_question(q) or looks_like_negative_modality_question(qr))):
            negative[answer_modality] += 8
        else:
            positive[answer_modality] += (9 if is_modality_question else 5)
    explicit_mentions = (q_mentions | qr_mentions)
    if (answer_yes_no is not None and explicit_mentions):
        for modality in explicit_mentions:
            if answer_yes_no:
                positive[modality] += (8 if is_modality_question else 4)
            else:
                negative[modality] += (8 if is_modality_question else 4)
    for modality in qr_mentions:
        positive[modality] += 3
    for modality in qf_mentions:
        positive[modality] += 2
    if (answer_yes_no is None and not is_modality_question):
        for modality in q_mentions:
            positive[modality] += 2
    return (positive, negative,)
def normalize_manual_modality(value, ):
    """
    Normalize user-entered CSV labels.
    Accepted forms include:
        MRI
        MR
        X-Ray
        Xray
        X ray
        CT
    """
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    modality = canonical_client_id(value)
    return modality
def load_manual_modality_overrides(csv_path, ):
    """
    Load manually assigned modality labels.
    Expected CSV columns:
        image_name
        image_organ
        assigned_modality
    Extra columns are ignored.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return {}
    overrides = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="", ) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return {}
        fieldnames = {normalize_text(name): name for name in reader.fieldnames}
        if "image_name" not in fieldnames:
            raise RuntimeError(f"Manual modality CSV is missing 'image_name':\n{csv_path}")
        if "assigned_modality" not in fieldnames:
            raise RuntimeError(f"Manual modality CSV is missing 'assigned_modality':\n{csv_path}")
        image_col = fieldnames["image_name"]
        modality_col = fieldnames["assigned_modality"]
        for row in reader:
            image_name = normalize_image_name(row.get(image_col, "", ))
            if image_name == "":
                continue
            modality = normalize_manual_modality(row.get(modality_col, "", ))
            if modality is None:
                continue
            overrides[image_name] = modality
    return overrides
def write_unresolved_modality_csv(csv_path, unresolved_rows, raw_rows_by_image, ):
    """
    Create or update a CSV template for unresolved images.
    Existing user assignments are preserved.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True, )
    existing = load_manual_modality_overrides(csv_path)
    rows_to_write = []
    for item in unresolved_rows:
        image_name = item["image_name"]
        image_organ = item.get("organ", "", )
        source_rows = raw_rows_by_image.get(image_name, [], )
        modality_questions = []
        for row in source_rows:
            q = raw_row_question(row)
            qr = raw_row_question_rephrase(row)
            ans = raw_row_answer(row)
            qtype = raw_row_question_type(row)
            if ("modality" in qtype or modality_mentions_in_text(q) or modality_mentions_in_text(qr)):
                snippet = (f"Q: {q} | "
                           f"A: {ans}")
                if (qr and normalize_text(qr) not in {"", "null", }):
                    snippet += (f" | Rephrase: {qr}")
                modality_questions.append(snippet)
        rows_to_write.append(
            {"image_name": image_name, "image_organ": image_organ, "assigned_modality": existing.get(image_name, "", ),
             "positive_evidence": json.dumps(item.get("positive", {}, ), ensure_ascii=False, ),
             "negative_evidence": json.dumps(item.get("negative", {}, ), ensure_ascii=False, ),
             "allowed_modalities": "|".join(item.get("allowed", [], )),
             "modality_qa_evidence": " || ".join(modality_questions), })
    fieldnames = ["image_name", "image_organ", "assigned_modality", "positive_evidence", "negative_evidence",
                  "allowed_modalities", "modality_qa_evidence", ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="", ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, )
        writer.writeheader()
        writer.writerows(rows_to_write)
    return csv_path
class VQARadModalityResolver:
    def __init__(self, raw_rows, manual_overrides=None, ):
        self.by_image = {}
        self.manual_overrides = {normalize_image_name(key): value for key, value in (manual_overrides or {}).items() if
                                 value in VALID_MODALITIES}
        self.image_positive = defaultdict(Counter)
        self.image_negative = defaultdict(Counter)
        self.image_organs = defaultdict(Counter)
        self.raw_rows_by_image = defaultdict(list)
        for row in raw_rows:
            image_name = raw_row_image_name(row)
            if not image_name:
                continue
            self.raw_rows_by_image[image_name].append(row)
            organ = raw_row_image_organ(row)
            if organ:
                self.image_organs[image_name][organ] += 1
            (pos, neg,) = collect_modality_evidence_from_row(row)
            self.image_positive[image_name].update(pos)
            self.image_negative[image_name].update(neg)
        self.unresolved = []
        for image_name in self.raw_rows_by_image.keys():
            if image_name in self.manual_overrides:
                self.by_image[image_name] = self.manual_overrides[image_name]
                continue
            positive = self.image_positive[image_name].copy()
            negative = self.image_negative[image_name].copy()
            organs = self.image_organs[image_name]
            organ = (organs.most_common(1)[0][0] if organs else "")
            organ_compact = (normalize_text(organ).replace(" ", ""))
            if ("chest" in organ_compact or "thorax" in organ_compact):
                positive["X-Ray"] += 5
            if (organ_compact in {"abd", "abdomen", "abdominal", } or "abd" in organ_compact):
                positive["CT"] += 5
            allowed = set(VALID_MODALITIES)
            for modality in VALID_MODALITIES:
                pos_score = float(positive[modality])
                neg_score = float(negative[modality])
                if (neg_score >= 6 and neg_score > pos_score):
                    allowed.discard(modality)
            if len(allowed) == 1:
                self.by_image[image_name] = next(iter(allowed))
                continue
            scored = []
            for modality in VALID_MODALITIES:
                if modality not in allowed:
                    continue
                pos_score = float(positive[modality])
                neg_score = float(negative[modality])
                net_score = (pos_score - neg_score)
                scored.append((modality, net_score, pos_score, neg_score,))
            scored.sort(key=lambda x: (x[1], x[2],), reverse=True, )
            if scored:
                best = scored[0]
                second = (scored[1] if len(scored) > 1 else None)
                unique_best = (second is None or best[1] > second[1])
                if (best[1] > 0 and unique_best):
                    self.by_image[image_name] = best[0]
                    continue
            is_head = ("head" in organ_compact or "brain" in organ_compact)
            if is_head:
                mri_excluded = ("MRI" not in allowed)
                ct_excluded = ("CT" not in allowed)
                if (mri_excluded and not ct_excluded and "CT" in allowed):
                    self.by_image[image_name] = "CT"
                    continue
                if (ct_excluded and not mri_excluded and "MRI" in allowed):
                    self.by_image[image_name] = "MRI"
                    continue
            self.unresolved.append(
                {"image_name": image_name, "organ": organ, "positive": dict(positive), "negative": dict(negative),
                 "allowed": sorted(allowed),
                 "score_table": [{"client_id": m, "net": net, "positive": pos, "negative": neg, } for
                                 (m, net, pos, neg,) in scored], })
    def resolve(self, img_name, question=None, ):
        image_name = normalize_image_name(img_name)
        modality = self.by_image.get(image_name, None, )
        if modality is not None:
            return modality
        diagnostic = next((item for item in self.unresolved if item["image_name"] == image_name), None, )
        raise RuntimeError("Could not resolve VQA-RAD modality for image "
                           f"{image_name!r}.\n"
                           f"Evidence: {diagnostic}\n"
                           "The client partition is restricted to "
                           "C1=MRI, C2=X-Ray, C3=CT.")
    def print_summary(self, ):
        counts = Counter(self.by_image.values())
        print("\nResolved VQA-RAD image modalities:")
        print(f"  Manual overrides used: "
              f"{sum(1 for image_name in self.by_image if image_name in self.manual_overrides)}")
        for modality in ["MRI", "X-Ray", "CT", ]:
            print(f"  {modality:<6}: "
                  f"{counts[modality]} unique images")
        print(f"  Unresolved: "
              f"{len(self.unresolved)} unique images")
        if self.unresolved:
            print("\nFirst unresolved examples:")
            for item in self.unresolved[:10]:
                print(" ", item, )
            print("\nNOTE:")
            print("  These images were intentionally not guessed.")
            print("  Inspect the MODALITY questions/rephrases shown above.")
def build_original_loader(s4, split, ):
    """
    Use the exact fixed image-disjoint split created in Stage 1.
    """
    (train_records, val_records, test_records,) = s4.load_fixed_split_records()
    if split == "train":
        records = train_records
    elif split == "validation":
        records = val_records
    elif split == "test":
        records = test_records
    else:
        raise ValueError(f"Unsupported VQA-RAD split: {split}")
    base = s4.VQARadDataset(records)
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
        return {"z_min": self.z_min[index], "question_embedding": self.question_embedding[index],
                "label": self.labels[index], "modality": self.modalities[index], "img_name": self.img_names[index],
                "question": self.questions[index], "dataset_index": int(self.dataset_indices[index]), }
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
            "label": torch.stack([x["label"] for x in batch]).long(), "client_id": [x["modality"] for x in batch],
            "img_name": [x["img_name"] for x in batch], "question": [x["question"] for x in batch],
            "dataset_index": torch.tensor([x["dataset_index"] for x in batch], dtype=torch.long, ), }
def build_uniform_random_client_partition(num_samples, split, ):
    """
    Deterministically shuffle the sample indices and divide them
    as evenly as possible across C1, C2, and C3.
    This intentionally ignores imaging modality. It is an IID-style
    random client partition for the VQA-RAD SplitFed experiment.
    With N samples, the client sizes differ by at most one sample.
    """
    split_offsets = {"train": 0, "validation": 1000, "test": 2000, }
    if split not in split_offsets:
        raise ValueError(f"Unsupported split for random partition: {split}")
    rng = np.random.RandomState(CLIENT_PARTITION_SEED + split_offsets[split])
    shuffled_indices = np.arange(int(num_samples))
    rng.shuffle(shuffled_indices)
    chunks = np.array_split(shuffled_indices, len(CLIENT_ORDER), )
    client_indices = {client: sorted(int(idx) for idx in chunk.tolist()) for client, chunk in
                      zip(CLIENT_ORDER, chunks, )}
    client_assignment = [None for _ in range(int(num_samples))]
    for client in CLIENT_ORDER:
        for idx in client_indices[client]:
            client_assignment[idx] = client
    if any(assignment is None for assignment in client_assignment):
        raise RuntimeError("Random client partition did not cover every sample.")
    return (client_assignment, client_indices,)
@torch.no_grad()
def precompute_split_representations(split, s4, feature_model, mcsr, device, ):
    """
    Precompute frozen Z_min representations and create a deterministic
    uniform random 3-client partition.
    IMPORTANT:
        No modality labels are used here.
        Each split is independently shuffled with a deterministic seed
        and divided into C1/C2/C3 as evenly as possible.
    """
    dataset, loader = build_original_loader(s4, split, )
    z_min_all = []
    q_all = []
    labels_all = []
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
            image_names_all.append(str(image_names[b]))
            questions_all.append(str(questions[b]))
            dataset_indices_all.append(int(dataset_indices[b]))
        if ((batch_idx + 1) % 25 == 0):
            done = sum(x.size(0) for x in z_min_all)
            print(f"  {done}/{len(dataset)}")
    z_min_tensor = torch.cat(z_min_all, dim=0, )
    q_tensor = torch.cat(q_all, dim=0, )
    label_tensor = torch.cat(labels_all, dim=0, )
    num_samples = int(label_tensor.size(0))
    (client_assignments, client_indices,) = build_uniform_random_client_partition(num_samples=num_samples,
                                                                                  split=split, )
    cached_dataset = CachedRepresentationDataset(z_min=z_min_tensor, question_embedding=q_tensor, labels=label_tensor,
                                                 # Keep the existing key name "modality" internally so the
                                                 # rest of the training/evaluation code does not need to
                                                 # change. Its values are now C1/C2/C3 client IDs.
                                                 modalities=client_assignments, img_names=image_names_all,
                                                 questions=questions_all, dataset_indices=dataset_indices_all, )
    print(f"\n{split.upper()} uniform random client partition:")
    for client in CLIENT_ORDER:
        print(f"  {client:<4}: "
              f"{len(client_indices[client])} samples")
    print("  Total:", len(cached_dataset), )
    partition_sizes = [len(client_indices[client]) for client in CLIENT_ORDER]
    if (max(partition_sizes) - min(partition_sizes) > 1):
        raise RuntimeError("Uniform random client partition is unexpectedly imbalanced.")
    if (sum(partition_sizes) != len(cached_dataset)):
        raise RuntimeError("Client partition does not cover all samples.")
    return (cached_dataset, client_indices,)
# ============================================================
# SERVER MODEL
# ============================================================
class SplitFedMinimalServerVQA(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=192, num_classes=2, dropout=0.10, ):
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
    state_dict_cpu = {key: value.detach().cpu().clone() for key, value in local_server.state_dict().items()}
    metrics = {"loss": total_loss / max(total_samples, 1, ), "accuracy": total_correct / max(total_samples, 1, ),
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
    per_client = {client: {"correct": 0, "count": 0, } for client in CLIENT_ORDER}
    per_sample = []
    for batch in loader:
        z_min = batch["z_min"].to(device)
        q = batch["question_embedding"].to(device)
        labels = batch["label"].to(device)
        # Fixed uniform-random client IDs: C1/C2/C3
        client_ids = batch["client_id"]
        logits = server(z_min, q)
        loss = criterion(logits, labels, )
        probs = F.softmax(logits, dim=-1, )
        pred = logits.argmax(dim=-1, )
        rows = torch.arange(labels.size(0), device=device, )
        true_prob = probs[rows, labels,]
        batch_size = labels.size(0)
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((pred == labels).sum().item())
        true_prob_sum += float(true_prob.sum().item())
        total_samples += batch_size
        for b in range(batch_size):
            client = client_ids[b]
            per_client[client]["count"] += 1
            if pred[b].item() == labels[b].item():
                per_client[client]["correct"] += 1
            if save_per_sample:
                per_sample.append(
                    {"dataset_index": int(batch["dataset_index"][b].item()), "img_name": str(batch["img_name"][b]),
                        "question": str(batch["question"][b]), "client_id": str(client),
                        "true_label": int(labels[b].item()), "prediction": int(pred[b].item()),
                        "correct": bool(pred[b].item() == labels[b].item()),
                        "true_class_probability": float(true_prob[b].item()), })
    client_metrics = {}
    for client in CLIENT_ORDER:
        count = per_client[client]["count"]
        correct = per_client[client]["correct"]
        client_metrics[client] = {"num_samples": int(count), "accuracy": float(correct / count if count > 0 else 0.0), }
    metrics = {"loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "true_class_probability": true_prob_sum / total_samples,
        "per_client": client_metrics, }
    return metrics, per_sample
def build_raw_sample_lookup(raw_rows):
    """Exact VQA-RAD lookup by image name and normalized question."""
    lookup = {}
    for row in raw_rows:
        key = (raw_row_image_name(row), normalize_text(raw_row_question(row)),)
        lookup[key] = row
    return lookup
def build_label_to_answer_map(cached_dataset, raw_rows, ):
    """
    Infer the textual answer corresponding to each numeric class label.
    This is useful for the closed YES/NO VQA-RAD setup.
    """
    raw_lookup = build_raw_sample_lookup(raw_rows)
    answer_counts = defaultdict(Counter)
    for idx in range(len(cached_dataset)):
        sample = cached_dataset[idx]
        key = (normalize_image_name(sample["img_name"]), normalize_text(sample["question"]),)
        row = raw_lookup.get(key, None, )
        if row is None:
            continue
        answer = raw_row_answer(row)
        if answer is None or str(answer).strip() == "":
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
    Return the VQA-RAD ground-truth answer text for this exact sample.
    """
    key = (normalize_image_name(img_name), normalize_text(question),)
    row = raw_lookup.get(key, None, )
    if row is not None:
        answer = raw_row_answer(row)
        if answer is not None and str(answer).strip() != "":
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
            found[dataset_index] = {"image": images[b].detach().cpu(), "question": str(questions[b]),
                                    "img_name": str(image_names[b]), "label": int(labels[b].item()), }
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
def find_original_image_path(image_root, img_name, ):
    """
    Try to locate the original VQA-RAD image without resizing it.
    The function first tries the VQA-RAD image folder and then falls
    back to a recursive basename search.
    """
    root = Path(image_root)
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
def load_original_image_for_display(image_root, img_name, fallback_tensor, ):
    """
    Load the original image from disk at its native resolution.
    No resizing or cropping is applied for visualization.
    If it cannot be found, use the transformed model-input tensor.
    """
    image_path = find_original_image_path(image_root, img_name, )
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
    CT, MRI, and X-Ray.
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
        C1 = random client 1
        C2 = random client 2
        C3 = random client 3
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
                                                                test_client_indices=test_client_indices,
                                                                device=device, )
    selected_cached_indices = {}
    for client in CLIENT_ORDER:
        candidates = correct_candidates[client]
        if len(candidates) == 0:
            raise RuntimeError(f"No correctly predicted TEST samples found for {client}.")
        selected_cached_indices[client] = rng.choice(candidates)
    selected_cached_samples = {client: test_dataset[cached_index] for client, cached_index in
                               selected_cached_indices.items()}
    target_dataset_indices = [int(sample["dataset_index"]) for sample in selected_cached_samples.values()]
    transformed_samples = collect_transformed_test_images(s4, target_dataset_indices, )
    raw_test_rows = load_raw_vqarad_metadata(s4)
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
            image_root=s4.IMAGE_FOLDER, img_name=cached_sample["img_name"],
            fallback_tensor=transformed_source["image"], )
        row = {"client": client, "client_id": f"C{client_number}", "cached_index": int(selected_cached_indices[client]),
            "dataset_index": dataset_index, "img_name": str(cached_sample["img_name"]),
            "original_image_path": original_image_path,
            "original_image_size": [int(original_image_size[0]), int(original_image_size[1]), ], "question": question,
            "true_label": true_label, "expected_answer": expected_answer, "predicted_label": predicted_label,
            "predicted_answer": predicted_answer, "predicted_probability": predicted_probability, "correct": True,
            "z_shape": [int(x) for x in z_full[0].shape], "z_min_shape": [int(x) for x in z_min[0].shape], }
        visualization_rows.append(
            {**row, "display_image": display_image, "z_full": z_full[0].detach().cpu().float().numpy(),
             "z_min": z_min[0].detach().cpu().float().numpy(), })
        tensor_archive[f"{row['client_id']}_Z"] = (z_full[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_Z_min"] = (z_min[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_grounding"] = (grounding[0].detach().cpu().float().numpy())
        tensor_archive[f"{row['client_id']}_latent_attention"] = (latent_attention[0].detach().cpu().float().numpy())
    fig = plt.figure(figsize=(19, 14,))
    grid = fig.add_gridspec(nrows=6, ncols=4, width_ratios=[0.28, 1.65, 1.65, 1.55],
        height_ratios=[1.0, 0.10, 1.0, 0.10, 1.0, 0.10, ], hspace=0.50, wspace=0.01, )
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
        image_grid = grid[r0:r1 + 1, 1, ].subgridspec(nrows=2, ncols=1, height_ratios=[0.24, 1.76, ], hspace=0.12, )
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
        ax_image.imshow(row["display_image"], aspect="equal", )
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
        hspace = 0.50,
    fig.savefig(VISUALIZATION_PATH, dpi=VISUALIZATION_DPI, bbox_inches="tight", pad_inches=0.25, )
    plt.close(fig)
    np.savez_compressed(VISUALIZATION_TENSORS_PATH, **tensor_archive, )
    metadata_to_save = []
    for row in visualization_rows:
        metadata_to_save.append(
            {key: value for key, value in row.items() if key not in {"display_image", "z_full", "z_min", }})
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
    print("VQA-RAD UNIFORM RANDOM 3-CLIENT PARTITION | CE ONLY")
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
    checkpoint_dataset = mcsr_checkpoint.get("dataset", None, )
    if (checkpoint_dataset is not None and str(checkpoint_dataset).strip().lower() not in {"vqa-rad", "vqarad"}):
        raise RuntimeError(f"Expected VQA-RAD MCSR checkpoint, got: "
                           f"{checkpoint_dataset}")
    num_latents = int(mcsr_checkpoint["num_latents"])
    if num_latents != 4:
        raise RuntimeError(f"Expected K=4 checkpoint, but loaded K={num_latents}")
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
        precompute_split_representations(split="validation", s4=s4, feature_model=feature_model, mcsr=mcsr,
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
        print("Initializing global server from VQA-RAD Stage-1a proxy...")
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
                                                            visual_dim=visual_dim, question_dim=question_dim,
                                                            num_classes=s4.NUM_CLASSES, dropout=dropout, device=device,
                                                            client_seed=(SEED + round_idx * 100 + client_index), )
            local_states.append(local_state)
            local_counts.append(len(local_dataset))
            client_round_metrics[client_name] = local_metrics
            print(f"  {client_name:<8} "
                  f"N={len(local_dataset):4d} | "
                  f"loss={local_metrics['loss']:.5f} | "
                  f"acc={local_metrics['accuracy']:.4f}")
        aggregated_state_cpu = weighted_fedavg(local_state_dicts=local_states, local_sample_counts=local_counts, )
        aggregated_state_device = {key: value.to(device) for key, value in aggregated_state_cpu.items()}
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
        history.append(
            {"round": int(round_idx), "client_training": client_round_metrics, "global_validation": val_metrics, })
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
            torch.save({"architecture": "splitfed_3client_id_server_ce", "best_round": int(best_round),
                        "client_partition": {"client_1": "C1_uniform_random", "client_2": "C2_uniform_random",
                                             "client_3": "C3_uniform_random", },
                        "partition_strategy": "deterministic_uniform_random", "partition_seed": CLIENT_PARTITION_SEED,
                        "num_latents": int(num_latents), "global_server_state_dict": global_server.state_dict(),
                        "server_config": {"visual_dim": int(visual_dim), "question_dim": int(question_dim),
                                          "hidden_dim": int(SERVER_HIDDEN_DIM), "num_classes": int(s4.NUM_CLASSES),
                                          "dropout": float(dropout), },
                        "training_config": {"loss": "cross_entropy_only", "local_epochs": int(LOCAL_EPOCHS),
                                            "learning_rate": float(LEARNING_RATE), "weight_decay": float(WEIGHT_DECAY),
                                            "aggregation": "weighted_fedavg", "client_side_frozen": True,
                                            "mcsr_frozen": True, }, "best_validation": val_metrics, },
                       str(BEST_GLOBAL_SERVER_PATH), )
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
                                                                           mcsr=mcsr, global_server=global_server,
                                                                           test_dataset=test_dataset,
                                                                           test_client_indices=test_client_indices,
                                                                           device=device, )
    train_partition_counts = {client: int(len(train_client_indices[client])) for client in CLIENT_ORDER}
    val_partition_counts = {client: int(len(val_client_indices[client])) for client in CLIENT_ORDER}
    test_partition_counts = {client: int(len(test_client_indices[client])) for client in CLIENT_ORDER}
    results = {"experiment": "splitfed_3client_id_ce", "dataset": "VQA-RAD",
               "split_protocol": "fixed_image_disjoint_seed42", "split_file": str(getattr(s4, "SPLIT_INFO_PATH", "", )),
               "client_partition": {"C1": "uniform_random", "C2": "uniform_random", "C3": "uniform_random", },
               "partition_strategy": "deterministic_uniform_random", "partition_seed": CLIENT_PARTITION_SEED,
               "num_clients": 3, "clients": CLIENT_ORDER, "partition": "modality", "client_side_frozen": True,
               "mcsr_frozen": True, "server_federated": True, "loss": "cross_entropy_only",
               "aggregation": "weighted_fedavg", "num_latents": int(num_latents),
               "z_min_shape": ["B", int(num_latents), int(visual_dim), ],
               "nominal_token_count_reduction_percentage": float(100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS)),
               "partition_counts": {"train": train_partition_counts, "validation": val_partition_counts,
                                    "test": test_partition_counts, }, "initial_validation": initial_val,
               "best_round": int(best_round), "final_validation": final_val, "final_test": final_test,
               "history": history, "best_global_server_path": str(BEST_GLOBAL_SERVER_PATH),
               "visualization": {"enabled": bool(SAVE_TENSOR_VISUALIZATION), "figure_path": str(VISUALIZATION_PATH),
                                 "metadata_path": str(VISUALIZATION_METADATA_PATH),
                                 "tensor_archive_path": str(VISUALIZATION_TENSORS_PATH),
                                 "selected_samples": visualization_metadata, }, }
    with open(RESULTS_PATH, "w", encoding="utf-8", ) as f:
        json.dump(results, f, indent=2, )
    with open(TEST_PER_SAMPLE_PATH, "w", encoding="utf-8", ) as f:
        json.dump(test_per_sample, f, indent=2, )
    print("\n" + "=" * 112)
    print("FINAL VQA-RAD 3-CLIENT UNIFORM-RANDOM SPLITFED RESULTS")
    print("=" * 112)
    print(f"\nBest round                  : "
          f"{best_round}")
    print(f"Latent budget K             : "
          f"{num_latents}")
    print(f"Z_min                       : "
          f"[B, {num_latents}, {visual_dim}]")
    print(f"Nominal token reduction     : "
          f"{results['nominal_token_count_reduction_percentage']:.2f}%")
    print("\nTraining partition:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "
              f"{train_partition_counts[client]}")
    print("\nValidation:")
    print(f"  Overall accuracy          : "
          f"{final_val['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  {client:<8} accuracy     : "
              f"{final_val['per_client'][client]['accuracy']:.4f} "
              f"(N={final_val['per_client'][client]['num_samples']})")
    print("\nTest:")
    print(f"  Overall accuracy          : "
          f"{final_test['accuracy']:.4f}")
    print(f"  True-class probability    : "
          f"{final_test['true_class_probability']:.4f}")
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
          "your centralized CE-only test accuracy.")
    print("  If the distributed result remains reasonably close, "
          "the fixed-MCSR 3-client pipeline is working.")
    print("  Next experiment: keep the same uniform random partition and "
          "add client-side full-Z teacher logits for CE+KD.")
    print("=" * 112 + "\n")
if __name__ == "__main__":
    main()
