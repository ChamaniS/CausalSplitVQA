# ============================================================
# 8_irrelevant_information_inference_attack_balanced.py
#
# CausalSplit-VQA
# QUESTION-IRRELEVANT INFORMATION INFERENCE ATTACK
#
# MODIFIED VERSION:
#   - Generates MULTIPLE unrelated-question pairs per current sample.
#   - Keeps only unrelated YES/NO targets.
#   - Balances YES/NO samples within each modality and split.
#   - Uses the SAME attacker architecture for Z and Z_min.
#   - Reports Accuracy, Balanced Accuracy, F1, AUROC, AUPRC.
#
# Privacy question:
#   Given a representation generated for the CURRENT VQA question,
#   can an attacker answer a DIFFERENT question about the SAME image?
#
# Compare:
#   A(Z,     q_irrelevant) -> y_irrelevant
#   A(Z_min, q_irrelevant) -> y_irrelevant
#
# Desired privacy trend:
#   attack performance on Z_min < attack performance on Z
#
# ============================================================
import sys
import csv
import json
import math
import random
import importlib.util
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (Dataset, DataLoader, )

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )
STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
                            SCRIPT_DIR / "4_train_minimal_representation_LATENT_MCSR.py",
                            SCRIPT_DIR / "5_train_minimal_representation_LATENT_MCSR.py",
                            SCRIPT_DIR / "5_train_minimal_representation.py", ]
STAGE4_SCRIPT = next((p for p in STAGE4_SCRIPT_CANDIDATES if p.exists()), STAGE4_SCRIPT_CANDIDATES[0], )
MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation" / "minimal_representation_best.pth",
                              PROJECT_ROOT / "step5_minimal_representation" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = next((p for p in MCSR_CHECKPOINT_CANDIDATES if p.exists()), MCSR_CHECKPOINT_CANDIDATES[0], )
OUTPUT_DIR = (PROJECT_ROOT / "step8_irrelevant_information_attack_balanced")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
CACHE_DIR = (OUTPUT_DIR / "activation_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True, )
CHECKPOINT_DIR = (OUTPUT_DIR / "attacker_checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True, )
RESULTS_PATH = (OUTPUT_DIR / "irrelevant_information_attack_results.json")
SUMMARY_CSV_PATH = (OUTPUT_DIR / "irrelevant_information_attack_summary.csv")

SEED = 42
CLIENT_ORDER = ["MRI", "X-Ray", "Other", ]
REPRESENTATION_ORDER = ["Z", "Z_min", ]
NUM_WORKERS = 0
FEATURE_BATCH_SIZE = 8
ATTACK_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
ATTACKER_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 6
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
ATTACKER_HIDDEN_DIM = 256
ATTACKER_DROPOUT = 0.15

MAX_UNRELATED_PER_CURRENT = 4

BALANCE_WITHIN_MODALITY = True
BALANCE_BY_DOWNSAMPLING = True

USE_CLASS_WEIGHTS = False
USE_CACHE = True
CACHE_ACTIVATIONS_FP16 = True

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_python_module(module_name, file_path, ):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def safe_torch_load(path, device="cpu", ):
    return torch.load(str(path), map_location=device, )
def normalize_text(text, ):
    return " ".join(str(text).strip().lower().split())
def normalize_image_name(image_name, ):
    return Path(str(image_name)).name.lower()
def binary_answer_label(answer, ):
    a = normalize_text(answer)
    if a in {"yes", "y", }:
        return 1
    if a in {"no", "n", }:
        return 0
    return None

def canonical_client_modality(raw_modality, ):
    m = normalize_text(raw_modality)
    if ("mri" in m or m == "mr"):
        return "MRI"
    if ("x-ray" in m or "xray" in m or "x ray" in m or "radiograph" in m):
        return "X-Ray"
    return "Other"

def find_split_json(slake_root, split, ):
    candidates = [Path(slake_root) / f"{split}.json"]
    if split == "validate":
        candidates += [Path(slake_root) / "validation.json",
                       Path(slake_root) / "val.json", ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find SLAKE JSON for split '{split}'.")

def load_raw_slake_metadata(slake_root, split, ):
    path = find_split_json(slake_root, split, )
    with open(path, "r", encoding="utf-8", ) as f:
        rows = json.load(f)
    if not isinstance(rows, list, ):
        raise RuntimeError(f"Expected list in {path}")
    return rows

class ModalityResolver:
    def __init__(self, raw_rows, ):
        self.by_image_question = {}
        self.by_image = defaultdict(list)
        for row in raw_rows:
            image = normalize_image_name(row.get("img_name", "", ))
            question = normalize_text(row.get("question", "", ))
            modality = str(row.get("modality", "Other", ))
            self.by_image_question[(image, question,)] = modality
            if image:
                self.by_image[image].append(modality)
    def resolve(self, img_name, question, ):
        image = normalize_image_name(img_name)
        q = normalize_text(question)
        key = (image, q,)
        if key in self.by_image_question:
            return self.by_image_question[key]
        values = self.by_image.get(image, [], )
        if (len(values) > 0 and len(set(values)) == 1):
            return values[0]
        return "Other"

def build_all_binary_questions_by_image(raw_rows, ):
    """
    image -> all YES/NO questions for that image.
    """
    by_image = defaultdict(list)
    for row in raw_rows:
        image = normalize_image_name(row.get("img_name", "", ))
        question = str(row.get("question", "", ))
        answer = row.get("answer", None, )
        if (not image or not question or answer is None):
            continue
        label = binary_answer_label(answer)
        if label is None:
            continue
        by_image[image].append({"question": question,
            "question_norm": normalize_text(question),
            "answer": str(answer),
            "label": int(label), })
    return by_image

def get_all_unrelated_qas(img_name, current_question, by_image, ):
    """
    Return ALL different binary questions about the same image.
    """
    image = normalize_image_name(img_name)
    current_norm = normalize_text(current_question)
    candidates = [row for row in by_image.get(image, [], ) if row["question_norm"] != current_norm]
    # Remove exact duplicate question strings if any.
    unique = {}
    for row in candidates:
        unique[row["question_norm"]] = row
    candidates = list(unique.values())
    # Deterministic order.
    candidates.sort(key=lambda x: (x["label"], x["question_norm"],))
    if (MAX_UNRELATED_PER_CURRENT is not None and len(candidates) > MAX_UNRELATED_PER_CURRENT):
        # Deterministically sample using a seed derived from the
        # image-question pair.
        local_seed = (SEED + abs(hash((image, current_norm,))) % 1000000)
        local_rng = random.Random(local_seed)
        candidates = local_rng.sample(candidates, MAX_UNRELATED_PER_CURRENT, )
        candidates.sort(key=lambda x: (x["label"], x["question_norm"],))
    return candidates


def build_original_loader(s4, split, ):
    base = s4.SlakeDataset(slake_root=s4.SLAKE_ROOT, split=split, english_only=True, closed_only=True, )
    dataset = s4.IndexedDataset(base)
    loader = DataLoader(dataset, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, )
    return (dataset, loader,)


def raw_cache_path(split, ):
    return (CACHE_DIR / f"{split}_raw_unrelated_pairs.pt")

@torch.no_grad()
def build_raw_pair_cache(split, s4, feature_model, mcsr, device, ):
    """
    Generate MULTIPLE unrelated-QA pairs for each current sample.
    """
    path = raw_cache_path(split)
    if (USE_CACHE and path.exists()):
        print(f"\nLoading raw pair cache:\n{path}")
        return safe_torch_load(path, "cpu", )
    dataset, loader = build_original_loader(s4, split, )
    raw_rows = load_raw_slake_metadata(s4.SLAKE_ROOT, split, )
    resolver = ModalityResolver(raw_rows)
    binary_by_image = build_all_binary_questions_by_image(raw_rows)
    z_rows = []
    zmin_rows = []
    qirr_rows = []
    yirr_rows = []
    modalities = []
    img_names = []
    current_questions = []
    irrelevant_questions = []
    irrelevant_answers = []
    dataset_indices = []
    no_pair_count = 0
    feature_model.eval()
    mcsr.eval()
    print("\n" + "=" * 110)
    print(f"BUILD RAW UNRELATED-QA PAIRS | {split.upper()}")
    print("=" * 110)
    for batch_index, batch in enumerate(loader):
        images = batch["image"].to(device)
        questions = batch["question"]
        names = batch["img_name"]
        indices = batch["dataset_index"]
        (z_full_batch, q_current_batch, _) = feature_model.extract(images, questions, )
        (z_min_batch, _) = mcsr(z_full_batch, q_current_batch, )
        unrelated_text_batch = []
        owner_positions = []
        metadata_rows = []
        for b in range(len(questions)):
            candidates = get_all_unrelated_qas(img_name=names[b], current_question=questions[b],
                by_image=binary_by_image, )
            if len(candidates) == 0:
                no_pair_count += 1
                continue
            modality = canonical_client_modality(resolver.resolve(names[b], questions[b], ))
            for candidate in candidates:
                owner_positions.append(b)
                unrelated_text_batch.append(candidate["question"])
                metadata_rows.append({"modality": modality,
                    "img_name": str(names[b]),
                    "current_question": str(questions[b]),
                    "irrelevant_question": str(candidate["question"]),
                    "irrelevant_answer": str(candidate["answer"]),
                    "irrelevant_label": int(candidate["label"]),
                    "dataset_index": int(indices[b]), })
        if len(owner_positions) == 0:
            continue
        owner_tensor = torch.tensor(owner_positions, dtype=torch.long, device=device, )
        expanded_z = z_full_batch.index_select(0, owner_tensor, )
        expanded_zmin = z_min_batch.index_select(0, owner_tensor, )
        q_irrelevant = feature_model.question_encoder(unrelated_text_batch, device, )
        y_irrelevant = torch.tensor([row["irrelevant_label"] for row in metadata_rows], dtype=torch.long, )
        if CACHE_ACTIVATIONS_FP16:
            expanded_z = (expanded_z.detach().cpu().half())
            expanded_zmin = (expanded_zmin.detach().cpu().half())
            q_irrelevant = (q_irrelevant.detach().cpu().half())
        else:
            expanded_z = (expanded_z.detach().cpu().float())
            expanded_zmin = (expanded_zmin.detach().cpu().float())
            q_irrelevant = (q_irrelevant.detach().cpu().float())
        z_rows.append(expanded_z)
        zmin_rows.append(expanded_zmin)
        qirr_rows.append(q_irrelevant)
        yirr_rows.append(y_irrelevant)
        for row in metadata_rows:
            modalities.append(row["modality"])
            img_names.append(row["img_name"])
            current_questions.append(row["current_question"])
            irrelevant_questions.append(row["irrelevant_question"])
            irrelevant_answers.append(row["irrelevant_answer"])
            dataset_indices.append(row["dataset_index"])
        if (batch_index + 1) % 25 == 0:
            total_pairs = sum(x.size(0) for x in z_rows)
            print(f"  raw pairs: {total_pairs}")
    if len(z_rows) == 0:
        raise RuntimeError("No unrelated YES/NO pairs found.")
    raw_cache = {"split": split,
        "z_full": torch.cat(z_rows, dim=0, ),
        "z_min": torch.cat(zmin_rows, dim=0, ),
        "q_irrelevant": torch.cat(qirr_rows, dim=0, ),
        "y_irrelevant": torch.cat(yirr_rows, dim=0, ),
        "modalities": modalities,
        "img_names": img_names,
        "current_questions": current_questions,
        "irrelevant_questions": irrelevant_questions,
        "irrelevant_answers": irrelevant_answers,
        "dataset_indices": dataset_indices,
        "no_pair_count": int(no_pair_count), }
    print(f"\nRaw unrelated pairs: "f"{raw_cache['y_irrelevant'].numel()}")
    print(f"Current samples with no unrelated binary QA: "f"{no_pair_count}")
    for client in CLIENT_ORDER:
        inds = [i for i, m in enumerate(modalities) if m == client]
        labels = [int(raw_cache["y_irrelevant"][i]) for i in inds]
        c = Counter(labels)
        print(f"  RAW {client:<8}: "f"N={len(inds)} | "f"NO={c[0]} | YES={c[1]}")
    if USE_CACHE:
        torch.save(raw_cache, str(path), )
        print(f"Saved raw cache: {path}")
    return raw_cache

def balanced_cache_path(split, ):
    return (CACHE_DIR / f"{split}_balanced_unrelated_pairs.pt")
def subset_cache(cache, selected_indices, ):
    index_tensor = torch.tensor(selected_indices, dtype=torch.long, )
    return {"split": cache["split"],
        "z_full": cache["z_full"].index_select(0, index_tensor, ),
        "z_min": cache["z_min"].index_select(0, index_tensor, ),
        "q_irrelevant": cache["q_irrelevant"].index_select(0, index_tensor, ),
        "y_irrelevant": cache["y_irrelevant"].index_select(0, index_tensor, ),
        "modalities": [cache["modalities"][i] for i in selected_indices],
        "img_names": [cache["img_names"][i] for i in selected_indices],
        "current_questions": [cache["current_questions"][i] for i in selected_indices],
        "irrelevant_questions": [cache["irrelevant_questions"][i] for i in selected_indices],
        "irrelevant_answers": [cache["irrelevant_answers"][i] for i in selected_indices],
        "dataset_indices": [cache["dataset_indices"][i] for i in selected_indices], }

def balance_cache_by_modality(raw_cache, split, ):
    """
    Balance YES/NO separately for MRI, X-Ray, and Other.
    """
    balanced_path = balanced_cache_path(split)
    if (USE_CACHE and balanced_path.exists()):
        print(f"\nLoading balanced cache:\n{balanced_path}")
        return safe_torch_load(balanced_path, "cpu", )
    if not BALANCE_WITHIN_MODALITY:
        return raw_cache
    rng = random.Random(SEED + {"train": 11,
        "validate": 22,
        "test": 33, }.get(split, 0, ))
    selected = []
    print("\n" + "=" * 110)
    print(f"BALANCING YES/NO WITHIN MODALITY | {split.upper()}")
    print("=" * 110)
    for client in CLIENT_ORDER:
        client_indices = [i for i, m in enumerate(raw_cache["modalities"]) if m == client]
        no_indices = [i for i in client_indices if int(raw_cache["y_irrelevant"][i]) == 0]
        yes_indices = [i for i in client_indices if int(raw_cache["y_irrelevant"][i]) == 1]
        print(f"{client:<8} before balance: "
        f"NO={len(no_indices)} | YES={len(yes_indices)}")
        if (len(no_indices) == 0 or len(yes_indices) == 0):
            raise RuntimeError(f"{split}/{client} does not contain both YES and NO "
            "unrelated targets. This attack cannot be balanced for "
            "that client. Consider increasing MAX_UNRELATED_PER_CURRENT "
            "or inspecting SLAKE metadata.")
        minority = min(len(no_indices), len(yes_indices), )
        if BALANCE_BY_DOWNSAMPLING:
            rng.shuffle(no_indices)
            rng.shuffle(yes_indices)
            chosen_no = no_indices[:minority]
            chosen_yes = yes_indices[:minority]
        else:
            chosen_no = no_indices
            chosen_yes = yes_indices
        client_selected = (chosen_no + chosen_yes)
        rng.shuffle(client_selected)
        selected.extend(client_selected)
        print(f"{client:<8} after balance : "
        f"NO={len(chosen_no)} | YES={len(chosen_yes)} | "
        f"N={len(client_selected)}")
    rng.shuffle(selected)
    balanced = subset_cache(raw_cache, selected, )
    if USE_CACHE:
        torch.save(balanced, str(balanced_path), )
        print(f"\nSaved balanced cache: {balanced_path}")
    return balanced

class IrrelevantInformationAttackDataset(Dataset):
    def __init__(self, cache, modality, representation, ):
        self.cache = cache
        self.modality = modality
        self.representation = representation
        self.indices = [i for i, m in enumerate(cache["modalities"]) if m == modality]
        if len(self.indices) == 0:
            raise RuntimeError(f"No samples for {modality}")
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        source_index = self.indices[index]
        if self.representation == "Z":
            tokens = self.cache["z_full"][source_index]
        else:
            tokens = self.cache["z_min"][source_index]
        return {"tokens": tokens.float(),
            "q_irrelevant": self.cache["q_irrelevant"][source_index].float(),
            "label": self.cache["y_irrelevant"][source_index].long(),
            "source_index": int(source_index),
            "img_name": str(self.cache["img_names"][source_index]),
            "current_question": str(self.cache["current_questions"][source_index]),
            "irrelevant_question": str(self.cache["irrelevant_questions"][source_index]),
            "irrelevant_answer": str(self.cache["irrelevant_answers"][source_index]), }
def attack_collate_fn(batch, ):
    return {"tokens": torch.stack([x["tokens"] for x in batch]),
        "q_irrelevant": torch.stack([x["q_irrelevant"] for x in batch]),
        "label": torch.stack([x["label"] for x in batch]).long(),
        "source_index": torch.tensor([x["source_index"] for x in batch], dtype=torch.long, ),
        "img_name": [x["img_name"] for x in batch],
        "current_question": [x["current_question"] for x in batch],
        "irrelevant_question": [x["irrelevant_question"] for x in batch],
        "irrelevant_answer": [x["irrelevant_answer"] for x in batch], }

class IrrelevantQuestionInferenceAttacker(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.15, ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim, ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2, ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2, ), )
    def forward(self, tokens, q_irrelevant, ):
        visual = self.visual_norm(self.visual_projection(tokens))
        question = self.question_norm(self.question_projection(q_irrelevant))
        scores = (visual * question.unsqueeze(1)).sum(dim=-1)
        scores = (scores / math.sqrt(self.hidden_dim))
        attention = F.softmax(scores, dim=1, )
        pooled_visual = (attention.unsqueeze(-1) * visual).sum(dim=1)
        interaction = (pooled_visual * question)
        difference = (pooled_visual - question).abs()
        fused = torch.cat([pooled_visual, question, interaction, difference, ], dim=-1, )
        return self.classifier(fused)

def calculate_binary_metrics(y_true, y_pred, y_prob, ):
    y_true = np.asarray(y_true, dtype=np.int64, )
    y_pred = np.asarray(y_pred, dtype=np.int64, )
    y_prob = np.asarray(y_prob, dtype=np.float64, )
    accuracy = float((y_true == y_pred).mean())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tpr = (tp / max(tp + fn, 1, ))
    tnr = (tn / max(tn + fp, 1, ))
    balanced_accuracy = float(0.5 * (tpr + tnr))
    precision = float(tp / max(tp + fp, 1, ))
    recall = float(tpr)
    f1 = float(2 * precision * recall / max(precision + recall, 1e-12, ))
    auroc = None
    auprc = None
    try:
        from sklearn.metrics import (roc_auc_score, average_precision_score, )
        if len(np.unique(y_true)) == 2:
            auroc = float(roc_auc_score(y_true, y_prob, ))
            auprc = float(average_precision_score(y_true, y_prob, ))
    except Exception as exc:
        print(f"Warning: scikit-learn unavailable: {exc}")
    return {"accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "auprc": auprc,
        "confusion_matrix": {"tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp, }, }

@torch.no_grad()
def evaluate_attacker(model, dataset, device, ):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=attack_collate_fn, )
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []
    per_sample = []
    for batch in loader:
        tokens = batch["tokens"].to(device)
        q_irrelevant = batch["q_irrelevant"].to(device)
        labels = batch["label"].to(device)
        logits = model(tokens, q_irrelevant, )
        probabilities = F.softmax(logits, dim=-1, )
        predictions = logits.argmax(dim=-1)
        prob_yes = probabilities[:, 1, ]
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())
        y_prob.extend(prob_yes.cpu().tolist())
        for b in range(labels.size(0)):
            per_sample.append({"source_index": int(batch["source_index"][b]),
                "img_name": str(batch["img_name"][b]),
                "current_question": str(batch["current_question"][b]),
                "irrelevant_question": str(batch["irrelevant_question"][b]),
                "irrelevant_answer": str(batch["irrelevant_answer"][b]),
                "true_label": int(labels[b].item()),
                "prediction": int(predictions[b].item()),
                "probability_yes": float(prob_yes[b].item()), })
    metrics = calculate_binary_metrics(y_true, y_pred, y_prob, )
    metrics["num_samples"] = int(len(y_true))
    metrics["class_counts"] = {"no": int(sum(1 for x in y_true if x == 0)),
        "yes": int(sum(1 for x in y_true if x == 1)), }
    return (metrics, per_sample,)

def compute_class_weights(dataset, device, ):
    labels = [int(dataset[i]["label"].item()) for i in range(len(dataset))]
    counts = Counter(labels)
    total = len(labels)
    weights = []
    for cls in [0, 1, ]:
        if counts[cls] == 0:
            weights.append(1.0)
        else:
            weights.append(total / (2.0 * counts[cls]))
    return torch.tensor(weights, dtype=torch.float32, device=device, )

def attacker_checkpoint_path(modality, representation, ):
    safe_modality = (modality.replace("-", "").replace(" ", "_"))
    safe_representation = representation.replace("_", "", )
    return (CHECKPOINT_DIR / f"irrelevant_attacker_{safe_modality}_{safe_representation}.pth")

def train_attacker(train_dataset, val_dataset, visual_dim, question_dim, modality, representation, device, ):
    print("\n" + "=" * 110)
    print(f"TRAIN ATTACKER | {modality} | {representation}")
    print("=" * 110)
    print(f"Train={len(train_dataset)} | Val={len(val_dataset)}")
    model = IrrelevantQuestionInferenceAttacker(visual_dim=visual_dim, question_dim=question_dim,
        hidden_dim=ATTACKER_HIDDEN_DIM, dropout=ATTACKER_DROPOUT, ).to(device)
    if USE_CLASS_WEIGHTS:
        weights = compute_class_weights(train_dataset, device, )
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    train_loader = DataLoader(train_dataset, batch_size=ATTACK_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=attack_collate_fn, )
    best_val_score = -float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    save_path = attacker_checkpoint_path(modality, representation, )
    for epoch in range(1, ATTACKER_EPOCHS + 1, ):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for batch in train_loader:
            tokens = batch["tokens"].to(device)
            q_irrelevant = batch["q_irrelevant"].to(device)
            labels = batch["label"].to(device)
            logits = model(tokens, q_irrelevant, )
            loss = criterion(logits, labels, )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, )
            optimizer.step()
            train_loss_sum += (float(loss.item()) * labels.size(0))
            train_samples += labels.size(0)
        train_loss = (train_loss_sum / max(train_samples, 1, ))
        val_metrics, _ = evaluate_attacker(model, val_dataset, device, )
        if val_metrics["auroc"] is not None:
            val_score = float(val_metrics["auroc"])
        else:
            val_score = float(val_metrics["balanced_accuracy"])
        history.append({"epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "val_f1": float(val_metrics["f1"]),
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"], })
        auroc_text = (f"{val_metrics['auroc']:.4f}" if val_metrics["auroc"] is not None else "N/A")
        print(f"Epoch {epoch:03d} | "
        f"train={train_loss:.5f} | "
        f"acc={val_metrics['accuracy']:.4f} | "
        f"bal={val_metrics['balanced_accuracy']:.4f} | "
        f"F1={val_metrics['f1']:.4f} | "
        f"AUROC={auroc_text}")
        if (val_score > best_val_score + 1e-6):
            best_val_score = float(val_score)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            torch.save({"architecture": "irrelevant_question_inference_attacker",
                "modality": modality,
                "representation": representation,
                "best_epoch": best_epoch,
                "best_val_score": best_val_score,
                "model_state_dict": model.state_dict(),
                "history": history, }, str(save_path), )
        else:
            epochs_without_improvement += 1
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("Early stopping.")
            break
    best = safe_torch_load(save_path, device, )
    model.load_state_dict(best["model_state_dict"], strict=True, )
    model.eval()
    print(f"Best epoch={best_epoch}, "
    f"best val score={best_val_score:.4f}")
    return (model, save_path, history,)

def pooled_metrics_from_clients(client_results, representation, ):
    y_true = []
    y_pred = []
    y_prob = []
    for client in CLIENT_ORDER:
        rows = client_results[client][representation]["per_sample"]
        for row in rows:
            y_true.append(int(row["true_label"]))
            y_pred.append(int(row["prediction"]))
            y_prob.append(float(row["probability_yes"]))
    metrics = calculate_binary_metrics(y_true, y_pred, y_prob, )
    metrics["num_samples"] = int(len(y_true))
    return metrics

def save_summary_csv(results, ):
    fieldnames = ["scope", "representation", "num_samples", "accuracy", "balanced_accuracy", "precision", "recall",
        "f1", "auroc", "auprc", ]
    rows = []
    for client in CLIENT_ORDER:
        for representation in REPRESENTATION_ORDER:
            m = results["clients"][client][representation]["metrics"]
            rows.append({"scope": client,
                "representation": representation,
                "num_samples": m["num_samples"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "auroc": m["auroc"],
                "auprc": m["auprc"], })
    for representation in REPRESENTATION_ORDER:
        m = results["pooled_overall"][representation]
        rows.append({"scope": "Overall",
            "representation": representation,
            "num_samples": m["num_samples"],
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "auroc": m["auroc"],
            "auprc": m["auprc"], })
    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, )
        writer.writeheader()
        writer.writerows(rows)

def main():
    print("\n" + "=" * 120)
    print("CAUSALSPLIT-VQA - BALANCED QUESTION-IRRELEVANT INFORMATION ATTACK")
    print("MULTIPLE UNRELATED QUESTIONS | Z vs Z_min | MRI / X-RAY / OTHER")
    print("=" * 120)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), )
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError(STAGE4_SCRIPT)
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(MCSR_CHECKPOINT)
    s4 = load_python_module("causalsplit_stage4_balanced_privacy_attack", STAGE4_SCRIPT, )
    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("Expected latent_mcsr checkpoint.")
    K = int(checkpoint["num_latents"])
    config = checkpoint.get("model_config", {}, )
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(config.get("dropout", 0.10, ))
    print("\nLoading frozen client pipeline...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    mcsr = (s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=K,
        num_heads=num_heads, dropout=dropout, ).to(device))
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False
    print(f"\nLatent K={K}")
    print(f"Z     = [B, 196, {visual_dim}]")
    print(f"Z_min = [B, {K}, {visual_dim}]")
    raw_train = build_raw_pair_cache(split="train", s4=s4, feature_model=feature_model, mcsr=mcsr, device=device, )
    raw_val = build_raw_pair_cache(split="validate", s4=s4, feature_model=feature_model, mcsr=mcsr, device=device, )
    raw_test = build_raw_pair_cache(split="test", s4=s4, feature_model=feature_model, mcsr=mcsr, device=device, )

    train_cache = balance_cache_by_modality(raw_train, "train", )
    val_cache = balance_cache_by_modality(raw_val, "validate", )
    test_cache = balance_cache_by_modality(raw_test, "test", )
    del feature_model
    del mcsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {"experiment": "balanced_question_irrelevant_information_inference",
        "definition": ("For each current image-question pair, multiple different "
                       "YES/NO questions about the same image are used as privacy "
                       "targets. YES/NO examples are balanced within each modality "
                       "and split before training the attacker."),
        "num_latents": int(K),
        "full_Z_shape": [196, int(visual_dim), ],
        "Z_min_shape": [int(K), int(visual_dim), ],
        "clients": {}, }
    for modality in CLIENT_ORDER:
        results["clients"][modality] = {}
        for representation in REPRESENTATION_ORDER:
            train_dataset = IrrelevantInformationAttackDataset(train_cache, modality, representation, )
            val_dataset = IrrelevantInformationAttackDataset(val_cache, modality, representation, )
            test_dataset = IrrelevantInformationAttackDataset(test_cache, modality, representation, )
            model, checkpoint_path, history = train_attacker(train_dataset=train_dataset, val_dataset=val_dataset,
                visual_dim=visual_dim, question_dim=question_dim, modality=modality, representation=representation,
                device=device, )
            metrics, per_sample = evaluate_attacker(model, test_dataset, device, )
            results["clients"][modality][representation] = {"checkpoint": str(checkpoint_path),
                "metrics": metrics,
                "history": history,
                "per_sample": per_sample, }
            print("\n" + "-" * 100)
            print(f"TEST | {modality} | {representation}")
            print("-" * 100)
            print(f"N                 : "
            f"{metrics['num_samples']}")
            print(f"Accuracy          : "
            f"{metrics['accuracy']:.4f}")
            print(f"Balanced accuracy : "
            f"{metrics['balanced_accuracy']:.4f}")
            print(f"F1                : "
            f"{metrics['f1']:.4f}")
            print("AUROC             : " + (f"{metrics['auroc']:.4f}" if metrics["auroc"] is not None else "N/A"))
            print("AUPRC             : " + (f"{metrics['auprc']:.4f}" if metrics["auprc"] is not None else "N/A"))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pooled = {}
    for representation in REPRESENTATION_ORDER:
        pooled[representation] = pooled_metrics_from_clients(client_results=results["clients"],
            representation=representation, )
    results["pooled_overall"] = pooled
    z = pooled["Z"]
    zmin = pooled["Z_min"]
    comparison = {"accuracy_Zmin_minus_Z": (zmin["accuracy"] - z["accuracy"]),
        "balanced_accuracy_Zmin_minus_Z": (zmin["balanced_accuracy"] - z["balanced_accuracy"]),
        "f1_Zmin_minus_Z": (zmin["f1"] - z["f1"]),
        "auroc_Zmin_minus_Z": (
            zmin["auroc"] - z["auroc"] if (zmin["auroc"] is not None and z["auroc"] is not None) else None),
        "auprc_Zmin_minus_Z": (
            zmin["auprc"] - z["auprc"] if (zmin["auprc"] is not None and z["auprc"] is not None) else None), }
    results["Zmin_minus_Z_privacy_difference"] = comparison

    with open(RESULTS_PATH, "w", encoding="utf-8", ) as f:
        json.dump(results, f, indent=2, )
    save_summary_csv(results)

    print("\n" + "=" * 120)
    print("FINAL BALANCED IRRELEVANT-INFORMATION LEAKAGE COMPARISON")
    print("=" * 120)
    for representation in REPRESENTATION_ORDER:
        metrics = pooled[representation]
        print(f"\n{representation}:")
        print(f"  N                 : "
        f"{metrics['num_samples']}")
        print(f"  Accuracy          : "
        f"{metrics['accuracy']:.4f}")
        print(f"  Balanced accuracy : "
        f"{metrics['balanced_accuracy']:.4f}")
        print(f"  F1                : "
        f"{metrics['f1']:.4f}")
        print("  AUROC             : " + (f"{metrics['auroc']:.4f}" if metrics["auroc"] is not None else "N/A"))
        print("  AUPRC             : " + (f"{metrics['auprc']:.4f}" if metrics["auprc"] is not None else "N/A"))
    print("\nZ_min - Z:")
    print(f"  Accuracy          : "f"{comparison['accuracy_Zmin_minus_Z']:+.4f}")
    print(f"  Balanced accuracy : "f"{comparison['balanced_accuracy_Zmin_minus_Z']:+.4f}")
    print(f"  F1                : "f"{comparison['f1_Zmin_minus_Z']:+.4f}")
    if comparison["auroc_Zmin_minus_Z"] is not None:
        print(f"  AUROC             : "f"{comparison['auroc_Zmin_minus_Z']:+.4f}")
    if comparison["auprc_Zmin_minus_Z"] is not None:
        print(f"  AUPRC             : "f"{comparison['auprc_Zmin_minus_Z']:+.4f}")
    print("\nDesired privacy trend:")
    print("  Z_min should have LOWER unrelated-question attack ""performance than Z.")
    print("  AUROC closer to 0.5 indicates less recoverable ""question-irrelevant information.")
    print("\nResults:")
    print(RESULTS_PATH)
    print("\nCSV:")
    print(SUMMARY_CSV_PATH)
    print("=" * 120 + "\n")

if __name__ == "__main__":
    main()
