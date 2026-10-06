import sys, json, csv, copy, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]\causalsplitVQA[VQA-RAD]\89kps-osfstorage-archive")
IMAGE_FOLDER = VQARAD_ROOT / "VQA_RAD Image Folder"
JSON_CANDIDATES = [VQARAD_ROOT / "VQA_RAD Dataset Public.json", VQARAD_ROOT / "VQA_RAD Dataset Public", ]

SPLIT_SEED = 42
CLIENT_PARTITION_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CLIENT_ORDER = ["C1", "C2", "C3"]
NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 0
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
SERVER_HIDDEN_DIM = 192
REPRESENTATION_DROPOUT = 0.20
NUM_CLASSES = 2
RUN_SEEDS = list(range(42, 52))

OUTPUT_DIR = PROJECT_ROOT / "step3_fedavg_vqa_vqarad_3clients_10seeds"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_RUNS_JSON = OUTPUT_DIR / "fedavg_vqa_vqarad_all_seed_results.json"
SUMMARY_JSON = OUTPUT_DIR / "fedavg_vqa_vqarad_10seed_mean_std.json"
SUMMARY_CSV = OUTPUT_DIR / "fedavg_vqa_vqarad_10seed_mean_std.csv"
SPLIT_INFO_PATH = OUTPUT_DIR / "vqarad_fixed_image_disjoint_split_seed42.json"
CLIENT_PARTITION_PATH = OUTPUT_DIR / "vqarad_fixed_uniform_random_clients_seed42.json"

def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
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
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default
def find_vqarad_json():
    for p in JSON_CANDIDATES:
        if p.exists():
            return p
    candidates = list(VQARAD_ROOT.glob("*.json"))
    preferred = [p for p in candidates if "vqa_rad" in p.name.lower() and "public" in p.name.lower()]
    if preferred:
        return preferred[0]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Could not find VQA-RAD JSON under:\n{VQARAD_ROOT}")
def build_image_lookup():
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    lookup = {}
    for p in IMAGE_FOLDER.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            lookup[p.name.lower()] = p
    if not lookup:
        raise RuntimeError(f"No images found under:\n{IMAGE_FOLDER}")
    return lookup
def load_closed_vqarad_records():
    json_path = find_vqarad_json()
    print("\nUsing VQA-RAD JSON:", json_path)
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
            raise RuntimeError("Could not find record list in JSON.")
    else:
        raise RuntimeError("Unexpected VQA-RAD JSON structure.")
    image_lookup = build_image_lookup()
    records = []
    skipped_open = skipped_missing = skipped_image = 0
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
            skipped_image += 1
            continue
        records.append(
            {"image_name": basename, "image_path": str(image_path), "question": str(question), "label": int(label), })
    counts = Counter(r["label"] for r in records)
    print(f"Raw JSON records      : {len(rows)}")
    print(f"Closed YES/NO records : {len(records)}")
    print(f"Skipped open          : {skipped_open}")
    print(f"Skipped missing       : {skipped_missing}")
    print(f"Skipped missing image : {skipped_image}")
    print(f"Answer distribution   : NO={counts[0]} | YES={counts[1]}")
    return records

def image_disjoint_split(records):
    image_to_rows = defaultdict(list)
    for r in records:
        image_to_rows[r["image_name"]].append(r)
    unique_images = sorted(image_to_rows.keys())
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(unique_images)
    n = len(unique_images)
    n_train = int(round(TRAIN_RATIO * n))
    n_val = int(round(VAL_RATIO * n))
    train_images = set(unique_images[:n_train])
    val_images = set(unique_images[n_train:n_train + n_val])
    test_images = set(unique_images[n_train + n_val:])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)
    train_records = [r for r in records if r["image_name"] in train_images]
    val_records = [r for r in records if r["image_name"] in val_images]
    test_records = [r for r in records if r["image_name"] in test_images]
    print("\nFIXED IMAGE-DISJOINT SPLIT")
    print("Split seed        :", SPLIT_SEED)
    print("Train QA pairs    :", len(train_records))
    print("Validation QA     :", len(val_records))
    print("Test QA           :", len(test_records))
    with open(SPLIT_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump({"split_seed": SPLIT_SEED, "train_images": sorted(train_images), "val_images": sorted(val_images),
            "test_images": sorted(test_images), }, f, indent=2)
    return train_records, val_records, test_records

def build_fixed_client_partition(train_records):
    rng = np.random.RandomState(CLIENT_PARTITION_SEED)
    indices = np.arange(len(train_records))
    rng.shuffle(indices)
    chunks = np.array_split(indices, 3)
    client_indices = {client: sorted(int(i) for i in chunk.tolist()) for client, chunk in zip(CLIENT_ORDER, chunks)}
    print("\nFIXED UNIFORM-RANDOM CLIENT PARTITION")
    for client in CLIENT_ORDER:
        idxs = client_indices[client]
        counts = Counter(train_records[i]["label"] for i in idxs)
        print(f"{client}: N={len(idxs)} | "
        f"NO={counts[0]} | YES={counts[1]}")
    with open(CLIENT_PARTITION_PATH, "w", encoding="utf-8") as f:
        json.dump({"partition_seed": CLIENT_PARTITION_SEED, "clients": client_indices, }, f, indent=2)
    return client_indices

class VQARadDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], ), ])
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)
        return {"image": image, "question": row["question"], "label": torch.tensor(row["label"], dtype=torch.long), }

class DatasetSubset(Dataset):
    def __init__(self, parent, indices):
        self.parent = parent
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.parent[self.indices[i]]

def collate(batch):
    return {"image": torch.stack([x["image"] for x in batch]), "question": [x["question"] for x in batch],
        "label": torch.stack([x["label"] for x in batch]).long(), }

class FederatedVQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        self.visual_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.question_dropout = nn.Dropout(REPRESENTATION_DROPOUT)
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM, num_classes=NUM_CLASSES, )
        # Same basic VQA setup as your VQA-RAD baseline:
        # encoders frozen; VQA head trainable.
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.question_encoder.parameters():
            p.requires_grad = False
    def forward(self, images, questions):
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z = self.vision_encoder(images)
            q = self.question_encoder(questions, images.device)
        z = self.visual_dropout(z)
        q = self.question_dropout(q)
        return self.vqa_model(z, q)

def get_federated_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("vqa_model.")}

def load_federated_state(model, state):
    full_state = model.state_dict()
    for k, v in state.items():
        full_state[k] = v.to(full_state[k].device)
    model.load_state_dict(full_state, strict=True)

def weighted_fedavg(local_states, local_counts):
    total = float(sum(local_counts))
    aggregated = {}
    for key in local_states[0].keys():
        ref = local_states[0][key]
        if torch.is_floating_point(ref):
            value = torch.zeros_like(ref)
            for state, count in zip(local_states, local_counts):
                value += state[key] * (float(count) / total)
            aggregated[key] = value
        else:
            aggregated[key] = ref.clone()
    return aggregated

def class_weights_from_records(records, device):
    counts = Counter(r["label"] for r in records)
    total = len(records)
    weights = []
    for cls in [0, 1]:
        n_cls = counts[cls]
        weights.append(1.0 if n_cls == 0 else total / (2.0 * n_cls))
    return torch.tensor(weights, dtype=torch.float32, device=device)

def class_weights_from_indices(records, indices, device):
    subset = [records[i] for i in indices]
    return class_weights_from_records(subset, device)

def calculate_metrics(labels, predictions):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    accuracy = float((labels == predictions).mean())
    recalls = []
    class_acc = {}
    for cls, name in [(0, "NO"), (1, "YES")]:
        mask = labels == cls
        if mask.sum() == 0:
            class_acc[name] = None
        else:
            r = float((predictions[mask] == cls).mean())
            class_acc[name] = r
            recalls.append(r)
    balanced = float(np.mean(recalls)) if recalls else 0.0
    return accuracy, balanced, class_acc

def train_local_client(global_state, client_dataset, client_indices, train_records, device, client_seed, ):
    set_seed(client_seed)
    local_model = FederatedVQA().to(device)
    load_federated_state(local_model, global_state)
    trainable = [p for p in local_model.parameters() if p.requires_grad]
    weights = class_weights_from_indices(train_records, client_indices, device, )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    generator = torch.Generator()
    generator.manual_seed(int(client_seed) + 100000)
    loader = DataLoader(client_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate, generator=generator, )
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for _ in range(LOCAL_EPOCHS):
        local_model.train()
        local_model.vision_encoder.eval()
        local_model.question_encoder.eval()
        for batch in loader:
            images = batch["image"].to(device)
            questions = batch["question"]
            labels = batch["label"].to(device)
            logits = local_model(images, questions)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            optimizer.step()
            pred = logits.argmax(dim=-1)
            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_correct += int((pred == labels).sum().item())
            total_seen += bs
    state = get_federated_state(local_model)
    metrics = {"loss": total_loss / max(total_seen, 1), "accuracy": total_correct / max(total_seen, 1),
        "num_examples": len(client_dataset), }
    del local_model, optimizer, criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, metrics

@torch.no_grad()
def evaluate(model, dataset, criterion, device):
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=collate, )
    model.eval()
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_n = 0
    labels_all = []
    preds_all = []
    for batch in loader:
        images = batch["image"].to(device)
        questions = batch["question"]
        labels = batch["label"].to(device)
        logits = model(images, questions)
        loss = criterion(logits, labels)
        pred = logits.argmax(dim=-1)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        labels_all.extend(labels.cpu().tolist())
        preds_all.extend(pred.cpu().tolist())
    acc, bal_acc, class_acc = calculate_metrics(labels_all, preds_all)
    return {"loss": total_loss / max(total_n, 1), "accuracy": acc, "balanced_accuracy": bal_acc,
        "NO_accuracy": class_acc["NO"], "YES_accuracy": class_acc["YES"], }

def communication_profile(model):
    state = get_federated_state(model)
    one_update_bytes = sum(int(v.numel()) * int(v.element_size()) for v in state.values())
    one_update_mib = one_update_bytes / (1024.0 ** 2)
    per_round_bytes = one_update_bytes * len(CLIENT_ORDER) * 2
    return {"one_model_update_bytes": int(one_update_bytes), "one_model_update_mib": float(one_update_mib),
        "per_round_bidirectional_mib": float(per_round_bytes / (1024.0 ** 2)),
        "full_run_bidirectional_mib": float(per_round_bytes * NUM_ROUNDS / (1024.0 ** 2)),
        "note": ("Counts federated VQA-head model state only. "
                 "Frozen ViT/DistilBERT are assumed installed at clients."), }

def run_one_seed(run_seed, train_dataset, val_dataset, test_dataset, train_records, client_indices, device, ):
    print("\n" + "#" * 105)
    print(f"FEDAVG VQA | VQA-RAD | 3 CLIENTS | SEED={run_seed}")
    print("#" * 105)
    set_seed(run_seed)
    seed_dir = OUTPUT_DIR / f"seed_{run_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    best_path = seed_dir / "fedavg_global_best.pth"
    history_path = seed_dir / "history.json"
    global_model = FederatedVQA().to(device)
    global_state = get_federated_state(global_model)
    global_weights = class_weights_from_records(train_records, device)
    eval_criterion = nn.CrossEntropyLoss(weight=global_weights)
    comm = communication_profile(global_model)
    client_datasets = {c: DatasetSubset(train_dataset, client_indices[c]) for c in CLIENT_ORDER}
    best_bal = -1.0
    best_acc = -1.0
    best_loss = float("inf")
    best_round = -1
    history = []
    for round_idx in range(1, NUM_ROUNDS + 1):
        print("\n" + "=" * 90)
        print(f"GLOBAL ROUND {round_idx}/{NUM_ROUNDS}")
        print("=" * 90)
        local_states = []
        local_counts = []
        local_metrics = {}
        for client_idx, client in enumerate(CLIENT_ORDER):
            client_seed = int(run_seed) + round_idx * 100 + client_idx
            state, metrics = train_local_client(global_state=global_state, client_dataset=client_datasets[client],
                client_indices=client_indices[client], train_records=train_records, device=device,
                client_seed=client_seed, )
            local_states.append(state)
            local_counts.append(len(client_datasets[client]))
            local_metrics[client] = metrics
            print(f"{client}: N={metrics['num_examples']} | "
            f"local acc={metrics['accuracy']:.4f} | "
            f"loss={metrics['loss']:.5f}")
        global_state = weighted_fedavg(local_states, local_counts)
        load_federated_state(global_model, global_state)
        val_metrics = evaluate(global_model, val_dataset, eval_criterion, device, )
        print(f"Global val acc={val_metrics['accuracy']:.4f} | "
        f"bal acc={val_metrics['balanced_accuracy']:.4f} | "
        f"loss={val_metrics['loss']:.5f}")
        history.append({"round": round_idx, "local": local_metrics, "validation": val_metrics, })
        improved = val_metrics["balanced_accuracy"] > best_bal + 1e-6
        tied_bal = (abs(val_metrics["balanced_accuracy"] - best_bal) <= 1e-6)
        better_acc_tie = (tied_bal and val_metrics["accuracy"] > best_acc + 1e-12)
        better_loss_tie = (
                tied_bal and abs(val_metrics["accuracy"] - best_acc) <= 1e-12 and val_metrics["loss"] < best_loss)
        if improved or better_acc_tie or better_loss_tie:
            best_bal = float(val_metrics["balanced_accuracy"])
            best_acc = float(val_metrics["accuracy"])
            best_loss = float(val_metrics["loss"])
            best_round = int(round_idx)
            torch.save(
                {"dataset": "VQA-RAD", "method": "FedAvg VQA", "run_seed": int(run_seed), "split_seed": SPLIT_SEED,
                    "client_partition_seed": CLIENT_PARTITION_SEED, "num_clients": 3, "num_rounds": NUM_ROUNDS,
                    "local_epochs": LOCAL_EPOCHS, "best_round": best_round, "best_validation": val_metrics,
                    "global_federated_state": global_state, "communication": comm, }, str(best_path))
    checkpoint = torch.load(str(best_path), map_location=device)
    load_federated_state(global_model, checkpoint["global_federated_state"], )
    final_val = evaluate(global_model, val_dataset, eval_criterion, device, )
    final_test = evaluate(global_model, test_dataset, eval_criterion, device, )
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("\nFINAL")
    print("Best round        :", best_round)
    print("Validation acc    :", f"{final_val['accuracy']:.4f}")
    print("Validation bal acc:", f"{final_val['balanced_accuracy']:.4f}")
    print("Test acc          :", f"{final_test['accuracy']:.4f}")
    print("Test bal acc      :", f"{final_test['balanced_accuracy']:.4f}")
    result = {"run_seed": int(run_seed), "best_round": int(best_round), "validation": final_val, "test": final_test,
        "communication": comm, "checkpoint": str(best_path), "history": str(history_path), }
    del global_model, eval_criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))

def aggregate_runs(all_runs):
    summary = {"dataset": "VQA-RAD", "method": "FedAvg VQA", "setting": "Federated", "num_clients": 3,
        "client_partition": "fixed_uniform_random_C1_C2_C3", "num_rounds": NUM_ROUNDS, "local_epochs": LOCAL_EPOCHS,
        "run_seeds": [r["run_seed"] for r in all_runs], "std_definition": "sample standard deviation, ddof=1",
        "representation_sent": "model parameters / updates", "transmitted_visual_tokens": None, "visual_KiB": None,
        "total_split_KiB": None, "model_update_communication": all_runs[0]["communication"], "validation": {},
        "test": {}, }
    for split_name in ["validation", "test"]:
        for metric in ["loss", "accuracy", "balanced_accuracy", "NO_accuracy", "YES_accuracy", ]:
            vals = [r[split_name][metric] for r in all_runs if r[split_name][metric] is not None]
            m, s = mean_std(vals)
            summary[split_name][metric] = {"mean": m, "std": s, "values": vals, }
    rounds = [r["best_round"] for r in all_runs]
    m, s = mean_std(rounds)
    summary["best_round"] = {"mean": m, "std": s, "values": rounds, }
    return summary

def save_csv(all_runs, summary):
    fields = ["run_seed", "best_round", "val_accuracy", "val_balanced_accuracy", "test_accuracy",
        "test_balanced_accuracy", "test_NO_accuracy", "test_YES_accuracy", "one_model_update_MiB",
        "per_round_bidirectional_MiB", "full_run_bidirectional_MiB", ]
    comm = summary["model_update_communication"]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in all_runs:
            writer.writerow(
                {"run_seed": r["run_seed"], "best_round": r["best_round"], "val_accuracy": r["validation"]["accuracy"],
                    "val_balanced_accuracy": r["validation"]["balanced_accuracy"],
                    "test_accuracy": r["test"]["accuracy"], "test_balanced_accuracy": r["test"]["balanced_accuracy"],
                    "test_NO_accuracy": r["test"]["NO_accuracy"], "test_YES_accuracy": r["test"]["YES_accuracy"],
                    "one_model_update_MiB": comm["one_model_update_mib"],
                    "per_round_bidirectional_MiB": comm["per_round_bidirectional_mib"],
                    "full_run_bidirectional_MiB": comm["full_run_bidirectional_mib"], })
        writer.writerow({})
        writer.writerow({"run_seed": "MEAN", "best_round": summary["best_round"]["mean"],
            "val_accuracy": summary["validation"]["accuracy"]["mean"],
            "val_balanced_accuracy": summary["validation"]["balanced_accuracy"]["mean"],
            "test_accuracy": summary["test"]["accuracy"]["mean"],
            "test_balanced_accuracy": summary["test"]["balanced_accuracy"]["mean"],
            "test_NO_accuracy": summary["test"]["NO_accuracy"]["mean"],
            "test_YES_accuracy": summary["test"]["YES_accuracy"]["mean"],
            "one_model_update_MiB": comm["one_model_update_mib"],
            "per_round_bidirectional_MiB": comm["per_round_bidirectional_mib"],
            "full_run_bidirectional_MiB": comm["full_run_bidirectional_mib"], })
        writer.writerow({"run_seed": "STD", "best_round": summary["best_round"]["std"],
            "val_accuracy": summary["validation"]["accuracy"]["std"],
            "val_balanced_accuracy": summary["validation"]["balanced_accuracy"]["std"],
            "test_accuracy": summary["test"]["accuracy"]["std"],
            "test_balanced_accuracy": summary["test"]["balanced_accuracy"]["std"],
            "test_NO_accuracy": summary["test"]["NO_accuracy"]["std"],
            "test_YES_accuracy": summary["test"]["YES_accuracy"]["std"], })

def main():
    print("\n" + "=" * 115)
    print("VQA-RAD FEDAVG VQA | 3 CLIENTS | 10 SEEDS")
    print("=" * 115)
    print("NUM_ROUNDS   :", NUM_ROUNDS)
    print("LOCAL_EPOCHS :", LOCAL_EPOCHS)
    print("RUN_SEEDS    :", RUN_SEEDS)
    print("No split point; no Z or Z_min transmission.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    if not VQARAD_ROOT.exists():
        raise FileNotFoundError(f"VQARAD_ROOT not found:\n{VQARAD_ROOT}")
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"IMAGE_FOLDER not found:\n{IMAGE_FOLDER}")
    records = load_closed_vqarad_records()
    train_records, val_records, test_records = (image_disjoint_split(records))
    train_dataset = VQARadDataset(train_records)
    val_dataset = VQARadDataset(val_records)
    test_dataset = VQARadDataset(test_records)
    client_indices = build_fixed_client_partition(train_records)
    all_runs = []
    for run_number, run_seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n" + "=" * 115)
        print(f"RUN {run_number}/{len(RUN_SEEDS)} | "
        f"SEED={run_seed}")
        print("=" * 115)
        result = run_one_seed(run_seed=run_seed, train_dataset=train_dataset, val_dataset=val_dataset,
            test_dataset=test_dataset, train_records=train_records, client_indices=client_indices, device=device, )
        all_runs.append(result)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8") as f:
            json.dump({"experiment": "VQA-RAD_FedAvg_VQA_3clients_10seeds", "completed_runs": len(all_runs),
                "target_runs": len(RUN_SEEDS), "num_rounds": NUM_ROUNDS, "local_epochs": LOCAL_EPOCHS,
                "runs": all_runs, }, f, indent=2)
    summary = aggregate_runs(all_runs)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_csv(all_runs, summary)
    v = summary["validation"]
    t = summary["test"]
    c = summary["model_update_communication"]
    print("\n" + "=" * 115)
    print("FINAL VQA-RAD FEDAVG VQA | 10 SEEDS")
    print("=" * 115)
    print(f"Validation Acc : "f"{100 * v['accuracy']['mean']:.2f} +/- "f"{100 * v['accuracy']['std']:.2f}%")
    print(f"Test Acc       : "f"{100 * t['accuracy']['mean']:.2f} +/- "f"{100 * t['accuracy']['std']:.2f}%")
    print(f"Test Bal. Acc  : "f"{100 * t['balanced_accuracy']['mean']:.2f} +/- "f"{100 * t['balanced_accuracy']['std']:.2f}%")
    print("\nFedAvg communication:")
    print(f"One model/update     : "f"{c['one_model_update_mib']:.3f} MiB")
    print(f"Per round, down+up   : "f"{c['per_round_bidirectional_mib']:.3f} MiB")
    print(f"Full 8-round run     : "f"{c['full_run_bidirectional_mib']:.3f} MiB")
    print("\nFinal-table row:")
    print("Method                     : FedAvg VQA")
    print("Setting                    : Federated")
    print("Transmitted visual tokens  : N/A")
    print("Representation sent        : Model parameters / updates")
    print("Visual KiB                 : N/A")
    print("Total split KiB            : N/A")
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)

if __name__ == "__main__":
    main()
