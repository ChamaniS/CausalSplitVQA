# ============================================================
# 7_FedAvg_VQA_SLAKE_MODALITY_10seeds.py
#
# SLAKE FedAvg VQA baseline
# SAME MODALITY CLIENT DISTRIBUTION AS CAUSALSPLIT-VQA SPLITFED
#
# Clients:
#   Client 1 = MRI
#   Client 2 = X-Ray
#   Client 3 = Other
#
# IMPORTANT:
#   - NO split point
#   - NO Z transmission
#   - NO Z_min transmission
#   - NO grounding module
#   - NO MCSR
#   - NO counterfactual stages
#
# Each client trains a complete basic VQA model:
#
#   Image ----> Frozen ViT ----------------\
#                                         ---> Trainable VQA head ---> Yes/No
#   Question -> Frozen DistilBERT --------/
#
# FedAvg aggregates the TRAINABLE VQA-head parameters.
#
# Federated protocol:
#   NUM_ROUNDS   = 8
#   LOCAL_EPOCHS = 5
#
# SLAKE basic-VQA settings:
#   BATCH_SIZE        = 8
#   EVAL_BATCH_SIZE   = 8
#   LEARNING_RATE     = 2e-4
#   WEIGHT_DECAY      = 1e-4
#   SERVER_HIDDEN_DIM = 384
#   LOSS              = CrossEntropyLoss()
#
# Multi-seed:
#   seeds 42..51
#   mean +/- sample std (ddof=1)
#
# Best global round:
#   primary   = validation accuracy
#   tie-break = lower validation loss
#
# Client partition is determined from SLAKE's raw "modality" field
# using the SAME modality mapping/resolution logic as the supplied
# modality-partitioned SplitFed code:
#
#   MRI   -> labels containing "mri" or exactly "mr"
#   X-Ray -> x-ray / xray / x ray / radiograph
#   Other -> everything else
#
# For robust metadata matching, modality is resolved using:
#   1. exact (image name, normalized question)
#   2. unique question-level modality
#   3. unique image-level modality
#   4. fallback = Other
# ============================================================
import sys
import json
import csv
import random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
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
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel
SLAKE_ROOT = Path(r"C:\Users\csj5\Projects\Data\Slake\SLAKE")

CLIENT_ORDER = ["MRI", "X-Ray", "Other", ]

NUM_ROUNDS = 8
LOCAL_EPOCHS = 5

BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
NUM_CLASSES = 2
RUN_SEEDS = list(range(42, 52, ))

OUTPUT_DIR = (PROJECT_ROOT / "step7_fedavg_vqa_slake_modality_3clients_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
ALL_RUNS_JSON = (OUTPUT_DIR / "fedavg_vqa_slake_modality_all_seed_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "fedavg_vqa_slake_modality_10seed_mean_std.json")
SUMMARY_CSV = (OUTPUT_DIR / "fedavg_vqa_slake_modality_10seed_mean_std.csv")
PARTITION_JSON = (OUTPUT_DIR / "slake_modality_partition_counts.json")

def set_seed(seed, ):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
    if ("mri" in m or m == "mr"):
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
    candidates = [Path(slake_root) / f"{split}.json"]
    if split == "validate":
        candidates += [Path(slake_root) / "validation.json",
                       Path(slake_root) / "val.json", ]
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
            image_name = normalize_image_name(row.get("img_name", "", ))
            question = normalize_text(row.get("question", "", ))
            modality = str(row.get("modality", "Other", ))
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
        question_modalities = self.by_question.get(question_norm, [], )
        if question_modalities:
            unique_q = set(question_modalities)
            if len(unique_q) == 1:
                return next(iter(unique_q))
        image_modalities = self.by_image.get(image_name, [], )
        if image_modalities:
            unique_i = set(image_modalities)
            if len(unique_i) == 1:
                return next(iter(unique_i))
        return "Other"

def collate_fn(batch, ):
    return {"image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "img_name": [str(sample.get("img_name", "", )) for sample in batch],
        "dataset_index": torch.tensor([int(sample["dataset_index"]) for sample in batch], dtype=torch.long, ),
        "modality": [str(sample.get("modality", "Other", )) for sample in batch], }

class ModalityAnnotatedDataset(Dataset):
    def __init__(self, base_dataset, raw_rows, ):
        self.base_dataset = base_dataset
        self.resolver = ModalityResolver(raw_rows)
        self.modalities = []
        self.image_names = []
        self.questions = []
        # ----------------------------------------------------
        # Resolve modality for every canonical SLAKE item.
        # This guarantees that the FedAvg client assignment
        # matches the same canonical dataset used for training.
        # ----------------------------------------------------
        print("\nResolving modalities for canonical SLAKE dataset...")
        for index in range(len(self.base_dataset)):
            sample = self.base_dataset[index]
            img_name = str(sample.get("img_name", "", ))
            question = str(sample["question"])
            raw_modality = self.resolver.resolve(img_name, question, )
            client_modality = canonical_client_modality(raw_modality)
            self.modalities.append(client_modality)
            self.image_names.append(img_name)
            self.questions.append(question)
    def __len__(self, ):
        return len(self.base_dataset)
    def __getitem__(self, index, ):
        sample = dict(self.base_dataset[index])
        sample["dataset_index"] = int(index)
        sample["modality"] = self.modalities[index]
        # Ensure img_name is available to evaluation.
        if "img_name" not in sample:
            sample["img_name"] = self.image_names[index]
        return sample

class DatasetSubset(Dataset):
    def __init__(self, parent_dataset, indices, ):
        self.parent_dataset = parent_dataset
        self.indices = list(indices)
    def __len__(self, ):
        return len(self.indices)
    def __getitem__(self, index, ):
        return self.parent_dataset[self.indices[index]]

def build_modality_split(split, ):
    base_dataset = SlakeDataset(slake_root=SLAKE_ROOT,
        split=split,
        english_only=True,
        closed_only=True, )
    raw_rows = load_raw_slake_metadata(SLAKE_ROOT, split, )
    dataset = ModalityAnnotatedDataset(base_dataset=base_dataset,
        raw_rows=raw_rows, )
    client_indices = {client: [] for client in CLIENT_ORDER}
    for index, modality in enumerate(dataset.modalities):
        client_indices[modality].append(index)
    print(f"\n{split.upper()} MODALITY PARTITION")
    print("-" * 80)
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "
        f"{len(client_indices[client])}")
    print(f"  {'Total':<8}: "
    f"{len(dataset)}")
    if (sum(len(client_indices[client]) for client in CLIENT_ORDER) != len(dataset)):
        raise RuntimeError("Modality client partition does not cover all SLAKE samples.")
    return (dataset, client_indices,)

class FederatedVQA(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224",pretrained=True, )
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased", )
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim,
            question_dim=self.question_encoder.dim,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, )

        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.question_encoder.parameters():
            p.requires_grad = False
    def forward(self, images, questions, ):
        device = images.device
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z = self.vision_encoder(images)
            q = self.question_encoder(questions, device, )
        # IMPORTANT:
        # z and q exist INSIDE the complete local VQA model.
        # They are NOT transmitted across a split point.
        logits = self.vqa_model(z, q, )
        return logits


def get_federated_state(model, ):
    return {key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if key.startswith("vqa_model.")}
def load_federated_state(model, state, ):
    full_state = model.state_dict()
    for key, value in state.items():
        if key not in full_state:
            raise KeyError(f"Missing model key: {key}")
        full_state[key] = value.to(full_state[key].device)
    model.load_state_dict(full_state, strict=True, )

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

        if not torch.is_floating_point(first_tensor):
            global_state[key] = first_tensor.clone()
            continue
        averaged = torch.zeros_like(first_tensor)
        for state_dict, n_k in zip(local_state_dicts, local_sample_counts, ):
            weight = (float(n_k) / total_samples)
            averaged += (state_dict[key] * weight)
        global_state[key] = averaged
    return global_state

def train_local_client(global_state, client_dataset, device, client_seed, ):
    set_seed(client_seed)
    local_model = (FederatedVQA().to(device))
    # Start each local update from current global VQA-head state.
    load_federated_state(local_model, global_state, )
    trainable_parameters = [p for p in local_model.parameters() if p.requires_grad]
    # Same loss used in the SLAKE basic VQA baseline.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, )
    generator = torch.Generator()
    generator.manual_seed(int(client_seed) + 100000)
    loader = DataLoader(client_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        generator=generator, )
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for local_epoch in range(1, LOCAL_EPOCHS + 1, ):
        local_model.train()
        # Frozen encoders must remain eval.
        local_model.vision_encoder.eval()
        local_model.question_encoder.eval()
        for batch in loader:
            images = batch["image"].to(device)
            questions = batch["question"]
            labels = batch["label"].to(device)
            logits = local_model(images, questions, )
            loss = criterion(logits, labels, )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pred = logits.argmax(dim=-1)
            bs = labels.size(0)
            total_loss += (float(loss.item()) * bs)
            total_correct += int((pred == labels).sum().item())
            total_seen += bs
    local_state = get_federated_state(local_model)
    metrics = {"loss": total_loss / max(total_seen, 1, ),
        "accuracy": total_correct / max(total_seen, 1, ),
        "num_training_examples": int(len(client_dataset)), }
    del (local_model, optimizer, criterion,)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (local_state, metrics,)

@torch.no_grad()
def evaluate(model, dataset, device, ):
    loader = DataLoader(dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn, )
    criterion = nn.CrossEntropyLoss()
    model.eval()
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    per_client = {client: {"correct": 0,
        "count": 0, }
        for client in CLIENT_ORDER}
    for batch in loader:
        images = batch["image"].to(device)
        questions = batch["question"]
        labels = batch["label"].to(device)
        modalities = batch["modality"]
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        pred = logits.argmax(dim=-1)
        bs = labels.size(0)
        total_loss += (float(loss.item()) * bs)
        total_correct += int((pred == labels).sum().item())
        total_samples += bs
        for b in range(bs):
            client = modalities[b]
            per_client[client]["count"] += 1
            if (pred[b].item() == labels[b].item()):
                per_client[client]["correct"] += 1
    client_metrics = {}
    for client in CLIENT_ORDER:
        count = per_client[client]["count"]
        correct = per_client[client]["correct"]
        client_metrics[client] = {"num_samples": int(count),
            "accuracy": float(correct / count if count > 0 else 0.0), }
    return {"loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "per_client": client_metrics, }

def communication_profile(model, ):
    state = get_federated_state(model)
    one_update_bytes = sum(int(tensor.numel()) * int(tensor.element_size())
                           for tensor in state.values())
    per_round_bytes = (one_update_bytes * len(CLIENT_ORDER) * 2)
    return {"one_model_update_bytes": int(one_update_bytes),
        "one_model_update_mib": float(one_update_bytes / (1024.0 ** 2)),
        "per_round_bidirectional_mib": float(per_round_bytes / (1024.0 ** 2)),
        "full_run_bidirectional_mib": float(per_round_bytes * NUM_ROUNDS / (1024.0 ** 2)),
        "note": ("FedAvg communicates VQA-head model parameters/updates. "
                 "There is no activation split communication."), }

def run_one_seed(run_seed, train_dataset, val_dataset, test_dataset, train_client_indices, device, ):
    print("\n" + "#" * 112)
    print(f"SLAKE FEDAVG VQA | "
    f"MODALITY CLIENTS | "
    f"SEED={run_seed}")
    print("#" * 112)
    set_seed(run_seed)
    seed_dir = (OUTPUT_DIR / f"seed_{run_seed}")
    seed_dir.mkdir(parents=True, exist_ok=True, )
    best_path = (seed_dir / "fedavg_global_best.pth")
    history_path = (seed_dir / "training_history.json")

    global_model = (FederatedVQA().to(device))
    global_state = get_federated_state(global_model)
    communication = communication_profile(global_model)

    client_train_datasets = {}
    for client in CLIENT_ORDER:
        indices = train_client_indices[client]
        if len(indices) == 0:
            raise RuntimeError(f"Client '{client}' has 0 training samples.")
        client_train_datasets[client] = DatasetSubset(train_dataset, indices, )
    print("\nTraining client sizes:")
    for client in CLIENT_ORDER:
        print(f"  {client:<8}: "
        f"{len(client_train_datasets[client])}")

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    history = []

    for round_idx in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 100)
        print(f"GLOBAL ROUND "
        f"{round_idx}/"
        f"{NUM_ROUNDS}")
        print("=" * 100)
        local_states = []
        local_counts = []
        client_round_metrics = {}

        for client_index, client_name in enumerate(CLIENT_ORDER):
            local_dataset = client_train_datasets[client_name]
            client_seed = (int(run_seed) + round_idx * 100 + client_index)
            local_state, local_metrics = train_local_client(global_state=global_state,
                client_dataset=local_dataset,
                device=device,
                client_seed=client_seed, )
            local_states.append(local_state)
            local_counts.append(len(local_dataset))
            client_round_metrics[client_name] = local_metrics
            print(f"  {client_name:<8} "
            f"N={len(local_dataset):4d} | "
            f"loss={local_metrics['loss']:.5f} | "
            f"acc={local_metrics['accuracy']:.4f}")

        global_state = weighted_fedavg(local_state_dicts=local_states,
            local_sample_counts=local_counts, )
        load_federated_state(global_model, global_state, )

        val_metrics = evaluate(global_model, val_dataset, device, )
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

        improved = (val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        tied_better_loss = (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12
                            and
                            val_metrics["loss"] < best_val_loss)
        if (improved or tied_better_loss):
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_idx)
            torch.save({"dataset": "SLAKE",
                "method": "FedAvg VQA",
                "partition": "modality",
                "clients": CLIENT_ORDER,
                "run_seed": int(run_seed),
                "num_rounds": int(NUM_ROUNDS),
                "local_epochs": int(LOCAL_EPOCHS),
                "best_round": int(best_round),
                "global_federated_state": global_state,
                "best_validation": val_metrics,
                "communication": communication, }, str(best_path), )

    checkpoint = torch.load(str(best_path), map_location=device, )
    load_federated_state(global_model, checkpoint["global_federated_state"], )

    final_val = evaluate(global_model, val_dataset, device, )
    final_test = evaluate(global_model, test_dataset, device, )
    with open(history_path, "w", encoding="utf-8", ) as f:
        json.dump(history, f, indent=2, )
    print("\n" + "=" * 95)
    print(f"FINAL SLAKE FEDAVG | "
    f"SEED={run_seed}")
    print("=" * 95)
    print(f"Best round          : "
    f"{best_round}")
    print(f"Validation accuracy : "
    f"{final_val['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  Val {client:<8}: "
        f"{final_val['per_client'][client]['accuracy']:.4f}")
    print(f"Test accuracy       : "
    f"{final_test['accuracy']:.4f}")
    for client in CLIENT_ORDER:
        print(f"  Test {client:<8}: "
        f"{final_test['per_client'][client]['accuracy']:.4f}")
    result = {"run_seed": int(run_seed),
        "best_round": int(best_round),
        "validation": final_val,
        "test": final_test,
        "communication": communication,
        "checkpoint": str(best_path),
        "history": str(history_path), }
    del global_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values, ):
    arr = np.asarray(values, dtype=np.float64, )
    if arr.size == 0:
        return (float("nan"), float("nan"),)
    if arr.size == 1:
        return (float(arr[0]), 0.0,)
    return (float(arr.mean()),
            float(arr.std(ddof=1)),)

def aggregate_runs(all_runs, ):
    summary = {"dataset": "SLAKE",
        "method": "FedAvg VQA",
        "setting": "Federated",
        "partition": "modality",
        "clients": CLIENT_ORDER,
        "num_clients": len(CLIENT_ORDER),
        "num_rounds": int(NUM_ROUNDS),
        "local_epochs": int(LOCAL_EPOCHS),
        "run_seeds": [int(x) for x in RUN_SEEDS],
        "std_definition": "sample standard deviation across 10 seeds, ddof=1",
        "representation_sent": "model parameters / updates",
        "transmitted_visual_tokens": None,
        "visual_KiB": None,
        "total_split_KiB": None,
        "model_update_communication": all_runs[0]["communication"],
        "validation": {},
        "test": {}, }

    for split_name in ["validation", "test", ]:
        for metric in ["loss", "accuracy", ]:
            values = [run[split_name][metric] for run in all_runs]
            m, s = mean_std(values)
            summary[split_name][metric] = {"mean": m,
                "std": s,
                "values": values, }

        summary[split_name]["per_client"] = {}
        for client in CLIENT_ORDER:
            values = [run[split_name]["per_client"][client]["accuracy"] for run in all_runs]
            m, s = mean_std(values)
            summary[split_name]["per_client"][client] = {"mean": m,
                "std": s,
                "values": values,
                "num_samples": int(all_runs[0][split_name]["per_client"][client]["num_samples"]), }
    best_rounds = [run["best_round"] for run in all_runs]
    m, s = mean_std(best_rounds)
    summary["best_round"] = {"mean": m,
        "std": s,
        "values": best_rounds, }
    return summary

def save_summary_csv(all_runs, summary, ):
    fields = ["run_seed", "best_round",
        "validation_accuracy", "test_accuracy",
        "val_MRI_accuracy", "val_X-Ray_accuracy", "val_Other_accuracy",
        "test_MRI_accuracy", "test_X-Ray_accuracy", "test_Other_accuracy",
        "validation_loss", "test_loss",
        "one_model_update_MiB", "per_round_bidirectional_MiB", "full_run_bidirectional_MiB",
        "checkpoint", ]
    comm = summary["model_update_communication"]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for run in all_runs:
            writer.writerow({"run_seed": run["run_seed"],
                "best_round": run["best_round"],
                "validation_accuracy": run["validation"]["accuracy"],
                "test_accuracy": run["test"]["accuracy"],
                "val_MRI_accuracy": run["validation"]["per_client"]["MRI"]["accuracy"],
                "val_X-Ray_accuracy": run["validation"]["per_client"]["X-Ray"]["accuracy"],
                "val_Other_accuracy": run["validation"]["per_client"]["Other"]["accuracy"],
                "test_MRI_accuracy": run["test"]["per_client"]["MRI"]["accuracy"],
                "test_X-Ray_accuracy": run["test"]["per_client"]["X-Ray"]["accuracy"],
                "test_Other_accuracy": run["test"]["per_client"]["Other"]["accuracy"],
                "validation_loss": run["validation"]["loss"],
                "test_loss": run["test"]["loss"],
                "one_model_update_MiB": comm["one_model_update_mib"],
                "per_round_bidirectional_MiB": comm["per_round_bidirectional_mib"],
                "full_run_bidirectional_MiB": comm["full_run_bidirectional_mib"],
                "checkpoint": run["checkpoint"], })
        writer.writerow({})

        writer.writerow({"run_seed": "MEAN",
            "best_round": summary["best_round"]["mean"],
            "validation_accuracy": summary["validation"]["accuracy"]["mean"],
            "test_accuracy": summary["test"]["accuracy"]["mean"],
            "val_MRI_accuracy": summary["validation"]["per_client"]["MRI"]["mean"],
            "val_X-Ray_accuracy": summary["validation"]["per_client"]["X-Ray"]["mean"],
            "val_Other_accuracy": summary["validation"]["per_client"]["Other"]["mean"],
            "test_MRI_accuracy": summary["test"]["per_client"]["MRI"]["mean"],
            "test_X-Ray_accuracy": summary["test"]["per_client"]["X-Ray"]["mean"],
            "test_Other_accuracy": summary["test"]["per_client"]["Other"]["mean"],
            "validation_loss": summary["validation"]["loss"]["mean"],
            "test_loss": summary["test"]["loss"]["mean"],
            "one_model_update_MiB": comm["one_model_update_mib"],
            "per_round_bidirectional_MiB": comm["per_round_bidirectional_mib"],
            "full_run_bidirectional_MiB": comm["full_run_bidirectional_mib"], })

        writer.writerow({"run_seed": "STD",
            "best_round": summary["best_round"]["std"],
            "validation_accuracy": summary["validation"]["accuracy"]["std"],
            "test_accuracy": summary["test"]["accuracy"]["std"],
            "val_MRI_accuracy": summary["validation"]["per_client"]["MRI"]["std"],
            "val_X-Ray_accuracy": summary["validation"]["per_client"]["X-Ray"]["std"],
            "val_Other_accuracy": summary["validation"]["per_client"]["Other"]["std"],
            "test_MRI_accuracy": summary["test"]["per_client"]["MRI"]["std"],
            "test_X-Ray_accuracy": summary["test"]["per_client"]["X-Ray"]["std"],
            "test_Other_accuracy": summary["test"]["per_client"]["Other"]["std"],
            "validation_loss": summary["validation"]["loss"]["std"],
            "test_loss": summary["test"]["loss"]["std"], })

def main():
    print("\n" + "=" * 120)
    print("SLAKE FEDAVG VQA | "
          "MODALITY CLIENTS MRI / X-RAY / OTHER | "
          "10 SEEDS")
    print("=" * 120)
    print("No split point.")
    print("No Z/Z_min transmission.")
    print("Clients:", CLIENT_ORDER, )
    print("NUM_ROUNDS   :", NUM_ROUNDS, )
    print("LOCAL_EPOCHS :", LOCAL_EPOCHS, )
    print("RUN_SEEDS    :", RUN_SEEDS, )
    print("\nSLAKE basic-VQA settings:")
    print("BATCH_SIZE       :", BATCH_SIZE, )
    print("LEARNING_RATE    :", LEARNING_RATE, )
    print("WEIGHT_DECAY     :", WEIGHT_DECAY, )
    print("SERVER_HIDDEN_DIM:", SERVER_HIDDEN_DIM, )
    print("Loss             : CrossEntropyLoss")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    if not SLAKE_ROOT.exists():
        raise FileNotFoundError(f"SLAKE_ROOT not found:\n"
        f"{SLAKE_ROOT}")

    print("\n" + "=" * 110)
    print("BUILDING SAME SLAKE MODALITY CLIENT PARTITION AS SPLITFED")
    print("=" * 110)
    (train_dataset, train_client_indices,) = build_modality_split("train")
    (val_dataset, val_client_indices,) = build_modality_split("validate")
    (test_dataset, test_client_indices,) = build_modality_split("test")
    partition_counts = {"train": {client: int(len(train_client_indices[client])) for client in CLIENT_ORDER},
        "validate": {client: int(len(val_client_indices[client])) for client in CLIENT_ORDER},
        "test": {client: int(len(test_client_indices[client])) for client in CLIENT_ORDER}, }
    with open(PARTITION_JSON, "w", encoding="utf-8", ) as f:
        json.dump({"dataset": "SLAKE",
            "partition": "modality",
            "clients": CLIENT_ORDER,
            "counts": partition_counts, }, f, indent=2, )
    print("\nPartition counts saved:", PARTITION_JSON, )

    all_runs = []
    for run_number, run_seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n" + "=" * 120)
        print(f"RUN "
        f"{run_number}/"
        f"{len(RUN_SEEDS)} | "
        f"SEED={run_seed}")
        print("=" * 120)
        result = run_one_seed(run_seed=run_seed,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            train_client_indices=train_client_indices,
            device=device, )
        all_runs.append(result)
        # Save after every seed.
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({"experiment": "SLAKE_FedAvg_VQA_modality_3clients_10seeds",
                "completed_runs": int(len(all_runs)),
                "target_runs": int(len(RUN_SEEDS)),
                "partition": "modality",
                "clients": CLIENT_ORDER,
                "partition_counts": partition_counts,
                "num_rounds": int(NUM_ROUNDS),
                "local_epochs": int(LOCAL_EPOCHS),
                "runs": all_runs, }, f, indent=2, )

    summary = aggregate_runs(all_runs)
    summary["partition_counts"] = partition_counts
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    save_summary_csv(all_runs, summary, )

    print("\n" + "=" * 120)
    print("FINAL SLAKE FEDAVG VQA | "
          "MODALITY CLIENTS | "
          "10 SEEDS")
    print("=" * 120)
    print(f"Validation Accuracy : "f"{100.0 * summary['validation']['accuracy']['mean']:.2f} "f"+/- "f"{100.0 * summary['validation']['accuracy']['std']:.2f}%")
    print(f"Test Accuracy       : "f"{100.0 * summary['test']['accuracy']['mean']:.2f} "f"+/- "f"{100.0 * summary['test']['accuracy']['std']:.2f}%")

    print("\nValidation by modality:")
    for client in CLIENT_ORDER:
        client_summary = (summary["validation"]["per_client"][client])
        print(f"  {client:<8}: "
        f"{100.0 * client_summary['mean']:.2f} "
        f"+/- "
        f"{100.0 * client_summary['std']:.2f}% "
        f"(N={client_summary['num_samples']})")
    print("\nTest by modality:")
    for client in CLIENT_ORDER:
        client_summary = (summary["test"]["per_client"][client])
        print(f"  {client:<8}: "
        f"{100.0 * client_summary['mean']:.2f} "
        f"+/- "
        f"{100.0 * client_summary['std']:.2f}% "
        f"(N={client_summary['num_samples']})")
    print("\nIndividual test accuracies:")
    for run in all_runs:
        print(f"  Seed "
        f"{run['run_seed']} | "
        f"best round="
        f"{run['best_round']} | "
        f"val="
        f"{100.0 * run['validation']['accuracy']:.2f}% | "
        f"test="
        f"{100.0 * run['test']['accuracy']:.2f}%")
    print("\nPaper table values:")
    print(f"  Val. Acc. = "f"{100.0 * summary['validation']['accuracy']['mean']:.2f} "f"+/- "f"{100.0 * summary['validation']['accuracy']['std']:.2f}")
    print(f"  Test Acc. = "f"{100.0 * summary['test']['accuracy']['mean']:.2f} "f"+/- "f"{100.0 * summary['test']['accuracy']['std']:.2f}")
    print("\nFinal comparison-table row:")
    print("  Method                    : FedAvg VQA")
    print("  Setting                   : Federated")
    print("  Client distribution       : MRI / X-Ray / Other")
    print("  Transmitted visual tokens : N/A")
    print("  Representation sent       : Model parameters / updates")
    print("  Visual KiB                : N/A")
    print("  Total split KiB           : N/A")
    comm = summary["model_update_communication"]
    print("\nFedAvg parameter communication:")
    print(f"  One model/update   : "f"{comm['one_model_update_mib']:.3f} MiB")
    print(f"  Per round down+up  : "f"{comm['per_round_bidirectional_mib']:.3f} MiB")
    print(f"  Full {NUM_ROUNDS}-round run : "f"{comm['full_run_bidirectional_mib']:.3f} MiB")
    print("\nSaved outputs:")
    print(" ", PARTITION_JSON, )
    print(" ", ALL_RUNS_JSON, )
    print(" ", SUMMARY_JSON, )
    print(" ", SUMMARY_CSV, )
    print("=" * 120 + "\n")

if __name__ == "__main__":
    main()
