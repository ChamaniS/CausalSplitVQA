# ============================================================
# 8_BottleNetPP_SplitFed_SLAKE_10seeds.py
#
# SLAKE BOTTLENET++-STYLE SPLITFED
#
# SAME CLIENT PARTITION AS CAUSALSPLIT-VQA:
#
#   Client 1 = MRI
#   Client 2 = X-Ray
#   Client 3 = Other
#
# Expected QA counts:
#
#              Train    Validation    Test
# MRI           430        101         79
# X-Ray         179         61         55
# Other        1072        196        221
#
# SplitFed:
#   8 global rounds
#   5 local epochs
#   weighted FedAvg
#
# Frozen:
#   ViT-S/16
#   DistilBERT
#
# Trainable:
#   BottleNet++ client encoder
#   BottleNet++ server decoder
#   ServerVQAModel
#
# ------------------------------------------------------------
# CLIENT-SIDE PIPELINE
#
# Image
#   |
# Frozen ViT
#   |
# Z [B,196,384]
#   |
# reshape
#   v
# [B,384,14,14]
#   |
# BottleNet++ encoder
#   Conv2d(384 -> 8, kernel=2, stride=2)
#   BatchNorm2d
#   Sigmoid
#   |
#   v
# [B,8,7,7]
#
#   >>> ONLY THIS VISUAL ACTIVATION IS TRANSMITTED <<<
#
# Question
#   |
# Frozen DistilBERT
#   |
# q [B,768]
#   |
# transmitted to server
#
# ------------------------------------------------------------
# SERVER-SIDE PIPELINE
#
# [B,8,7,7]
#   |
# BottleNet++ decoder
#   ConvTranspose2d(8 -> 384, kernel=2, stride=2)
#   BatchNorm2d
#   ReLU
#   |
# [B,384,14,14]
#   |
# reshape
#   v
# [B,196,384]
#   |
# ServerVQAModel + q
#   |
# Yes / No
#
# ------------------------------------------------------------
# COMMUNICATION
#
# BottleNet++ visual:
#   8 x 7 x 7 = 392 float32 values
#
#   392 * 4 / 1024
#   = 1.53125 KiB/sample
#
# Question:
#   768 * 4 / 1024
#   = 3.00 KiB/sample
#
# Total:
#   4.53125 KiB/sample
#
# CausalSplit-VQA K=1:
#   visual = 1.50 KiB
#   total  = 4.50 KiB
#
# Thus this is approximately communication-matched.
#
# This is a BottleNet++-STYLE reliable-channel implementation.
# Original BottleNet++ also considers noisy communication
# channels. Here the channel is identity so that the experiment
# isolates learned split-point compression.
import sys
import json
import csv
import gc
import copy
import random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (Dataset, DataLoader, )
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "groundedcf").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "groundedcf").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT), )

from causalsplit.data import (SlakeDataset, )
from causalsplit.models import (FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel, )
SLAKE_ROOT = Path(r"C:\Users\csj5\Projects\Data\Slake\SLAKE")
CLIENT_ORDER = ["MRI", "X-Ray", "Other", ]
EXPECTED_COUNTS = {
    "train": {"MRI": 430, "X-Ray": 179, "Other": 1072, },
    "validate": {"MRI": 101, "X-Ray": 61, "Other": 196, },
    "test": {"MRI": 79, "X-Ray": 55, "Other": 221, }, }

NUM_ROUNDS = 8
LOCAL_EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SERVER_HIDDEN_DIM = 384
NUM_CLASSES = 2
GRID_SIZE = 14
NUM_PATCH_TOKENS = 196
VISUAL_DIM = 384
QUESTION_DIM = 768
BYTES_PER_FLOAT = 4
BOTTLENECK_CHANNELS = 8
BOTTLENECK_KERNEL_SIZE = 2
BOTTLENECK_STRIDE = 2
BOTTLENECK_HEIGHT = 7
BOTTLENECK_WIDTH = 7
BOTTLENECK_VALUES = (BOTTLENECK_CHANNELS * BOTTLENECK_HEIGHT * BOTTLENECK_WIDTH)
VISUAL_KIB_PER_SAMPLE = (BOTTLENECK_VALUES * BYTES_PER_FLOAT / 1024.0)
QUESTION_KIB_PER_SAMPLE = (QUESTION_DIM * BYTES_PER_FLOAT / 1024.0)
TOTAL_KIB_PER_SAMPLE = (VISUAL_KIB_PER_SAMPLE + QUESTION_KIB_PER_SAMPLE)
FULL_VISUAL_KIB_PER_SAMPLE = (NUM_PATCH_TOKENS * VISUAL_DIM * BYTES_PER_FLOAT / 1024.0)
VISUAL_REDUCTION_PERCENT = (1.0 - VISUAL_KIB_PER_SAMPLE / FULL_VISUAL_KIB_PER_SAMPLE) * 100.0
RUN_SEEDS = list(range(42, 52, ))
OUTPUT_DIR = (PROJECT_ROOT / "bottlenetpp_splitfed_slake_modality_10seeds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
ALL_RUNS_JSON = (OUTPUT_DIR / "bottlenetpp_splitfed_slake_all_results.json")
SUMMARY_JSON = (OUTPUT_DIR / "bottlenetpp_splitfed_slake_summary.json")
SUMMARY_CSV = (OUTPUT_DIR / "bottlenetpp_splitfed_slake_summary.csv")
PARTITION_JSON = (OUTPUT_DIR / "slake_modality_partition.json")

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator

def normalize_text(text):
    return " ".join(str(text).strip().lower().split())
def normalize_image_name(image_name):
    return (Path(str(image_name)).name.lower())

def canonical_client_modality(raw_modality, ):
    modality = normalize_text(raw_modality)
    if ("mri" in modality or modality == "mr"):
        return "MRI"
    if ("x-ray" in modality or "xray" in modality or "x ray" in modality or "radiograph" in modality):
        return "X-Ray"
    return "Other"

def find_split_json(slake_root, split, ):
    candidates = [
        Path(slake_root) / f"{split}.json"
    ]
    if split == "validate":
        candidates += [
            Path(slake_root) / "validation.json",
            Path(slake_root) / "val.json", ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find raw SLAKE JSON "
    f"for split '{split}'.")

def load_raw_slake_metadata(slake_root, split, ):
    json_path = (find_split_json(slake_root, split, ))
    with open(json_path, "r", encoding="utf-8", ) as f:
        rows = json.load(f)
    if not isinstance(rows, list, ):
        raise RuntimeError(f"Expected list in "
        f"{json_path}")
    return rows

class ModalityResolver:
    def __init__(self, raw_rows, ):
        self.by_image_question = {}
        self.by_question = defaultdict(list)
        self.by_image = defaultdict(list)
        for row in raw_rows:
            image_name = (normalize_image_name(row.get("img_name", "", )))
            question = (normalize_text(row.get("question", "", )))
            modality = str(row.get("modality", "Other", ))
            self.by_image_question[(image_name, question,)] = modality
            if question:
                self.by_question[question].append(modality)
            if image_name:
                self.by_image[image_name].append(modality)
    def resolve(self, image_name, question, ):
        image_name = (normalize_image_name(image_name))
        question = (normalize_text(question))
        key = (image_name, question,)
        # 1. exact image + question
        if key in self.by_image_question:
            return self.by_image_question[key]
        # 2. unique question modality
        question_modalities = (self.by_question.get(question, [], ))
        if question_modalities:
            unique_modalities = set(question_modalities)
            if len(unique_modalities) == 1:
                return next(iter(unique_modalities))
        # 3. unique image modality
        image_modalities = (self.by_image.get(image_name, [], ))
        if image_modalities:
            unique_modalities = set(image_modalities)
            if len(unique_modalities) == 1:
                return next(iter(unique_modalities))
        # 4. fallback
        return "Other"

class ModalityAnnotatedDataset(Dataset):
    def __init__(self, base_dataset, raw_rows, ):
        self.base_dataset = (base_dataset)
        self.resolver = (ModalityResolver(raw_rows))
        self.modalities = []
        self.image_names = []
        for index in range(len(self.base_dataset)):
            sample = (self.base_dataset[index])
            image_name = str(sample.get("img_name", "", ))
            question = str(sample["question"])
            raw_modality = (self.resolver.resolve(image_name, question, ))
            modality = (canonical_client_modality(raw_modality))
            self.modalities.append(modality)
            self.image_names.append(image_name)
    def __len__(self):
        return len(self.base_dataset)
    def __getitem__(self, index, ):
        sample = dict(self.base_dataset[index])
        sample["dataset_index"] = int(index)
        sample["modality"] = (self.modalities[index])
        if "img_name" not in sample:
            sample["img_name"] = (self.image_names[index])
        return sample

class DatasetSubset(Dataset):
    def __init__(self, parent_dataset, indices, ):
        self.parent_dataset = (parent_dataset)
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index, ):
        return (self.parent_dataset[self.indices[index]])

def collate_fn(batch, ):
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "question": [sample["question"] for sample in batch],
        "label": torch.stack([sample["label"] for sample in batch]).long(),
        "modality": [sample.get("modality", "Other", ) for sample in batch], }

def build_modality_split(split, ):
    base_dataset = (SlakeDataset(slake_root=SLAKE_ROOT,
        split=split,
        english_only=True,
        closed_only=True, ))
    raw_rows = (load_raw_slake_metadata(SLAKE_ROOT, split, ))
    dataset = (ModalityAnnotatedDataset(base_dataset=base_dataset,
        raw_rows=raw_rows, ))
    client_indices = {
        client: []
        for client in CLIENT_ORDER}
    for index, modality in enumerate(dataset.modalities):
        client_indices[modality].append(index)
    print("\n" + "=" * 75)
    print(f"{split.upper()} CLIENT PARTITION")
    print("=" * 75)
    for client in CLIENT_ORDER:
        count = len(client_indices[client])
        print(f"{client:<8}: "
        f"{count}")
        expected = (EXPECTED_COUNTS.get(split, {}, ).get(client, None, ))
        if (expected is not None and count != expected):
            print(f"WARNING: expected "
            f"{expected}")
    print(f"{'TOTAL':<8}: "
    f"{len(dataset)}")
    return (dataset, client_indices,)

def keep_patch_tokens_only(z, ):
    if z.ndim != 3:
        raise RuntimeError(f"Expected [B,N,D], got "
        f"{tuple(z.shape)}")
    if z.size(1) == 196:
        return z
    if z.size(1) == 197:
        return z[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 "
    f"tokens, got {z.size(1)}")

class BottleNetPPEncoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=VISUAL_DIM,
            out_channels=BOTTLENECK_CHANNELS,
            kernel_size=BOTTLENECK_KERNEL_SIZE,
            stride=BOTTLENECK_STRIDE,
            padding=0,
            bias=False, )
        self.bn = nn.BatchNorm2d(BOTTLENECK_CHANNELS)
        self.activation = (nn.Sigmoid())
    def forward(self, x, ):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class BottleNetPPDecoder(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.deconv = (nn.ConvTranspose2d(in_channels=BOTTLENECK_CHANNELS,
            out_channels=VISUAL_DIM,
            kernel_size=BOTTLENECK_KERNEL_SIZE,
            stride=BOTTLENECK_STRIDE,
            padding=0,
            bias=False, ))
        self.bn = nn.BatchNorm2d(VISUAL_DIM)
        self.activation = (nn.ReLU(inplace=False))
    def forward(self, x, ):
        x = self.deconv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class BottleNetPPSplitFedModel(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224",
            pretrained=True, ))
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased", ))
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False
        self.bottleneck_encoder = (BottleNetPPEncoder())
        self.bottleneck_decoder = (BottleNetPPDecoder())
        self.vqa_model = (ServerVQAModel(visual_dim=VISUAL_DIM,
            question_dim=QUESTION_DIM,
            hidden_dim=SERVER_HIDDEN_DIM,
            num_classes=NUM_CLASSES, ))
    def forward(self, images, questions, ):
        device = (images.device)
        self.vision_encoder.eval()
        self.question_encoder.eval()
        with torch.no_grad():
            z_full = (self.vision_encoder(images))
            z_full = (keep_patch_tokens_only(z_full))
            question_embedding = (self.question_encoder(questions, device, ))
        batch_size = (z_full.size(0))
        feature_map = (
            z_full.reshape(batch_size, GRID_SIZE, GRID_SIZE, VISUAL_DIM, ).permute(0, 3, 1, 2, ).contiguous())
        transmitted_activation = (self.bottleneck_encoder(feature_map))
        # ====================================================
        # SPLIT POINT
        #
        # transmitted_activation is:
        #
        # [B,8,7,7]
        #
        # In a real deployment, this tensor and q are sent to
        # the server.
        reconstructed_map = (self.bottleneck_decoder(transmitted_activation))
        z_reconstructed = (
            reconstructed_map.permute(0, 2, 3, 1, ).contiguous().reshape(batch_size, NUM_PATCH_TOKENS, VISUAL_DIM, ))
        logits = (self.vqa_model(z_reconstructed, question_embedding, ))
        return (logits, transmitted_activation,)
def get_trainable_state(model, ):
    state = {}
    for name, tensor in (model.state_dict().items()):
        if (name.startswith("bottleneck_encoder.") or name.startswith("bottleneck_decoder.") or name.startswith(
            "vqa_model.")):
            state[name] = (tensor.detach().cpu().clone())
    return state
def load_trainable_state(model, trainable_state, ):
    current_state = (model.state_dict())
    for name, tensor in (trainable_state.items()):
        current_state[name] = tensor.to(current_state[name].device)
    model.load_state_dict(current_state, strict=True, )

def weighted_fedavg(local_states, client_sizes, ):
    total_samples = float(sum(client_sizes))
    if total_samples <= 0:
        raise RuntimeError("FedAvg received zero samples.")
    averaged = {}
    for key in (local_states[0].keys()):
        reference = (local_states[0][key])
        if not torch.is_floating_point(reference):
            averaged[key] = reference.clone()
            continue
        value = torch.zeros_like(reference)
        for state, count in zip(local_states, client_sizes, ):
            weight = (float(count) / total_samples)
            value += (state[key] * weight)
        averaged[key] = value
    return averaged

def build_client_loaders(dataset, client_indices, shuffle, seed, ):
    loaders = {}
    for client_number, client in enumerate(CLIENT_ORDER):
        subset = (DatasetSubset(dataset, client_indices[client], ))
        generator = None
        if shuffle:
            generator = (make_generator(int(seed) + client_number * 10000))
        loaders[client] = (DataLoader(subset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            generator=generator, ))
    return loaders

def train_local_client(global_trainable_state, dataloader, device, client_seed, ):
    set_seed(client_seed)
    local_model = (BottleNetPPSplitFedModel().to(device))
    load_trainable_state(local_model, global_trainable_state, )
    trainable_parameters = [
        parameter
        for parameter in local_model.parameters()
        if parameter.requires_grad]
    criterion = (nn.CrossEntropyLoss())
    optimizer = (torch.optim.AdamW(trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, ))
    local_model.train()
    # Frozen feature encoders stay eval.
    local_model.vision_encoder.eval()
    local_model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for local_epoch in range(LOCAL_EPOCHS):
        for batch in dataloader:
            images = (batch["image"].to(device, non_blocking=True, ))
            labels = (batch["label"].to(device, non_blocking=True, ))
            questions = (batch["question"])
            (logits, _,) = local_model(images, questions, )
            loss = (criterion(logits, labels, ))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = int(labels.size(0))
            total_loss += (float(loss.item()) * batch_size)
            predictions = (logits.argmax(dim=1))
            total_correct += int((predictions == labels).sum().item())
            total_samples += (batch_size)
    local_state = (get_trainable_state(local_model))
    metrics = {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ), }
    del local_model
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (local_state, metrics,)

@torch.no_grad()
def evaluate_loader(model, dataloader, device, ):
    model.eval()
    criterion = (nn.CrossEntropyLoss())
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = (batch["image"].to(device, non_blocking=True, ))
        labels = (batch["label"].to(device, non_blocking=True, ))
        questions = (batch["question"])
        (logits, _,) = model(images, questions, )
        loss = (criterion(logits, labels, ))
        predictions = (logits.argmax(dim=1))
        batch_size = int(labels.size(0))
        total_loss += (float(loss.item()) * batch_size)
        total_correct += int((predictions == labels).sum().item())
        total_samples += (batch_size)
    return {
        "loss": total_loss / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "num_samples": int(total_samples),
        "num_correct": int(total_correct), }

@torch.no_grad()
def evaluate_partitioned(model, dataset, client_indices, device, ):
    loaders = (build_client_loaders(dataset=dataset,
        client_indices=client_indices,
        shuffle=False,
        seed=0, ))
    per_client = {}
    total_loss_sum = 0.0
    total_correct = 0
    total_samples = 0
    for client in CLIENT_ORDER:
        metrics = (evaluate_loader(model=model,
            dataloader=loaders[client],
            device=device, ))
        per_client[client] = metrics
        n = int(metrics["num_samples"])
        total_loss_sum += (metrics["loss"] * n)
        total_correct += int(metrics["num_correct"])
        total_samples += n
    return {
        "loss": total_loss_sum / max(total_samples, 1, ),
        "accuracy": total_correct / max(total_samples, 1, ),
        "per_client": per_client, }

def run_one_seed(seed, train_dataset, train_indices, val_dataset, val_indices, test_dataset, test_indices, device, ):
    print("\n\n" + "#" * 95)
    print(f"SLAKE BOTTLENET++ SPLITFED "
    f"| SEED {seed}")
    print("#" * 95)
    set_seed(seed)
    global_model = (BottleNetPPSplitFedModel().to(device))
    global_trainable_state = (get_trainable_state(global_model))
    train_loaders = (build_client_loaders(dataset=train_dataset,
        client_indices=train_indices,
        shuffle=True,
        seed=seed, ))
    client_train_sizes = {
        client: len(train_indices[client])
        for client in CLIENT_ORDER}

    checkpoint_path = (OUTPUT_DIR / ("bottlenetpp_splitfed_slake_"
                                     f"seed{seed}_best.pth"))
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_round = -1
    history = []

    for round_index in range(1, NUM_ROUNDS + 1, ):
        print("\n" + "=" * 85)
        print(f"SEED {seed} | "
        f"ROUND "
        f"{round_index}/"
        f"{NUM_ROUNDS}")
        print("=" * 85)
        local_states = []
        local_sizes = []
        local_metrics = {}

        for client_number, client in enumerate(CLIENT_ORDER):
            print(f"\nTraining client: "
            f"{client}")
            client_seed = (int(seed) + round_index * 100 + client_number)
            (local_state, metrics,) = (train_local_client(global_trainable_state=global_trainable_state,
                dataloader=train_loaders[client],
                device=device,
                client_seed=client_seed, ))
            local_states.append(local_state)
            local_sizes.append(client_train_sizes[client])
            local_metrics[client] = metrics
            print(f"  Samples        : "
            f"{client_train_sizes[client]}")
            print(f"  Local loss     : "
            f"{metrics['loss']:.4f}")
            print(f"  Local accuracy : "
            f"{metrics['accuracy']:.4f}")
        global_trainable_state = (weighted_fedavg(local_states=local_states,
            client_sizes=local_sizes, ))
        load_trainable_state(global_model, global_trainable_state, )

        val_metrics = (evaluate_partitioned(model=global_model,
            dataset=val_dataset,
            client_indices=val_indices,
            device=device, ))
        print("\nGlobal validation")
        print(f"  Loss     : "
        f"{val_metrics['loss']:.4f}")
        print(f"  Accuracy : "
        f"{val_metrics['accuracy']:.4f}")
        for client in CLIENT_ORDER:
            print(f"  {client:<8}: "
            f"{val_metrics['per_client'][client]['accuracy']:.4f}")
        history.append({
            "round": int(round_index),
            "validation_loss": float(val_metrics["loss"]),
            "validation_accuracy": float(val_metrics["accuracy"]),
            "local_training": local_metrics, })

        improved = (val_metrics["accuracy"] > best_val_accuracy + 1e-12)
        tied_better_loss = (abs(val_metrics["accuracy"] - best_val_accuracy) <= 1e-12
                            and
                            val_metrics["loss"] < best_val_loss)
        if (improved or tied_better_loss):
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_round = int(round_index)
            torch.save({
                "dataset": "SLAKE",
                "method": ("BottleNet++-style "
                           "SplitFed"),
                "seed": int(seed),
                "best_round": int(best_round),
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_loss": float(best_val_loss),
                "trainable_global_state": global_trainable_state,
                "configuration": {
                    "num_rounds": NUM_ROUNDS,
                    "local_epochs": LOCAL_EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "hidden_dim": SERVER_HIDDEN_DIM,
                    "bottleneck_channels": BOTTLENECK_CHANNELS,
                    "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
                    "visual_kib": VISUAL_KIB_PER_SAMPLE,
                    "total_kib": TOTAL_KIB_PER_SAMPLE, }, },
                checkpoint_path, )
            print(f"\n>>> New best global "
            f"round: {best_round}")
        del local_states
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", )
    best_state = (checkpoint["trainable_global_state"])
    load_trainable_state(global_model, best_state, )

    final_val = (evaluate_partitioned(model=global_model,
        dataset=val_dataset,
        client_indices=val_indices,
        device=device, ))

    final_test = (evaluate_partitioned(model=global_model,
        dataset=test_dataset,
        client_indices=test_indices,
        device=device, ))
    result = {
        "seed": int(seed),
        "best_round": int(best_round),
        "validation_accuracy": float(final_val["accuracy"]),
        "validation_loss": float(final_val["loss"]),
        "test_accuracy": float(final_test["accuracy"]),
        "test_loss": float(final_test["loss"]),
        "MRI_test_accuracy": float(final_test["per_client"]["MRI"]["accuracy"]),
        "X-Ray_test_accuracy": float(final_test["per_client"]["X-Ray"]["accuracy"]),
        "Other_test_accuracy": float(final_test["per_client"]["Other"]["accuracy"]),
        "visual_kib_per_sample": float(VISUAL_KIB_PER_SAMPLE),
        "total_kib_per_sample": float(TOTAL_KIB_PER_SAMPLE),
        "visual_reduction_percent": float(VISUAL_REDUCTION_PERCENT),
        "checkpoint": str(checkpoint_path),
        "history": history, }
    print("\n" + "=" * 90)
    print(f"FINAL SEED {seed}")
    print("=" * 90)
    print(f"Best round           : "
    f"{best_round}")
    print(f"Validation Accuracy  : "
    f"{result['validation_accuracy']:.4f}")
    print(f"Test Accuracy        : "
    f"{result['test_accuracy']:.4f}")
    print(f"MRI Test Acc.        : "
    f"{result['MRI_test_accuracy']:.4f}")
    print(f"X-Ray Test Acc.      : "
    f"{result['X-Ray_test_accuracy']:.4f}")
    print(f"Other Test Acc.      : "
    f"{result['Other_test_accuracy']:.4f}")
    print(f"Visual KiB/sample    : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample     : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    del global_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def mean_std(values):
    values = np.asarray(values, dtype=np.float64, )
    mean = float(np.mean(values))
    if len(values) > 1:
        std = float(np.std(values, ddof=1, ))
    else:
        std = 0.0
    return (mean, std,)

def build_summary(all_results, ):
    metric_names = [
        "validation_accuracy",
        "test_accuracy",
        "MRI_test_accuracy",
        "X-Ray_test_accuracy",
        "Other_test_accuracy", ]
    summary = {
        "experiment": ("SLAKE BottleNet++-style "
                       "SplitFed 10 seeds"),
        "seeds": RUN_SEEDS,
        "num_seeds": len(RUN_SEEDS),
        "communication": {
            "compressed_shape": [BOTTLENECK_CHANNELS, BOTTLENECK_HEIGHT, BOTTLENECK_WIDTH, ],
            "compressed_values": BOTTLENECK_VALUES,
            "visual_kib_per_sample": VISUAL_KIB_PER_SAMPLE,
            "question_kib_per_sample": QUESTION_KIB_PER_SAMPLE,
            "total_kib_per_sample": TOTAL_KIB_PER_SAMPLE,
            "visual_reduction_percent": VISUAL_REDUCTION_PERCENT, },
        "training": {
            "rounds": NUM_ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, }, }
    for metric in metric_names:
        values = [
            result[metric]
            for result in all_results]
        mean_value, std_value = (mean_std(values))
        summary[metric] = {
            "mean": mean_value,
            "std": std_value,
            "values": values, }
    best_rounds = [
        result["best_round"]
        for result in all_results]
    best_round_mean, best_round_std = (mean_std(best_rounds))
    summary["best_round"] = {
        "mean": best_round_mean,
        "std": best_round_std,
        "values": best_rounds, }
    return summary

def save_summary_csv(all_results, summary, ):
    fields = [
        "seed",
        "best_round",
        "validation_accuracy",
        "test_accuracy",
        "MRI_test_accuracy",
        "X-Ray_test_accuracy",
        "Other_test_accuracy",
        "visual_KiB",
        "total_KiB",
        "checkpoint", ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8", ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, )
        writer.writeheader()
        for result in all_results:
            writer.writerow({
                "seed": result["seed"],
                "best_round": result["best_round"],
                "validation_accuracy": result["validation_accuracy"],
                "test_accuracy": result["test_accuracy"],
                "MRI_test_accuracy": result["MRI_test_accuracy"],
                "X-Ray_test_accuracy": result["X-Ray_test_accuracy"],
                "Other_test_accuracy": result["Other_test_accuracy"],
                "visual_KiB": VISUAL_KIB_PER_SAMPLE,
                "total_KiB": TOTAL_KIB_PER_SAMPLE,
                "checkpoint": result["checkpoint"], })
        writer.writerow({})
        writer.writerow({
            "seed": "MEAN",
            "validation_accuracy": summary["validation_accuracy"]["mean"],
            "test_accuracy": summary["test_accuracy"]["mean"],
            "MRI_test_accuracy": summary["MRI_test_accuracy"]["mean"],
            "X-Ray_test_accuracy": summary["X-Ray_test_accuracy"]["mean"],
            "Other_test_accuracy": summary["Other_test_accuracy"]["mean"],
            "visual_KiB": VISUAL_KIB_PER_SAMPLE,
            "total_KiB": TOTAL_KIB_PER_SAMPLE, })
        writer.writerow({
            "seed": "STD",
            "validation_accuracy": summary["validation_accuracy"]["std"],
            "test_accuracy": summary["test_accuracy"]["std"],
            "MRI_test_accuracy": summary["MRI_test_accuracy"]["std"],
            "X-Ray_test_accuracy": summary["X-Ray_test_accuracy"]["std"],
            "Other_test_accuracy": summary["Other_test_accuracy"]["std"], })

def main():
    print("\n" + "=" * 105)
    print("SLAKE BOTTLENET++-STYLE "
          "SPLITFED | 10 SEEDS")
    print("=" * 105)
    print(f"Clients              : "
    f"{CLIENT_ORDER}")
    print(f"Global rounds        : "
    f"{NUM_ROUNDS}")
    print(f"Local epochs         : "
    f"{LOCAL_EPOCHS}")
    print(f"Batch size           : "
    f"{BATCH_SIZE}")
    print(f"Learning rate        : "
    f"{LEARNING_RATE}")
    print(f"Weight decay         : "
    f"{WEIGHT_DECAY}")
    print(f"Hidden dim           : "
    f"{SERVER_HIDDEN_DIM}")
    print(f"Compressed shape     : "
    f"{BOTTLENECK_CHANNELS}"
    f"x{BOTTLENECK_HEIGHT}"
    f"x{BOTTLENECK_WIDTH}")
    print(f"Visual KiB/sample    : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample     : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction     : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("=" * 105)
    # ========================================================
    # DEVICE
    # ========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )

    (train_dataset, train_indices,) = (build_modality_split("train"))
    (val_dataset, val_indices,) = (build_modality_split("validate"))
    (test_dataset, test_indices,) = (build_modality_split("test"))
    partition_output = {
        "train": {
            client: len(train_indices[client])
            for client in CLIENT_ORDER},
        "validation": {
            client: len(val_indices[client])
            for client in CLIENT_ORDER},
        "test": {
            client: len(test_indices[client])
            for client in CLIENT_ORDER}, }
    with open(PARTITION_JSON, "w", encoding="utf-8", ) as f:
        json.dump(partition_output, f, indent=2, )

    all_results = []
    for run_number, seed in enumerate(RUN_SEEDS, start=1, ):
        print("\n\n" + "=" * 105)
        print(f"RUN "
        f"{run_number}/"
        f"{len(RUN_SEEDS)} "
        f"| SEED {seed}")
        print("=" * 105)
        result = (run_one_seed(seed=seed,
            train_dataset=train_dataset,
            train_indices=train_indices,
            val_dataset=val_dataset,
            val_indices=val_indices,
            test_dataset=test_dataset,
            test_indices=test_indices,
            device=device, ))
        all_results.append(result)
        with open(ALL_RUNS_JSON, "w", encoding="utf-8", ) as f:
            json.dump({
                "completed_runs": len(all_results),
                "runs": all_results,
            }, f, indent=2, )

    summary = (build_summary(all_results))
    with open(SUMMARY_JSON, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    save_summary_csv(all_results, summary, )

    print("\n\n" + "=" * 105)
    print("FINAL SLAKE BOTTLENET++ "
          "SPLITFED RESULTS")
    print("=" * 105)
    print("\nValidation Accuracy:")
    print(f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("\nTest Accuracy:")
    print(f"{100.0 * summary['test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("\nClient Test Accuracy:")
    print(f"MRI   : "
    f"{100.0 * summary['MRI_test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['MRI_test_accuracy']['std']:.2f}%")
    print(f"X-Ray : "
    f"{100.0 * summary['X-Ray_test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['X-Ray_test_accuracy']['std']:.2f}%")
    print(f"Other : "
    f"{100.0 * summary['Other_test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['Other_test_accuracy']['std']:.2f}%")
    print("\nCommunication:")
    print(f"Visual KiB/sample : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f}")
    print(f"Total KiB/sample  : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f}")
    print(f"Visual reduction  : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\n" + "=" * 75)
    print("PAPER-READY RESULT")
    print("=" * 75)
    print("BottleNet++ SplitFed Val Acc.  : "
    f"{100.0 * summary['validation_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['validation_accuracy']['std']:.2f}%")
    print("BottleNet++ SplitFed Test Acc. : "
    f"{100.0 * summary['test_accuracy']['mean']:.2f} "
    f"+/- "
    f"{100.0 * summary['test_accuracy']['std']:.2f}%")
    print("Visual communication           : "
    f"{VISUAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Total communication            : "
    f"{TOTAL_KIB_PER_SAMPLE:.5f} KiB/sample")
    print("Visual reduction               : "
    f"{VISUAL_REDUCTION_PERCENT:.2f}%")
    print("\nSaved:")
    print(ALL_RUNS_JSON)
    print(SUMMARY_JSON)
    print(SUMMARY_CSV)
    print(PARTITION_JSON)
    print("=" * 105 + "\n")
if __name__ == "__main__":
    main()
