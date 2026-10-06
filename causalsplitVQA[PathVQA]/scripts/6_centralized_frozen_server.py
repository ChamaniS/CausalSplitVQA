# ============================================================
# 6_centralized_frozen_server.py
#
# CausalSplit-VQA - PathVQA
# CENTRALIZED END-TO-END PIPELINE
#
# Version 1:
#   - NO SplitFed
#   - NO server-side training
#   - Encoders frozen
#   - Grounder frozen
#   - MCSR learner frozen
#   - Server VQA frozen
#
# Purpose:
#   Evaluate whether the already-trained latent MCSR representation
#   can be consumed directly by the frozen server-side VQA model.
#
# Pipeline:
#
#   Image x
#      |
#      v
#   Frozen ViT --------------------> Z_full [B,196,384]
#
#   Question q
#      |
#      v
#   Frozen DistilBERT -------------> q_emb [B,768]
#
#   Z_full + q_emb
#      |
#      v
#   Frozen latent MCSR ------------> Z_min [B,K,384]
#
#   Z_min + q_emb
#      |
#      v
#   FROZEN server VQA -------------> answer logits
#
# IMPORTANT:
#   Stage-2 grounding and Stage-3 counterfactual signals were used
#   to TRAIN the MCSR learner. They are not required at inference
#   because the learned latent MCSR forward pass uses Z_full and q.
#
# This script compares:
#   A) Frozen server VQA on full Z
#   B) Frozen server VQA on Z_min
#   C) Stage-4 trained minimal VQA head on Z_min
#
# C is included only as a reference. The main experiment in this
# file is B: ZERO-SHOT/FROZEN server reasoning from Z_min.
# ============================================================
import sys
import json
import math
import random
import importlib.util
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation.py",
                            SCRIPT_DIR / "4_train_minimal_representation_pathvqa.py", ]
STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]

MCSR_CHECKPOINT_CANDIDATES = [
    PROJECT_ROOT / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break
if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]
OUTPUT_DIR = (PROJECT_ROOT / "step6_centralized_frozen_server_pathvqa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
SUMMARY_PATH = (OUTPUT_DIR / "centralized_frozen_server_results_pathvqa.json")
PER_SAMPLE_PATH = (OUTPUT_DIR / "centralized_frozen_server_per_sample_pathvqa.json")

SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0
EVALUATE_SPLITS = ["validation", "test", ]
EPS = 1e-8

def load_python_module(module_name, file_path, ):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_torch_load(path, device, ):
    return torch.load(str(path), map_location=device, )

def build_loader(s4, split, ):
    # PathVQA is stored as a Hugging Face DatasetDict on disk.
    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))
    if split not in dataset_dict:
        raise ValueError(f"Split '{split}' not found in PathVQA. "
        f"Available splits: {list(dataset_dict.keys())}")
    base = s4.PathVQADataset(dataset_dict=dataset_dict,
        split=split,
        transform=s4.IMAGE_TRANSFORM, )
    dataset = s4.IndexedDataset(base)
    loader = DataLoader(dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn,
        pin_memory=torch.cuda.is_available(), )
    return (dataset, loader,)

def kl_per_sample(teacher_logits, student_logits, ):
    return F.kl_div(F.log_softmax(student_logits, dim=-1, ), F.softmax(teacher_logits, dim=-1, ),
        reduction="none", ).sum(dim=-1)

@torch.no_grad()
def evaluate_split(split_name, loader, feature_model, mcsr, frozen_server, trained_minimal_head, num_latents,
        visual_dim, device, ):
    feature_model.eval()
    mcsr.eval()
    frozen_server.eval()
    trained_minimal_head.eval()
    n_total = 0
    full_server_correct = 0
    frozen_zmin_correct = 0
    trained_zmin_correct = 0
    frozen_zmin_agree_full = 0
    trained_zmin_agree_full = 0
    frozen_kl_sum = 0.0
    trained_kl_sum = 0.0
    full_true_prob_sum = 0.0
    frozen_zmin_true_prob_sum = 0.0
    trained_zmin_true_prob_sum = 0.0
    frozen_full_class_abs_change_sum = 0.0
    trained_full_class_abs_change_sum = 0.0
    per_sample = []
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        questions = batch["question"]
        image_names = batch["image_id"]
        dataset_indices = batch["dataset_index"]
        # ----------------------------------------------------
        # Stage 1:
        # Frozen image/question encoders.
        #
        # extract() also computes grounding internally because
        # this class comes from Stage 4, but only Z_full and q
        # are needed for the deployed MCSR inference path.
        # ----------------------------------------------------
        (z_full, q, grounding,) = feature_model.extract(images, questions, )
        # ----------------------------------------------------
        # Stage 4:
        # Frozen learned latent MCSR.
        # ----------------------------------------------------
        (z_min, latent_attention,) = mcsr(z_full, q, )
        expected_shape = (z_full.size(0), num_latents, visual_dim,)
        if tuple(z_min.shape) != expected_shape:
            raise RuntimeError(f"Z_min shape mismatch. "
            f"Expected {expected_shape}, "
            f"got {tuple(z_min.shape)}")
        # ----------------------------------------------------
        # Reference:
        # Frozen server on complete representation.
        # ----------------------------------------------------
        full_logits = frozen_server(z_full, q, )
        # ----------------------------------------------------
        # MAIN EXPERIMENT:
        # SAME frozen server directly on Z_min.
        # The QuestionConditionedProxy pools over token count,
        # so it can consume K latent tokens because the feature
        # dimension is still 384.
        # ----------------------------------------------------
        frozen_zmin_logits = frozen_server(z_min, q, )
        # ----------------------------------------------------
        # Reference only:
        # Stage-4 minimal head trained jointly with MCSR.
        # ----------------------------------------------------
        trained_zmin_logits = trained_minimal_head(z_min, q, )

        full_probs = F.softmax(full_logits, dim=-1, )
        frozen_zmin_probs = F.softmax(frozen_zmin_logits, dim=-1, )
        trained_zmin_probs = F.softmax(trained_zmin_logits, dim=-1, )
        full_pred = full_logits.argmax(dim=-1)
        frozen_zmin_pred = frozen_zmin_logits.argmax(dim=-1)
        trained_zmin_pred = trained_zmin_logits.argmax(dim=-1)
        batch_size = labels.size(0)
        rows = torch.arange(batch_size, device=device, )
        frozen_kl = kl_per_sample(full_logits, frozen_zmin_logits, )
        trained_kl = kl_per_sample(full_logits, trained_zmin_logits, )
        full_true_prob = full_probs[rows, labels,]
        frozen_zmin_true_prob = frozen_zmin_probs[rows, labels,]
        trained_zmin_true_prob = trained_zmin_probs[rows, labels,]
        full_pred_class_prob = full_probs[rows, full_pred,]
        frozen_same_class_prob = frozen_zmin_probs[rows, full_pred,]
        trained_same_class_prob = trained_zmin_probs[rows, full_pred,]
        n_total += batch_size
        full_server_correct += int((full_pred == labels).sum().item())
        frozen_zmin_correct += int((frozen_zmin_pred == labels).sum().item())
        trained_zmin_correct += int((trained_zmin_pred == labels).sum().item())
        frozen_zmin_agree_full += int((frozen_zmin_pred == full_pred).sum().item())
        trained_zmin_agree_full += int((trained_zmin_pred == full_pred).sum().item())
        frozen_kl_sum += float(frozen_kl.sum().item())
        trained_kl_sum += float(trained_kl.sum().item())
        full_true_prob_sum += float(full_true_prob.sum().item())
        frozen_zmin_true_prob_sum += float(frozen_zmin_true_prob.sum().item())
        trained_zmin_true_prob_sum += float(trained_zmin_true_prob.sum().item())
        frozen_full_class_abs_change_sum += float(torch.abs(full_pred_class_prob - frozen_same_class_prob).sum().item())
        trained_full_class_abs_change_sum += float(
            torch.abs(full_pred_class_prob - trained_same_class_prob).sum().item())
        for b in range(batch_size):
            per_sample.append({"split": split_name,
                "dataset_index": int(dataset_indices[b]),
                "image_id": str(image_names[b]),
                "img_name": str(image_names[b]),
                "question": str(questions[b]),
                "true_label": int(labels[b].item()),
                "num_latents": int(num_latents),
                "full_server_prediction": int(full_pred[b].item()),
                "frozen_server_zmin_prediction": int(frozen_zmin_pred[b].item()),
                "trained_minimal_head_prediction": int(trained_zmin_pred[b].item()),
                "frozen_server_zmin_agrees_full": bool(frozen_zmin_pred[b].item() == full_pred[b].item()),
                "trained_minimal_head_agrees_full": bool(trained_zmin_pred[b].item() == full_pred[b].item()),
                "frozen_server_zmin_kl": float(frozen_kl[b].item()),
                "trained_minimal_head_kl": float(trained_kl[b].item()), })
        if ((batch_idx + 1) % 25 == 0):
            print(f"  {split_name}: evaluated "
            f"{min(n_total, len(loader.dataset))}"
            f"/{len(loader.dataset)}")
    full_accuracy = (full_server_correct / n_total)
    frozen_zmin_accuracy = (frozen_zmin_correct / n_total)
    trained_zmin_accuracy = (trained_zmin_correct / n_total)
    result = {"split": split_name,
        "num_samples": int(n_total),
        "num_latents": int(num_latents),
        "full_server": {"accuracy": float(full_accuracy),
            "true_class_probability": float(full_true_prob_sum / n_total), },
        "frozen_server_on_zmin": {"accuracy": float(frozen_zmin_accuracy),
            "accuracy_change_vs_full": float(frozen_zmin_accuracy - full_accuracy),
            "accuracy_retention": float(frozen_zmin_accuracy / full_accuracy if full_accuracy > 0 else 0.0),
            "prediction_agreement_with_full": float(frozen_zmin_agree_full / n_total),
            "kl_full_to_zmin": float(frozen_kl_sum / n_total),
            "true_class_probability": float(frozen_zmin_true_prob_sum / n_total),
            "mean_abs_full_class_probability_change": float(frozen_full_class_abs_change_sum / n_total), },
        "trained_stage4_head_on_zmin_reference": {"accuracy": float(trained_zmin_accuracy),
            "accuracy_change_vs_full": float(trained_zmin_accuracy - full_accuracy),
            "accuracy_retention": float(trained_zmin_accuracy / full_accuracy if full_accuracy > 0 else 0.0),
            "prediction_agreement_with_full": float(trained_zmin_agree_full / n_total),
            "kl_full_to_zmin": float(trained_kl_sum / n_total),
            "true_class_probability": float(trained_zmin_true_prob_sum / n_total),
            "mean_abs_full_class_probability_change": float(trained_full_class_abs_change_sum / n_total), }, }
    return (result, per_sample,)

def main():
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA - PATHVQA CENTRALIZED FULL PIPELINE")
    print("VERSION 1: FROZEN SERVER VQA / NO SPLITFED")
    print("=" * 110)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nProject root:", PROJECT_ROOT, )
    print("Latent Stage-4 script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError(
            "\nCould not find the latent MCSR training script.\n" + "\n".join(str(p) for p in STAGE4_SCRIPT_CANDIDATES))
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError("\nCould not find latent MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")

    s4 = load_python_module("causalsplit_stage4_latent", STAGE4_SCRIPT, )
    print("PathVQA root:", s4.PATHVQA_ROOT, )

    checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if not isinstance(checkpoint, dict, ):
        raise RuntimeError("Unexpected MCSR checkpoint format.")
    if checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("\nCheckpoint is not the NEW latent-MCSR model.\n"
                           "Do not use the old token-selector checkpoint.")
    num_latents = int(checkpoint["num_latents"])
    config = checkpoint.get("model_config", {}, )
    visual_dim_ckpt = int(config.get("visual_dim", 384, ))
    question_dim_ckpt = int(config.get("question_dim", 768, ))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4, ), ))
    dropout = float(config.get("dropout", getattr(s4, "DROPOUT", 0.10, ), ))
    print("\nSelected latent budget K:", num_latents, )

    print("\nLoading frozen local encoders + grounder...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: "
        f"{visual_dim} vs checkpoint {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: "
        f"{question_dim} vs checkpoint {question_dim_ckpt}")

    print("\nLoading frozen latent MCSR...")
    mcsr = (s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim,
        question_dim=question_dim,
        num_latents=num_latents,
        num_heads=num_heads,
        dropout=dropout, ).to(device))
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    print("\nLoading FROZEN server VQA...")
    frozen_server = (s4.QuestionConditionedProxy(visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=256,
        num_classes=s4.NUM_CLASSES, ).to(device))
    s4.load_proxy_checkpoint(frozen_server, s4.PROXY_CHECKPOINT, device, )
    frozen_server.eval()
    for p in frozen_server.parameters():
        p.requires_grad = False

    print("\nLoading Stage-4 trained minimal VQA head "
          "(reference only)...")
    trained_minimal_head = (s4.MinimalRepresentationVQAHead(visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=256,
        num_classes=s4.NUM_CLASSES,
        dropout=dropout, ).to(device))
    trained_minimal_head.load_state_dict(checkpoint["vqa_head_state_dict"], strict=True, )
    trained_minimal_head.eval()
    for p in trained_minimal_head.parameters():
        p.requires_grad = False

    trainable_parameters = sum(
        p.numel() for model in [feature_model, mcsr, frozen_server, trained_minimal_head, ] for p in model.parameters()
        if p.requires_grad)
    print("\nTrainable parameters in this experiment:", trainable_parameters, )
    if trainable_parameters != 0:
        raise RuntimeError("This frozen-server experiment should have 0 "
                           "trainable parameters.")

    all_results = {}
    all_per_sample = []
    for split_name in EVALUATE_SPLITS:
        print("\n" + "=" * 110)
        print(f"EVALUATING CENTRALIZED PIPELINE | "
        f"SPLIT = {split_name.upper()}")
        print("=" * 110)
        dataset, loader = build_loader(s4, split_name, )
        print("Samples:", len(dataset), )
        (result, per_sample,) = evaluate_split(split_name=split_name,
            loader=loader,
            feature_model=feature_model,
            mcsr=mcsr,
            frozen_server=frozen_server,
            trained_minimal_head=trained_minimal_head,
            num_latents=num_latents,
            visual_dim=visual_dim,
            device=device, )
        all_results[split_name] = result
        all_per_sample.extend(per_sample)
        full_acc = result["full_server"]["accuracy"]
        frozen_acc = result["frozen_server_on_zmin"]["accuracy"]
        trained_acc = result["trained_stage4_head_on_zmin_reference"]["accuracy"]
        print("\nResults:")
        print(f"  Full-Z frozen server accuracy      : "
        f"{full_acc:.4f}")
        print(f"  Z_min -> FROZEN server accuracy    : "
        f"{frozen_acc:.4f}")
        print(f"  Frozen-server accuracy retention   : "
        f"{100.0 * result['frozen_server_on_zmin']['accuracy_retention']:.2f}%")
        print(f"  Frozen-server agreement with Full  : "
        f"{result['frozen_server_on_zmin']['prediction_agreement_with_full']:.4f}")
        print(f"  KL Full -> frozen-server Z_min     : "
        f"{result['frozen_server_on_zmin']['kl_full_to_zmin']:.6f}")
        print(f"  Stage-4 trained Z_min head accuracy: "
        f"{trained_acc:.4f}")

    summary = {"experiment": "centralized_frozen_server",
        "dataset": "PathVQA",
        "task": "binary_yes_no",
        "splitfed": False,
        "server_training": False,
        "server_frozen": True,
        "mcsr_frozen": True,
        "num_latents": int(num_latents),
        "z_full_shape": ["B", int(s4.NUM_VISUAL_TOKENS), int(visual_dim), ],
        "z_min_shape": ["B", int(num_latents), int(visual_dim), ],
        "nominal_token_count_reduction_percentage": float(100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS)),
        "grounding_note": ("PathVQA grounding was trained with "
                           "proxy-attention pseudo-grounding. "
                           "Grounding and Stage-3 counterfactual signals "
                           "were used to train MCSR but are not required "
                           "during this frozen-server inference experiment."),
        "results": all_results, }
    with open(SUMMARY_PATH, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    with open(PER_SAMPLE_PATH, "w", encoding="utf-8", ) as f:
        json.dump(all_per_sample, f, indent=2, )

    print("\n" + "=" * 110)
    print("FINAL PATHVQA CENTRALIZED FROZEN-SERVER SUMMARY")
    print("=" * 110)
    print(f"\nZ_full : [B, {s4.NUM_VISUAL_TOKENS}, {visual_dim}]")
    print(f"Z_min  : [B, {num_latents}, {visual_dim}]")
    print(f"Nominal token-count reduction: "
    f"{summary['nominal_token_count_reduction_percentage']:.2f}%")

    validation_result = all_results["validation"]
    test_result = all_results["test"]
    print("\nVALIDATION RESULTS")
    print("-" * 110)
    print(f"Full-Z frozen server accuracy       : "
    f"{validation_result['full_server']['accuracy']:.4f}")
    print(f"Z_min -> FROZEN server accuracy     : "
    f"{validation_result['frozen_server_on_zmin']['accuracy']:.4f}")
    print(f"Frozen-server accuracy retention    : "
    f"{100.0 * validation_result['frozen_server_on_zmin']['accuracy_retention']:.2f}%")
    print(f"Frozen-server agreement with Full   : "
    f"{validation_result['frozen_server_on_zmin']['prediction_agreement_with_full']:.4f}")
    print(f"KL Full -> frozen-server Z_min      : "
    f"{validation_result['frozen_server_on_zmin']['kl_full_to_zmin']:.6f}")
    print(f"Stage-4 trained Z_min head accuracy : "
    f"{validation_result['trained_stage4_head_on_zmin_reference']['accuracy']:.4f}")
    print("\nTEST RESULTS")
    print("-" * 110)
    print(f"Full-Z frozen server accuracy       : "
    f"{test_result['full_server']['accuracy']:.4f}")
    print(f"Z_min -> FROZEN server accuracy     : "
    f"{test_result['frozen_server_on_zmin']['accuracy']:.4f}")
    print(f"Frozen-server accuracy retention    : "
    f"{100.0 * test_result['frozen_server_on_zmin']['accuracy_retention']:.2f}%")
    print(f"Frozen-server agreement with Full   : "
    f"{test_result['frozen_server_on_zmin']['prediction_agreement_with_full']:.4f}")
    print(f"KL Full -> frozen-server Z_min      : "
    f"{test_result['frozen_server_on_zmin']['kl_full_to_zmin']:.6f}")
    print(f"Stage-4 trained Z_min head accuracy : "
    f"{test_result['trained_stage4_head_on_zmin_reference']['accuracy']:.4f}")
    print("\nTABLE VALUES")
    print("-" * 110)
    print("Model configuration                              Validation    Test")
    print(f"Full Z -> frozen server                          "
    f"{validation_result['full_server']['accuracy']:.4f}        "
    f"{test_result['full_server']['accuracy']:.4f}")
    print(f"Z_min -> frozen original server                  "
    f"{validation_result['frozen_server_on_zmin']['accuracy']:.4f}        "
    f"{test_result['frozen_server_on_zmin']['accuracy']:.4f}")
    print(f"Z_min -> Stage-4 MCSR training head              "
    f"{validation_result['trained_stage4_head_on_zmin_reference']['accuracy']:.4f}        "
    f"{test_result['trained_stage4_head_on_zmin_reference']['accuracy']:.4f}")
    print("\nSummary saved:")
    print(SUMMARY_PATH)
    print("\nPer-sample results saved:")
    print(PER_SAMPLE_PATH)
    print("=" * 110 + "\n")

if __name__ == "__main__":
    main()
