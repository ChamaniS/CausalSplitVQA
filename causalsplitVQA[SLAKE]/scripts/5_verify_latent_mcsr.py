# ============================================================
# 5_verify_latent_mcsr.py
# CausalSplit-VQA
# Verification for the NEW latent MCSR representation
# ============================================================

import sys
import json
import csv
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

STEP5_CANDIDATES = [
    SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
]
STEP5_SCRIPT = next((p for p in STEP5_CANDIDATES if p.exists()), STEP5_CANDIDATES[0])

MCSR_CHECKPOINT = PROJECT_ROOT / "step4_minimal_representation" / "minimal_representation_best.pth"
OUTPUT_DIR = PROJECT_ROOT / "step5_latent_mcsr_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUTPUT_DIR / "latent_mcsr_controlled_removal_TEST_results.json"
PER_SAMPLE_PATH = OUTPUT_DIR / "latent_mcsr_controlled_removal_TEST_per_sample.json"
CSV_PATH = OUTPUT_DIR / "latent_mcsr_controlled_removal_TEST_summary.csv"

SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0
RANDOM_MATCHED_CONTROLS = 20
SOURCE_REMOVAL_BUDGETS = [1, 3, 5, 10, 20, 50, 100, 150, 196]
PRIMARY_SOURCE_REMOVAL_BUDGET = 10
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 12345
EPS = 1e-8


def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_attention(x):
    x = torch.clamp(x, min=0.0)
    return x / (x.sum(dim=-1, keepdim=True) + EPS)


def build_replacement_feature(z_full):
    # Fair matched intervention: same replacement for high/random/low.
    return z_full.mean(dim=1)


def replace_indices(z_full, indices, replacement):
    z_cf = z_full.clone()
    for b in range(z_full.size(0)):
        z_cf[b, indices[b], :] = replacement[b].unsqueeze(0)
    return z_cf


def random_matched_indices(batch_size, num_tokens, num_remove, generator, device):
    rows = []
    for _ in range(batch_size):
        rows.append(torch.randperm(num_tokens, generator=generator)[:num_remove])
    return torch.stack(rows, dim=0).to(device)


def sufficiency_kl_per_sample(full_logits, minimal_logits):
    return F.kl_div(
        F.log_softmax(minimal_logits, dim=-1),
        F.softmax(full_logits, dim=-1),
        reduction="none",
    ).sum(dim=-1)


def evaluate_source_removal_budget(
    proxy, z_full, q, labels, full_pred, full_true_class_prob,
    source_importance, num_remove, random_generator
):
    """
    Controlled necessity intervention.

    All three conditions remove exactly the same number of ORIGINAL
    ViT source tokens and use exactly the same replacement rule.

    Primary effect:
        Delta P_true = P(y_true | original) - P(y_true | intervention)
    """
    batch_size, num_tokens, _ = z_full.shape
    num_remove = max(1, min(int(num_remove), num_tokens))
    rows = torch.arange(batch_size, device=z_full.device)
    replacement = build_replacement_feature(z_full)

    # High-MCSR source evidence
    high_indices = torch.topk(
        source_importance, k=num_remove, dim=1, largest=True
    ).indices
    z_high_removed = replace_indices(z_full, high_indices, replacement)
    high_logits = proxy(z_high_removed, q)
    high_probs = F.softmax(high_logits, dim=-1)
    high_pred = high_logits.argmax(dim=-1)
    high_true_prob = high_probs[rows, labels]
    high_drop = full_true_class_prob - high_true_prob
    high_flip = (high_pred != full_pred).float()
    high_correct = (high_pred == labels).float()

    # Low-attention matched control
    low_indices = torch.topk(
        source_importance, k=num_remove, dim=1, largest=False
    ).indices
    z_low_removed = replace_indices(z_full, low_indices, replacement)
    low_logits = proxy(z_low_removed, q)
    low_probs = F.softmax(low_logits, dim=-1)
    low_pred = low_logits.argmax(dim=-1)
    low_true_prob = low_probs[rows, labels]
    low_drop = full_true_class_prob - low_true_prob
    low_flip = (low_pred != full_pred).float()
    low_correct = (low_pred == labels).float()

    # Random matched control, averaged over repeated draws
    random_drops, random_flips, random_corrects = [], [], []
    for _ in range(RANDOM_MATCHED_CONTROLS):
        rand_indices = random_matched_indices(
            batch_size, num_tokens, num_remove, random_generator, z_full.device
        )
        z_random_removed = replace_indices(z_full, rand_indices, replacement)
        random_logits = proxy(z_random_removed, q)
        random_probs = F.softmax(random_logits, dim=-1)
        random_pred = random_logits.argmax(dim=-1)
        random_true_prob = random_probs[rows, labels]

        random_drops.append(full_true_class_prob - random_true_prob)
        random_flips.append((random_pred != full_pred).float())
        random_corrects.append((random_pred == labels).float())

    random_drop = torch.stack(random_drops, dim=0).mean(dim=0)
    random_flip = torch.stack(random_flips, dim=0).mean(dim=0)
    random_correct = torch.stack(random_corrects, dim=0).mean(dim=0)

    return {
        "high_indices": high_indices,
        "low_indices": low_indices,
        "high_drop": high_drop,
        "random_drop": random_drop,
        "low_drop": low_drop,
        "high_flip": high_flip,
        "random_flip": random_flip,
        "low_flip": low_flip,
        "high_correct": high_correct,
        "random_correct": random_correct,
        "low_correct": low_correct,
    }


def wilcoxon_pvalue(x, y):
    """Two-sided paired Wilcoxon; returns None if SciPy is unavailable."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0:
        return None
    if np.allclose(x - y, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x, y, alternative="two-sided").pvalue)
    except Exception as exc:
        print("WARNING: Wilcoxon unavailable:", exc)
        return None


def paired_bootstrap_ci(x, y, seed):
    """95% bootstrap CI for mean paired margin x-y."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    diff = x - y
    if len(diff) == 0:
        return None, None, None

    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    n = len(diff)
    for i in range(BOOTSTRAP_REPEATS):
        idx = rng.integers(0, n, size=n)
        means[i] = diff[idx].mean()

    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main():
    print("\n" + "=" * 108)
    print("CAUSALSPLIT-VQA - LATENT MCSR VERIFICATION")
    print("SUFFICIENCY + MCSR SOURCE-EVIDENCE NECESSITY")
    print("=" * 108)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nStep-5 latent script:", STEP5_SCRIPT)
    print("MCSR checkpoint:", MCSR_CHECKPOINT)

    if not STEP5_SCRIPT.exists():
        raise FileNotFoundError("Could not find the LATENT MCSR Step-5 script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find latent MCSR checkpoint:\n{MCSR_CHECKPOINT}")

    s5 = load_python_module("causalsplit_latent_mcsr", STEP5_SCRIPT)
    checkpoint = torch.load(str(MCSR_CHECKPOINT), map_location=device)

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected checkpoint format.")
    if checkpoint.get("architecture", None) != "latent_mcsr":
        raise RuntimeError(
            "Saved checkpoint is not marked as latent_mcsr. "
            "Do not run this verification on the old token-selector model."
        )
    for key in ["learner_state_dict", "vqa_head_state_dict"]:
        if key not in checkpoint:
            raise RuntimeError(f"Checkpoint missing required key: {key}")

    num_latents = int(checkpoint["num_latents"])
    config = checkpoint.get("model_config", {})
    visual_dim_ckpt = int(config.get("visual_dim", 384))
    question_dim_ckpt = int(config.get("question_dim", 768))
    num_heads = int(config.get("num_heads", getattr(s5, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", getattr(s5, "DROPOUT", 0.10)))

    print("\nLoaded latent budget K:", num_latents)
    print(f"Expected Z_min shape    : [B, {num_latents}, {visual_dim_ckpt}]")

    print("\nLoading SLAKE TEST dataset...")
    test_base = s5.SlakeDataset(
        slake_root=s5.SLAKE_ROOT,
        split="test",
        english_only=True,
        closed_only=True,
    )
    test_dataset = s5.IndexedDataset(test_base)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=s5.collate_fn,
    )
    print("Test samples:", len(test_dataset))

    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = s5.FrozenFeatureModel().to(device)
    s5.load_grounder_checkpoint(feature_model, s5.GROUNDING_CHECKPOINT, device)
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False

    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: {visual_dim} vs {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: {question_dim} vs {question_dim_ckpt}")

    print("\nLoading frozen full-Z proxy...")
    proxy = s5.QuestionConditionedProxy(
        visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=256,
        num_classes=s5.NUM_CLASSES,
    ).to(device)
    s5.load_proxy_checkpoint(proxy, s5.PROXY_CHECKPOINT, device)
    proxy.eval()
    for p in proxy.parameters():
        p.requires_grad = False

    print("\nLoading trained latent MCSR...")
    learner = s5.MinimalCausalRepresentationLearner(
        visual_dim=visual_dim,
        question_dim=question_dim,
        num_latents=num_latents,
        num_heads=num_heads,
        dropout=dropout,
    ).to(device)
    learner.load_state_dict(checkpoint["learner_state_dict"], strict=True)
    learner.eval()

    vqa_head = s5.MinimalRepresentationVQAHead(
        visual_dim=visual_dim,
        question_dim=question_dim,
        hidden_dim=256,
        num_classes=s5.NUM_CLASSES,
        dropout=dropout,
    ).to(device)
    vqa_head.load_state_dict(checkpoint["vqa_head_state_dict"], strict=True)
    vqa_head.eval()

    total_samples = 0
    full_correct = minimal_correct = agreement_count = 0
    sufficiency_kl_sum = 0.0
    full_true_prob_sum = minimal_true_prob_sum = 0.0
    full_class_abs_change_sum = 0.0
    zero_latent_drop_sum = 0.0
    zero_latent_flip_sum = 0

    budget_stats = {}
    for budget in SOURCE_REMOVAL_BUDGETS:
        budget_stats[budget] = {
            "high_drop_sum": 0.0,
            "random_drop_sum": 0.0,
            "low_drop_sum": 0.0,
            "high_flip_sum": 0.0,
            "random_flip_sum": 0.0,
            "low_flip_sum": 0.0,
            "high_gt_random_count": 0,
            "high_gt_low_count": 0,
            "positive_high_drop_count": 0,
            "high_correct_sum": 0.0,
            "random_correct_sum": 0.0,
            "low_correct_sum": 0.0,
            "correct_only_high_drop": [],
            "correct_only_random_drop": [],
            "correct_only_low_drop": [],
            "all_high_drop": [],
            "all_random_drop": [],
            "all_low_drop": [],
        }

    per_sample_results = []
    cpu_generator = torch.Generator()
    cpu_generator.manual_seed(SEED)

    print("\nEvaluating sufficiency and source-evidence necessity...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images = batch["image"].to(device)
            labels = batch["label"].long().view(-1).to(device)
            questions = batch["question"]
            image_names = batch["img_name"]
            dataset_indices = batch["dataset_index"]

            z_full, q, _ = feature_model.extract(images, questions)
            full_logits, _ = proxy(z_full, q, return_attention=True)
            full_probs = F.softmax(full_logits, dim=-1)
            full_pred = full_logits.argmax(dim=-1)

            z_min, latent_source_attention = learner(z_full, q)
            expected_shape = (z_full.size(0), num_latents, visual_dim)
            if tuple(z_min.shape) != expected_shape:
                raise RuntimeError(
                    f"Z_min shape mismatch. Expected {expected_shape}, got {tuple(z_min.shape)}"
                )

            minimal_logits = vqa_head(z_min, q)
            minimal_probs = F.softmax(minimal_logits, dim=-1)
            minimal_pred = minimal_logits.argmax(dim=-1)

            batch_size = labels.size(0)
            rows = torch.arange(batch_size, device=device)

            sample_kl = sufficiency_kl_per_sample(full_logits, minimal_logits)
            full_true_prob = full_probs[rows, labels]
            minimal_true_prob = minimal_probs[rows, labels]
            full_pred_class_prob = full_probs[rows, full_pred]
            minimal_same_class_prob = minimal_probs[rows, full_pred]

            if latent_source_attention.dim() == 4:
                latent_source_attention = latent_source_attention.mean(dim=1)
            if latent_source_attention.dim() != 3:
                raise RuntimeError(
                    f"Unexpected latent attention shape: {tuple(latent_source_attention.shape)}"
                )

            source_importance = normalize_attention(
                latent_source_attention.mean(dim=1)
            )

            # Question-only / no-visual-latent diagnostic
            z_min_zero = torch.zeros_like(z_min)
            zero_logits = vqa_head(z_min_zero, q)
            zero_probs = F.softmax(zero_logits, dim=-1)
            zero_pred = zero_logits.argmax(dim=-1)
            minimal_pred_class_prob = minimal_probs[rows, minimal_pred]
            zero_same_class_prob = zero_probs[rows, minimal_pred]
            zero_latent_drop = minimal_pred_class_prob - zero_same_class_prob

            sample_budget_results = {}
            for budget in SOURCE_REMOVAL_BUDGETS:
                result = evaluate_source_removal_budget(
                    proxy=proxy,
                    z_full=z_full,
                    q=q,
                    labels=labels,
                    full_pred=full_pred,
                    full_true_class_prob=full_true_prob,
                    source_importance=source_importance,
                    num_remove=budget,
                    random_generator=cpu_generator,
                )
                sample_budget_results[budget] = result
                stats = budget_stats[budget]
                high_drop = result["high_drop"]
                random_drop = result["random_drop"]
                low_drop = result["low_drop"]
                high_flip = result["high_flip"]
                random_flip = result["random_flip"]
                low_flip = result["low_flip"]
                high_correct_cf = result["high_correct"]
                random_correct_cf = result["random_correct"]
                low_correct_cf = result["low_correct"]

                stats["all_high_drop"].extend(high_drop.detach().cpu().tolist())
                stats["all_random_drop"].extend(random_drop.detach().cpu().tolist())
                stats["all_low_drop"].extend(low_drop.detach().cpu().tolist())

                correct_mask = (full_pred == labels)
                if correct_mask.any():
                    stats["correct_only_high_drop"].extend(
                        high_drop[correct_mask].detach().cpu().tolist()
                    )
                    stats["correct_only_random_drop"].extend(
                        random_drop[correct_mask].detach().cpu().tolist()
                    )
                    stats["correct_only_low_drop"].extend(
                        low_drop[correct_mask].detach().cpu().tolist()
                    )

                stats["high_correct_sum"] += float(high_correct_cf.sum().item())
                stats["random_correct_sum"] += float(random_correct_cf.sum().item())
                stats["low_correct_sum"] += float(low_correct_cf.sum().item())

                stats["high_drop_sum"] += float(high_drop.sum().item())
                stats["random_drop_sum"] += float(random_drop.sum().item())
                stats["low_drop_sum"] += float(low_drop.sum().item())
                stats["high_flip_sum"] += float(high_flip.sum().item())
                stats["random_flip_sum"] += float(random_flip.sum().item())
                stats["low_flip_sum"] += float(low_flip.sum().item())
                stats["high_gt_random_count"] += int((high_drop > random_drop).sum().item())
                stats["high_gt_low_count"] += int((high_drop > low_drop).sum().item())
                stats["positive_high_drop_count"] += int((high_drop > 0).sum().item())

            total_samples += batch_size
            full_correct += int((full_pred == labels).sum().item())
            minimal_correct += int((minimal_pred == labels).sum().item())
            agreement_count += int((minimal_pred == full_pred).sum().item())
            sufficiency_kl_sum += float(sample_kl.sum().item())
            full_true_prob_sum += float(full_true_prob.sum().item())
            minimal_true_prob_sum += float(minimal_true_prob.sum().item())
            full_class_abs_change_sum += float(
                torch.abs(full_pred_class_prob - minimal_same_class_prob).sum().item()
            )
            zero_latent_drop_sum += float(zero_latent_drop.sum().item())
            zero_latent_flip_sum += int((zero_pred != minimal_pred).sum().item())

            for b in range(batch_size):
                row = {
                    "dataset_index": int(dataset_indices[b]),
                    "img_name": str(image_names[b]),
                    "question": str(questions[b]),
                    "true_label": int(labels[b].item()),
                    "num_latents": num_latents,
                    "full_prediction": int(full_pred[b].item()),
                    "minimal_prediction": int(minimal_pred[b].item()),
                    "minimal_agrees_with_full": bool(minimal_pred[b].item() == full_pred[b].item()),
                    "full_true_class_probability": float(full_true_prob[b].item()),
                    "minimal_true_class_probability": float(minimal_true_prob[b].item()),
                    "sufficiency_kl": float(sample_kl[b].item()),
                    "zero_latent_probability_drop": float(zero_latent_drop[b].item()),
                    "zero_latent_flips_minimal": bool(zero_pred[b].item() != minimal_pred[b].item()),
                    "source_removal": {},
                }

                for budget in SOURCE_REMOVAL_BUDGETS:
                    r = sample_budget_results[budget]
                    high_drop_b = float(r["high_drop"][b].item())
                    random_drop_b = float(r["random_drop"][b].item())
                    low_drop_b = float(r["low_drop"][b].item())
                    row["source_removal"][str(budget)] = {
                        "mcsr_source_probability_drop": high_drop_b,
                        "random_matched_probability_drop": random_drop_b,
                        "low_attention_probability_drop": low_drop_b,
                        "source_vs_random_margin": high_drop_b - random_drop_b,
                        "source_vs_low_margin": high_drop_b - low_drop_b,
                        "mcsr_source_flip": bool(r["high_flip"][b].item()),
                        "random_flip_rate": float(r["random_flip"][b].item()),
                        "low_attention_flip": bool(r["low_flip"][b].item()),
                        "mcsr_source_post_correct": bool(r["high_correct"][b].item()),
                        "random_post_correct_rate": float(r["random_correct"][b].item()),
                        "low_attention_post_correct": bool(r["low_correct"][b].item()),
                        "top_source_indices": [int(x) for x in r["high_indices"][b].cpu().tolist()],
                        "low_attention_indices": [int(x) for x in r["low_indices"][b].cpu().tolist()],
                    }

                per_sample_results.append(row)

            if (batch_idx + 1) % 20 == 0:
                print(f"  evaluated {min(total_samples, len(test_dataset))}/{len(test_dataset)}")

    full_accuracy = full_correct / total_samples
    minimal_accuracy = minimal_correct / total_samples
    accuracy_retention = minimal_accuracy / full_accuracy if full_accuracy > 0 else 0.0
    prediction_agreement = agreement_count / total_samples
    mean_sufficiency_kl = sufficiency_kl_sum / total_samples

    budget_summary = {}
    correct_only_n = full_correct

    for budget in SOURCE_REMOVAL_BUDGETS:
        stats = budget_stats[budget]

        high_drop = stats["high_drop_sum"] / total_samples
        random_drop = stats["random_drop_sum"] / total_samples
        low_drop = stats["low_drop_sum"] / total_samples

        ch = np.asarray(stats["correct_only_high_drop"], dtype=np.float64)
        cr = np.asarray(stats["correct_only_random_drop"], dtype=np.float64)
        cl = np.asarray(stats["correct_only_low_drop"], dtype=np.float64)

        margin_rand, rand_lo, rand_hi = paired_bootstrap_ci(
            ch, cr, BOOTSTRAP_SEED + budget
        )
        margin_low, low_lo, low_hi = paired_bootstrap_ci(
            ch, cl, BOOTSTRAP_SEED + 1000 + budget
        )

        budget_summary[str(budget)] = {
            "source_tokens_removed": budget,

            # Secondary: all test samples
            "all_test_samples": {
                "mcsr_source_true_probability_drop": high_drop,
                "random_matched_true_probability_drop": random_drop,
                "low_attention_true_probability_drop": low_drop,
                "source_vs_random_mean_margin": high_drop - random_drop,
                "source_vs_low_mean_margin": high_drop - low_drop,
                "mcsr_source_flip_rate": stats["high_flip_sum"] / total_samples,
                "random_matched_flip_rate": stats["random_flip_sum"] / total_samples,
                "low_attention_flip_rate": stats["low_flip_sum"] / total_samples,
                "mcsr_source_post_accuracy": stats["high_correct_sum"] / total_samples,
                "random_post_accuracy": stats["random_correct_sum"] / total_samples,
                "low_attention_post_accuracy": stats["low_correct_sum"] / total_samples,
                "source_gt_random_fraction": stats["high_gt_random_count"] / total_samples,
                "source_gt_low_fraction": stats["high_gt_low_count"] / total_samples,
                "positive_source_drop_fraction": stats["positive_high_drop_count"] / total_samples,
            },

            # Primary: samples correctly answered before intervention
            "originally_correct_samples": {
                "n": int(len(ch)),
                "mcsr_source_true_probability_drop": float(ch.mean()) if len(ch) else None,
                "random_matched_true_probability_drop": float(cr.mean()) if len(cr) else None,
                "low_attention_true_probability_drop": float(cl.mean()) if len(cl) else None,
                "source_vs_random_mean_margin": margin_rand,
                "source_vs_random_ci95": [rand_lo, rand_hi],
                "source_vs_random_wilcoxon_p": wilcoxon_pvalue(ch, cr),
                "source_vs_low_mean_margin": margin_low,
                "source_vs_low_ci95": [low_lo, low_hi],
                "source_vs_low_wilcoxon_p": wilcoxon_pvalue(ch, cl),
                "source_gt_random_fraction": float((ch > cr).mean()) if len(ch) else None,
                "source_gt_low_fraction": float((ch > cl).mean()) if len(ch) else None,
            },
        }


    summary = {
        "architecture": "latent_mcsr",
        "num_samples": total_samples,
        "num_original_visual_tokens": int(s5.NUM_VISUAL_TOKENS),
        "num_latents": num_latents,
        "nominal_token_count_reduction_percentage": 100.0 * (1.0 - num_latents / s5.NUM_VISUAL_TOKENS),
        "sufficiency": {
            "full_accuracy": full_accuracy,
            "minimal_accuracy": minimal_accuracy,
            "accuracy_change": minimal_accuracy - full_accuracy,
            "accuracy_retention": accuracy_retention,
            "prediction_agreement": prediction_agreement,
            "mean_kl_full_to_minimal": mean_sufficiency_kl,
            "full_true_class_probability": full_true_prob_sum / total_samples,
            "minimal_true_class_probability": minimal_true_prob_sum / total_samples,
            "mean_abs_full_pred_class_probability_change": full_class_abs_change_sum / total_samples,
        },
        "latent_visual_dependency_diagnostic": {
            "zero_latent_mean_probability_drop": zero_latent_drop_sum / total_samples,
            "zero_latent_flip_rate": zero_latent_flip_sum / total_samples,
        },
        "evaluation_split": "test",
        "random_matched_controls_per_sample": RANDOM_MATCHED_CONTROLS,
        "probability_drop_definition": "P(true class | original) - P(true class | intervention)",
        "replacement_rule": "sample-specific mean visual token, identical across conditions",
        "primary_analysis_subset": "samples correctly predicted by original full-Z proxy",
        "source_evidence_necessity_by_budget": budget_summary,
        "primary_source_removal_budget": PRIMARY_SOURCE_REMOVAL_BUDGET,
    }

    print("\n" + "=" * 108)
    print("FINAL LATENT-MCSR VERIFICATION RESULTS")
    print("=" * 108)
    print(f"\nLatent budget K                  : {num_latents}")
    print(f"Original visual tokens           : {s5.NUM_VISUAL_TOKENS}")
    print(f"Nominal token-count reduction    : {summary['nominal_token_count_reduction_percentage']:.2f}%")

    print("\n" + "-" * 108)
    print("SUFFICIENCY")
    print("-" * 108)
    print(f"Full proxy accuracy              : {full_accuracy:.4f}")
    print(f"Latent Z_min accuracy            : {minimal_accuracy:.4f}")
    print(f"Accuracy retention               : {100.0 * accuracy_retention:.2f}%")
    print(f"Prediction agreement             : {prediction_agreement:.4f}")
    print(f"KL(full || Z_min)                : {mean_sufficiency_kl:.6f}")
    print(f"Full true-class probability      : {summary['sufficiency']['full_true_class_probability']:.4f}")
    print(f"Z_min true-class probability     : {summary['sufficiency']['minimal_true_class_probability']:.4f}")

    print("\n" + "-" * 108)
    print("LATENT VISUAL-DEPENDENCY DIAGNOSTIC")
    print("-" * 108)
    print(f"Zero-latent probability drop     : {summary['latent_visual_dependency_diagnostic']['zero_latent_mean_probability_drop']:+.6f}")
    print(f"Zero-latent flip rate            : {summary['latent_visual_dependency_diagnostic']['zero_latent_flip_rate']:.4f}")

    print("\n" + "-" * 108)
    print("CONTROLLED SOURCE-EVIDENCE NECESSITY - PRIMARY: ORIGINALLY CORRECT TEST SAMPLES")
    print("-" * 108)
    print(
        "Remove   MCSR-dPtrue   Random-dPtrue   Low-dPtrue   "
        "MCSR>Rand   MCSR>Low   p(Rand)   p(Low)"
    )
    print("-" * 108)

    for budget in SOURCE_REMOVAL_BUDGETS:
        row = budget_summary[str(budget)]["originally_correct_samples"]
        print(
            f"{budget:<8d}"
            f"{row['mcsr_source_true_probability_drop']:+.6f}      "
            f"{row['random_matched_true_probability_drop']:+.6f}        "
            f"{row['low_attention_true_probability_drop']:+.6f}     "
            f"{row['source_vs_random_mean_margin']:+.6f}    "
            f"{row['source_vs_low_mean_margin']:+.6f}    "
            f"{str(row['source_vs_random_wilcoxon_p']):<9} "
            f"{str(row['source_vs_low_wilcoxon_p'])}"
        )
        print(
            f"         95% CI source-random: {row['source_vs_random_ci95']} | "
            f"source-low: {row['source_vs_low_ci95']}"
        )

    print("\nInterpretation target:")
    print("  Stronger necessity evidence = MCSR-source dPtrue > random and low-attention dPtrue.")
    print("  Prefer positive paired margins, 95% CIs above 0, and small paired Wilcoxon p-values.")
    print("  This is a controlled intervention / necessity diagnostic, not a formal proof of causality.")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(PER_SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump(per_sample_results, f, indent=2)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "tokens_removed",
            "n_originally_correct",
            "mcsr_source_delta_p_true",
            "random_delta_p_true",
            "low_attention_delta_p_true",
            "source_vs_random_margin",
            "source_vs_random_ci95_low",
            "source_vs_random_ci95_high",
            "source_vs_random_wilcoxon_p",
            "source_vs_low_margin",
            "source_vs_low_ci95_low",
            "source_vs_low_ci95_high",
            "source_vs_low_wilcoxon_p",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for budget in SOURCE_REMOVAL_BUDGETS:
            r = budget_summary[str(budget)]["originally_correct_samples"]
            writer.writerow({
                "tokens_removed": budget,
                "n_originally_correct": r["n"],
                "mcsr_source_delta_p_true": r["mcsr_source_true_probability_drop"],
                "random_delta_p_true": r["random_matched_true_probability_drop"],
                "low_attention_delta_p_true": r["low_attention_true_probability_drop"],
                "source_vs_random_margin": r["source_vs_random_mean_margin"],
                "source_vs_random_ci95_low": r["source_vs_random_ci95"][0],
                "source_vs_random_ci95_high": r["source_vs_random_ci95"][1],
                "source_vs_random_wilcoxon_p": r["source_vs_random_wilcoxon_p"],
                "source_vs_low_margin": r["source_vs_low_mean_margin"],
                "source_vs_low_ci95_low": r["source_vs_low_ci95"][0],
                "source_vs_low_ci95_high": r["source_vs_low_ci95"][1],
                "source_vs_low_wilcoxon_p": r["source_vs_low_wilcoxon_p"],
            })

    print("\n" + "=" * 108)
    print("FILES SAVED")
    print("=" * 108)
    print("\nSummary:")
    print(SUMMARY_PATH)
    print("\nPer-sample:")
    print(PER_SAMPLE_PATH)
    print("\nCSV summary:")
    print(CSV_PATH)
    print("\nInterpretation:")
    print("  1) Z_min accuracy/agreement should remain close to Full Z.")
    print("  2) Zero-latent ablation should reduce confidence/performance if visual latents matter.")
    print("  3) On originally-correct TEST samples, high-MCSR source removal should reduce true-answer probability more than matched random/low-attention removal.")
    print("  4) Multiple removal budgets are evaluated because K latent tokens can synthesize information from many source patches.")
    print("  5) Do not describe this as literally removing Z_min from Z; Z_min is a learned latent representation.")
    print("=" * 108 + "\n")


if __name__ == "__main__":
    main()
