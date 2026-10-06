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

STAGE4_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
                     PROJECT_ROOT / "4_train_minimal_representation_corrected.py", ]
STAGE4_SCRIPT = next((p for p in STAGE4_CANDIDATES if p.exists()), STAGE4_CANDIDATES[0], )
TARGET_K = 4

MCSR_CHECKPOINT = (PROJECT_ROOT / "step4_minimal_representation_vqarad" / f"latent_mcsr_K{TARGET_K}_best.pth")

#OUTPUT_DIR = PROJECT_ROOT / "step5_latent_mcsr_verification_vqarad"
#OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#SUMMARY_PATH = OUTPUT_DIR / "latent_mcsr_controlled_removal_TEST_results_vqarad.json"
#PER_SAMPLE_PATH = OUTPUT_DIR / "latent_mcsr_controlled_removal_TEST_per_sample_vqarad.json"
#CSV_PATH = OUTPUT_DIR / "latent_mcsr_controlled_removal_TEST_summary_vqarad.csv"

OUTPUT_DIR = (PROJECT_ROOT / "step5_latent_mcsr_verification_vqarad_K4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
SUMMARY_PATH = (OUTPUT_DIR / "latent_mcsr_K4_controlled_removal_TEST_results_vqarad.json")
PER_SAMPLE_PATH = (OUTPUT_DIR / "latent_mcsr_K4_controlled_removal_TEST_per_sample_vqarad.json")
CSV_PATH = (OUTPUT_DIR / "latent_mcsr_K4_controlled_removal_TEST_summary_vqarad.csv")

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
    return F.kl_div(F.log_softmax(minimal_logits, dim=-1), F.softmax(full_logits, dim=-1), reduction="none", ).sum(
        dim=-1)


def evaluate_source_removal_budget(proxy, z_full, q, labels, full_pred, full_true_class_prob, source_importance,
        num_remove, random_generator):
    batch_size, num_tokens, _ = z_full.shape
    num_remove = max(1, min(int(num_remove), num_tokens))
    rows = torch.arange(batch_size, device=z_full.device)
    replacement = build_replacement_feature(z_full)

    high_indices = torch.topk(source_importance, k=num_remove, dim=1, largest=True).indices
    z_high = replace_indices(z_full, high_indices, replacement)
    high_logits = proxy(z_high, q)
    high_probs = F.softmax(high_logits, dim=-1)
    high_pred = high_logits.argmax(dim=-1)
    high_drop = full_true_class_prob - high_probs[rows, labels]

    low_indices = torch.topk(source_importance, k=num_remove, dim=1, largest=False).indices
    z_low = replace_indices(z_full, low_indices, replacement)
    low_logits = proxy(z_low, q)
    low_probs = F.softmax(low_logits, dim=-1)
    low_pred = low_logits.argmax(dim=-1)
    low_drop = full_true_class_prob - low_probs[rows, labels]

    random_drops, random_flips, random_corrects = [], [], []
    for _ in range(RANDOM_MATCHED_CONTROLS):
        idx = random_matched_indices(batch_size, num_tokens, num_remove, random_generator, z_full.device)
        z_rand = replace_indices(z_full, idx, replacement)
        rand_logits = proxy(z_rand, q)
        rand_probs = F.softmax(rand_logits, dim=-1)
        rand_pred = rand_logits.argmax(dim=-1)
        random_drops.append(full_true_class_prob - rand_probs[rows, labels])
        random_flips.append((rand_pred != full_pred).float())
        random_corrects.append((rand_pred == labels).float())

    return {"high_indices": high_indices, "low_indices": low_indices, "high_drop": high_drop,
        "random_drop": torch.stack(random_drops).mean(0), "low_drop": low_drop,
        "high_flip": (high_pred != full_pred).float(), "random_flip": torch.stack(random_flips).mean(0),
        "low_flip": (low_pred != full_pred).float(), "high_correct": (high_pred == labels).float(),
        "random_correct": torch.stack(random_corrects).mean(0), "low_correct": (low_pred == labels).float(), }


def wilcoxon_pvalue(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0:
        return None
    if np.allclose(x - y, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x, y, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception as exc:
        print("WARNING: Wilcoxon test unavailable:", exc)
        return None


def paired_bootstrap_ci(x, y, seed):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x - y
    if len(d) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for i in range(BOOTSTRAP_REPEATS):
        idx = rng.integers(0, len(d), size=len(d))
        means[i] = d[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main():
    print("\n" + "=" * 108)
    print("CAUSALSPLIT-VQA - VQA-RAD LATENT MCSR VERIFICATION")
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
    print("\nVQA-RAD Stage-4 latent script:", STAGE4_SCRIPT)
    print("MCSR checkpoint:", MCSR_CHECKPOINT)

    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find the VQA-RAD latent MCSR Stage-4 script.\n"
                                "Expected one of:\n" + "\n".join(str(p) for p in STAGE4_CANDIDATES))
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find latent MCSR checkpoint:\n{MCSR_CHECKPOINT}")

    s4 = load_python_module("causalsplit_vqarad_latent_mcsr", STAGE4_SCRIPT)
    checkpoint = torch.load(str(MCSR_CHECKPOINT), map_location=device)

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected checkpoint format.")
    if checkpoint.get("architecture", None) != "latent_mcsr":
        raise RuntimeError("Saved checkpoint is not marked as latent_mcsr. "
                           "Do not run this verification on the old token-selector model.")

    checkpoint_dataset = checkpoint.get("dataset", None)
    if (checkpoint_dataset is not None and str(checkpoint_dataset).lower() != "vqa-rad"):
        raise RuntimeError(f"Expected a VQA-RAD MCSR checkpoint, but checkpoint dataset is: "
        f"{checkpoint_dataset}")
    for key in ["learner_state_dict", "vqa_head_state_dict"]:
        if key not in checkpoint:
            raise RuntimeError(f"Checkpoint missing required key: {key}")

    num_latents = int(checkpoint["num_latents"])
    if num_latents != TARGET_K:
        raise RuntimeError(f"Expected K={TARGET_K}, but loaded checkpoint has K={num_latents}")

    config = checkpoint.get("model_config", {})
    visual_dim_ckpt = int(config.get("visual_dim", 384))
    question_dim_ckpt = int(config.get("question_dim", 768))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", getattr(s4, "DROPOUT", 0.10)))

    print("\nLoaded latent budget K:", num_latents)
    print(f"Expected Z_min shape    : [B, {num_latents}, {visual_dim_ckpt}]")

    print("\nLoading VQA-RAD fixed TEST dataset...")

    (_train_records, _val_records, test_records,) = s4.load_fixed_split_records()

    test_base = s4.VQARadDataset(test_records)

    test_dataset = s4.IndexedDataset(test_base)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        collate_fn=s4.collate_fn, )
    print("Test samples:", len(test_dataset))

    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device)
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
    proxy = s4.QuestionConditionedProxy(visual_dim=visual_dim, question_dim=question_dim,
        hidden_dim=getattr(s4, "PROXY_HIDDEN_DIM", 192, ), num_classes=s4.NUM_CLASSES, ).to(device)
    s4.load_proxy_checkpoint(proxy, s4.PROXY_CHECKPOINT, device)
    proxy.eval()
    for p in proxy.parameters():
        p.requires_grad = False

    print("\nLoading trained latent MCSR...")
    learner = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
        num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(device)
    learner.load_state_dict(checkpoint["learner_state_dict"], strict=True)
    learner.eval()

    vqa_head = s4.MinimalRepresentationVQAHead(visual_dim=visual_dim, question_dim=question_dim,
        hidden_dim=getattr(s4, "MINIMAL_VQA_HIDDEN_DIM", 192, ), num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(
        device)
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
        budget_stats[budget] = {"high_drop_sum": 0.0, "random_drop_sum": 0.0, "low_drop_sum": 0.0, "high_flip_sum": 0.0,
            "random_flip_sum": 0.0, "low_flip_sum": 0.0, "high_gt_random_count": 0, "high_gt_low_count": 0,
            "positive_high_drop_count": 0, "high_correct_sum": 0.0, "random_correct_sum": 0.0, "low_correct_sum": 0.0,
            "correct_high_drop": [], "correct_random_drop": [], "correct_low_drop": [], }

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
                raise RuntimeError(f"Z_min shape mismatch. Expected {expected_shape}, got {tuple(z_min.shape)}")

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
                raise RuntimeError(f"Unexpected latent attention shape: {tuple(latent_source_attention.shape)}")

            source_importance = normalize_attention(latent_source_attention.mean(dim=1))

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
                result = evaluate_source_removal_budget(proxy=proxy, z_full=z_full, q=q, labels=labels,
                    full_pred=full_pred, full_true_class_prob=full_true_prob, source_importance=source_importance,
                    num_remove=budget, random_generator=cpu_generator, )
                sample_budget_results[budget] = result
                stats = budget_stats[budget]
                high_drop = result["high_drop"]
                random_drop = result["random_drop"]
                low_drop = result["low_drop"]
                high_flip = result["high_flip"]
                random_flip = result["random_flip"]
                low_flip = result["low_flip"]
                correct_mask = (full_pred == labels)
                if correct_mask.any():
                    stats["correct_high_drop"].extend(high_drop[correct_mask].cpu().tolist())
                    stats["correct_random_drop"].extend(random_drop[correct_mask].cpu().tolist())
                    stats["correct_low_drop"].extend(low_drop[correct_mask].cpu().tolist())
                stats["high_correct_sum"] += float(result["high_correct"].sum().item())
                stats["random_correct_sum"] += float(result["random_correct"].sum().item())
                stats["low_correct_sum"] += float(result["low_correct"].sum().item())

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
            full_class_abs_change_sum += float(torch.abs(full_pred_class_prob - minimal_same_class_prob).sum().item())
            zero_latent_drop_sum += float(zero_latent_drop.sum().item())
            zero_latent_flip_sum += int((zero_pred != minimal_pred).sum().item())

            for b in range(batch_size):
                row = {"dataset_index": int(dataset_indices[b]), "img_name": str(image_names[b]),
                    "question": str(questions[b]), "true_label": int(labels[b].item()), "num_latents": num_latents,
                    "full_prediction": int(full_pred[b].item()), "minimal_prediction": int(minimal_pred[b].item()),
                    "minimal_agrees_with_full": bool(minimal_pred[b].item() == full_pred[b].item()),
                    "full_true_class_probability": float(full_true_prob[b].item()),
                    "minimal_true_class_probability": float(minimal_true_prob[b].item()),
                    "sufficiency_kl": float(sample_kl[b].item()),
                    "zero_latent_probability_drop": float(zero_latent_drop[b].item()),
                    "zero_latent_flips_minimal": bool(zero_pred[b].item() != minimal_pred[b].item()),
                    "source_removal": {}, }

                for budget in SOURCE_REMOVAL_BUDGETS:
                    r = sample_budget_results[budget]
                    high_drop_b = float(r["high_drop"][b].item())
                    random_drop_b = float(r["random_drop"][b].item())
                    low_drop_b = float(r["low_drop"][b].item())
                    row["source_removal"][str(budget)] = {"mcsr_source_probability_drop": high_drop_b,
                        "random_matched_probability_drop": random_drop_b, "low_attention_probability_drop": low_drop_b,
                        "source_vs_random_margin": high_drop_b - random_drop_b,
                        "source_vs_low_margin": high_drop_b - low_drop_b,
                        "high_relevance_flip": bool(r["high_flip"][b].item()),
                        "random_flip_rate": float(r["random_flip"][b].item()),
                        "low_relevance_flip": bool(r["low_flip"][b].item()),
                        "high_relevance_post_correct": bool(r["high_correct"][b].item()),
                        "random_post_correct_rate": float(r["random_correct"][b].item()),
                        "low_relevance_post_correct": bool(r["low_correct"][b].item()),
                        "top_source_indices": [int(x) for x in r["high_indices"][b].cpu().tolist()],
                        "low_source_indices": [int(x) for x in r["low_indices"][b].cpu().tolist()], }

                per_sample_results.append(row)

            if (batch_idx + 1) % 20 == 0:
                print(f"  evaluated {min(total_samples, len(test_dataset))}/{len(test_dataset)}")

    full_accuracy = full_correct / total_samples
    minimal_accuracy = minimal_correct / total_samples
    accuracy_retention = minimal_accuracy / full_accuracy if full_accuracy > 0 else 0.0
    prediction_agreement = agreement_count / total_samples
    mean_sufficiency_kl = sufficiency_kl_sum / total_samples

    budget_summary = {}
    for budget in SOURCE_REMOVAL_BUDGETS:
        stats = budget_stats[budget]
        high_all = stats["high_drop_sum"] / total_samples
        rand_all = stats["random_drop_sum"] / total_samples
        low_all = stats["low_drop_sum"] / total_samples

        ch = np.asarray(stats["correct_high_drop"], dtype=np.float64)
        cr = np.asarray(stats["correct_random_drop"], dtype=np.float64)
        cl = np.asarray(stats["correct_low_drop"], dtype=np.float64)

        mr, rlo, rhi = paired_bootstrap_ci(ch, cr, BOOTSTRAP_SEED + budget)
        ml, llo, lhi = paired_bootstrap_ci(ch, cl, BOOTSTRAP_SEED + 1000 + budget)

        budget_summary[str(budget)] = {"source_tokens_intervened": budget,
            "all_test_samples": {"high_relevance_true_probability_drop": high_all,
                "random_true_probability_drop": rand_all, "low_relevance_true_probability_drop": low_all,
                "high_minus_random": high_all - rand_all, "high_minus_low": high_all - low_all,
                "high_relevance_flip_rate": stats["high_flip_sum"] / total_samples,
                "random_flip_rate": stats["random_flip_sum"] / total_samples,
                "low_relevance_flip_rate": stats["low_flip_sum"] / total_samples,
                "high_relevance_post_accuracy": stats["high_correct_sum"] / total_samples,
                "random_post_accuracy": stats["random_correct_sum"] / total_samples,
                "low_relevance_post_accuracy": stats["low_correct_sum"] / total_samples, },
            "originally_correct_samples": {"n": int(len(ch)),
                "high_relevance_true_probability_drop": float(ch.mean()) if len(ch) else None,
                "random_true_probability_drop": float(cr.mean()) if len(cr) else None,
                "low_relevance_true_probability_drop": float(cl.mean()) if len(cl) else None, "high_minus_random": mr,
                "high_minus_random_ci95": [rlo, rhi], "high_vs_random_wilcoxon_p": wilcoxon_pvalue(ch, cr),
                "high_minus_low": ml, "high_minus_low_ci95": [llo, lhi],
                "high_vs_low_wilcoxon_p": wilcoxon_pvalue(ch, cl),
                "high_gt_random_fraction": float((ch > cr).mean()) if len(ch) else None,
                "high_gt_low_fraction": float((ch > cl).mean()) if len(ch) else None, }, }

    summary = {"architecture": "latent_mcsr", "dataset": "VQA-RAD", "split": "fixed_test_seed42",
        "split_file": str(getattr(s4, "SPLIT_INFO_PATH", "")), "stage4_script": str(STAGE4_SCRIPT),
        "mcsr_checkpoint": str(MCSR_CHECKPOINT), "num_samples": total_samples,
        "num_original_visual_tokens": int(s4.NUM_VISUAL_TOKENS), "num_latents": num_latents,
        "nominal_token_count_reduction_percentage": 100.0 * (1.0 - num_latents / s4.NUM_VISUAL_TOKENS),
        "sufficiency": {"full_accuracy": full_accuracy, "minimal_accuracy": minimal_accuracy,
            "accuracy_change": minimal_accuracy - full_accuracy, "accuracy_retention": accuracy_retention,
            "prediction_agreement": prediction_agreement, "mean_kl_full_to_minimal": mean_sufficiency_kl,
            "full_true_class_probability": full_true_prob_sum / total_samples,
            "minimal_true_class_probability": minimal_true_prob_sum / total_samples,
            "mean_abs_full_pred_class_probability_change": full_class_abs_change_sum / total_samples, },
        "latent_visual_dependency_diagnostic": {
            "zero_latent_mean_probability_drop": zero_latent_drop_sum / total_samples,
            "zero_latent_flip_rate": zero_latent_flip_sum / total_samples, }, "evaluation_split": "test",
        "random_matched_controls_per_sample": RANDOM_MATCHED_CONTROLS,
        "probability_drop_definition": "P(true class | original) - P(true class | intervention)",
        "replacement_rule": "sample-specific mean visual token; identical across interventions",
        "primary_analysis_subset": "samples correctly predicted by original full-Z proxy",
        "source_evidence_necessity_by_budget": budget_summary,
        "primary_source_removal_budget": PRIMARY_SOURCE_REMOVAL_BUDGET, }

    print("\n" + "=" * 108)
    print("FINAL LATENT-MCSR VERIFICATION RESULTS")
    print("=" * 108)
    print(f"\nLatent budget K                  : {num_latents}")
    print(f"Original visual tokens           : {s4.NUM_VISUAL_TOKENS}")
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
    print("Intervene   High-dPtrue   Random-dPtrue   Low-dPtrue   High-Rand   High-Low   p(Rand)   p(Low)")
    print("-" * 108)
    for budget in SOURCE_REMOVAL_BUDGETS:
        row = budget_summary[str(budget)]["originally_correct_samples"]
        print(f"{budget:<11d}"
        f"{row['high_relevance_true_probability_drop']:+.6f}      "
        f"{row['random_true_probability_drop']:+.6f}        "
        f"{row['low_relevance_true_probability_drop']:+.6f}    "
        f"{row['high_minus_random']:+.6f}   "
        f"{row['high_minus_low']:+.6f}   "
        f"{str(row['high_vs_random_wilcoxon_p']):<9} "
        f"{str(row['high_vs_low_wilcoxon_p'])}")
        print(f"            95% CI High-Random: {row['high_minus_random_ci95']} | "
        f"High-Low: {row['high_minus_low_ci95']}")

    print("\nInterpretation target:")
    print("  High-relevance dPtrue should exceed Random and Low-relevance dPtrue.")
    print("  Prefer positive High-Random and High-Low margins, CIs above 0, and small paired p-values.")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(PER_SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump(per_sample_results, f, indent=2)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        fields = ["source_tokens_intervened", "n_originally_correct", "high_relevance_delta_p_true",
            "random_delta_p_true", "low_relevance_delta_p_true", "high_minus_random", "high_minus_random_ci95_low",
            "high_minus_random_ci95_high", "high_vs_random_wilcoxon_p", "high_minus_low", "high_minus_low_ci95_low",
            "high_minus_low_ci95_high", "high_vs_low_wilcoxon_p", ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for budget in SOURCE_REMOVAL_BUDGETS:
            r = budget_summary[str(budget)]["originally_correct_samples"]
            writer.writerow({"source_tokens_intervened": budget, "n_originally_correct": r["n"],
                "high_relevance_delta_p_true": r["high_relevance_true_probability_drop"],
                "random_delta_p_true": r["random_true_probability_drop"],
                "low_relevance_delta_p_true": r["low_relevance_true_probability_drop"],
                "high_minus_random": r["high_minus_random"],
                "high_minus_random_ci95_low": r["high_minus_random_ci95"][0],
                "high_minus_random_ci95_high": r["high_minus_random_ci95"][1],
                "high_vs_random_wilcoxon_p": r["high_vs_random_wilcoxon_p"], "high_minus_low": r["high_minus_low"],
                "high_minus_low_ci95_low": r["high_minus_low_ci95"][0],
                "high_minus_low_ci95_high": r["high_minus_low_ci95"][1],
                "high_vs_low_wilcoxon_p": r["high_vs_low_wilcoxon_p"], })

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
    print(
        "  3) Removing high-MCSR-attention source evidence should hurt more than random/low-attention matched removal.")
    print(
        "  4) Multiple removal budgets are evaluated because K latent tokens can synthesize information from many source patches.")
    print("  5) Do not describe this as literally removing Z_min from Z; Z_min is a learned latent representation.")
    print("=" * 108 + "\n")


if __name__ == "__main__":
    main()
