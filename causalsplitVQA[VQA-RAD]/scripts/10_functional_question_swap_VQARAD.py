# ============================================================
# 10_functional_question_swap_VQARAD.py
# CausalSplit-VQA — VQA-RAD Functional Question-Swap Test
# ============================================================
#
# For the SAME image I and target question q_i:
#
#   MATCHED:
#       z_i = MCSR(Z(I), q_i)
#       pred_matched = VQAHead(z_i, q_i)
#
#   SWAPPED / MISMATCHED:
#       z_j = MCSR(Z(I), q_j),  j != i
#       pred_swapped = VQAHead(z_j, q_i)
#
# The target question given to the VQA head is ALWAYS q_i.
# Only the minimal latent is swapped. Because the image is the same,
# Full-Z must be identical across q_i and q_j.
#
# Main outputs:
#   - matched vs swapped accuracy
#   - true-answer probability drop
#   - prediction flip rate
#   - matched-correct subset
#   - same-answer-donor vs different-answer-donor analyses
#   - image-cluster bootstrap 95% CIs
#   - image-level sign-flip permutation and Wilcoxon tests
#
# This is evaluation only. It does not train or overwrite models.
# ============================================================
import sys
import csv
import json
import random
import importlib.util
from pathlib import Path
from collections import defaultdict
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
                     PROJECT_ROOT / "4_train_minimal_representation_corrected.py",
                     SCRIPT_DIR / "4_train_minimal_representation.py",
                     PROJECT_ROOT / "4_train_minimal_representation.py", ]
STAGE4_SCRIPT = next((p for p in STAGE4_CANDIDATES if p.exists()), STAGE4_CANDIDATES[0], )

TARGET_K = 4

MCSR_CHECKPOINT = (PROJECT_ROOT / "step4_minimal_representation_vqarad" / f"latent_mcsr_K{TARGET_K}_best.pth")

OUTPUT_DIR = (PROJECT_ROOT / f"step10_functional_question_swap_vqarad_K{TARGET_K}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_JSON = OUTPUT_DIR / f"functional_question_swap_summary_vqarad_K{TARGET_K}.json"
PAIR_CSV = OUTPUT_DIR / f"functional_question_swap_pairs_vqarad_K{TARGET_K}.csv"
IMAGE_CSV = OUTPUT_DIR / f"functional_question_swap_per_image_vqarad_K{TARGET_K}.csv"
# ============================================================
# SETTINGS
# ============================================================
SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0
MIN_QUESTIONS_PER_IMAGE = 2
# None = use every ordered target/donor pair within an image.
MAX_ORDERED_SWAPS_PER_IMAGE = None
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 12345
PERMUTATION_REPEATS = 100000
PERMUTATION_SEED = 54321
CONFIDENCE_LEVEL = 0.95
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_text(text):
    return " ".join(str(text).strip().lower().split())


def mean(values):
    values = list(values)
    return None if not values else float(np.mean(np.asarray(values, dtype=np.float64)))


def collect_same_image_question_groups(s4):
    """Use the EXACT fixed Stage-1 VQA-RAD TEST split from Stage 4."""
    _, _, test_records = s4.load_fixed_split_records()
    test_base = s4.VQARadDataset(test_records)
    test_dataset = s4.IndexedDataset(test_base)
    loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                        collate_fn=s4.collate_fn, )
    groups = defaultdict(list)
    for batch in loader:
        for i in range(len(batch["question"])):
            label = int(batch["label"][i].view(-1)[0].item())
            image_name = str(batch["img_name"][i])
            groups[image_name].append(
                {"dataset_index": int(batch["dataset_index"][i].item()), "question": str(batch["question"][i]),
                 "answer": str(batch["answer"][i]), "label": label, "image": batch["image"][i].detach().cpu(), })
    multi_groups = {}
    for image_name, rows in groups.items():
        seen = set()
        unique_rows = []
        for row in rows:
            key = normalize_text(row["question"])
            if key in seen:
                continue
            seen.add(key)
            unique_rows.append(row)
        if len(unique_rows) >= MIN_QUESTIONS_PER_IMAGE:
            multi_groups[image_name] = unique_rows
    return test_dataset, groups, multi_groups


def load_models(s4, device):
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find MCSR checkpoint:\n{MCSR_CHECKPOINT}")
    checkpoint = torch.load(str(MCSR_CHECKPOINT), map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected checkpoint format.")
    architecture = checkpoint.get("architecture", None)
    if architecture is not None and architecture != "latent_mcsr":
        raise RuntimeError("Expected latent_mcsr checkpoint.")
    for key in ["learner_state_dict", "vqa_head_state_dict"]:
        if key not in checkpoint:
            raise RuntimeError(f"Checkpoint missing required key: {key}")
    if "num_latents" not in checkpoint:
        raise RuntimeError("Checkpoint missing required key: num_latents")
    num_latents = int(checkpoint["num_latents"])
    if num_latents != TARGET_K:
        raise RuntimeError(f"Expected K={TARGET_K}, but loaded checkpoint has K={num_latents}")

    config = checkpoint.get("model_config", {})
    visual_dim_ckpt = int(config.get("visual_dim", 384))
    question_dim_ckpt = int(config.get("question_dim", 768))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", getattr(s4, "DROPOUT", 0.10)))
    hidden_dim = int(config.get("minimal_vqa_hidden_dim", getattr(s4, "MINIMAL_VQA_HIDDEN_DIM", 192), ))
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
    print("Loading trained latent MCSR...")
    learner = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
                                                    num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(
        device)
    learner.load_state_dict(checkpoint["learner_state_dict"], strict=True)
    learner.eval()
    for p in learner.parameters():
        p.requires_grad = False
    print("Loading trained Stage-4 minimal VQA head...")
    vqa_head = s4.MinimalRepresentationVQAHead(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=hidden_dim,
                                               num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(device)
    vqa_head.load_state_dict(checkpoint["vqa_head_state_dict"], strict=True)
    vqa_head.eval()
    for p in vqa_head.parameters():
        p.requires_grad = False
    return feature_model, learner, vqa_head, num_latents, visual_dim, question_dim, hidden_dim


@torch.no_grad()
def encode_group(feature_model, learner, rows, device):
    reference_image = rows[0]["image"]
    # Sanity check: same image should produce same model input tensor.
    for row in rows[1:]:
        if not torch.allclose(reference_image, row["image"], atol=1e-6, rtol=1e-5):
            raise RuntimeError("Rows with the same img_name produced different image tensors. "
                               "Check VQA-RAD preprocessing.")
    questions = [row["question"] for row in rows]
    images = torch.stack([reference_image for _ in questions], dim=0).to(device)
    z_full, q, _ = feature_model.extract(images, questions)
    z_ref = z_full[0:1].expand_as(z_full)
    max_full_z_difference = float(torch.max(torch.abs(z_full - z_ref)).item())
    z_min, _ = learner(z_full, q)
    expected_shape = (len(rows), TARGET_K, int(z_full.shape[-1]))
    if tuple(z_min.shape) != expected_shape:
        raise RuntimeError(f"Unexpected Z_min shape. Expected {expected_shape}, got {tuple(z_min.shape)}")
    return {"z_full": z_full, "q": q, "z_min": z_min, "max_full_z_difference": max_full_z_difference, }


@torch.no_grad()
def evaluate_group(image_name, rows, encoded, vqa_head, device, image_index):
    z_min = encoded["z_min"]
    q = encoded["q"]
    n = len(rows)
    labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long, device=device)
    arange = torch.arange(n, device=device)
    # Matched baseline for every question.
    matched_logits = vqa_head(z_min, q)
    matched_probs = F.softmax(matched_logits, dim=-1)
    matched_pred = matched_logits.argmax(dim=-1)
    matched_true_prob = matched_probs[arange, labels]
    ordered_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    if MAX_ORDERED_SWAPS_PER_IMAGE is not None and len(ordered_pairs) > MAX_ORDERED_SWAPS_PER_IMAGE:
        rng = random.Random(SEED + image_index)
        ordered_pairs = rng.sample(ordered_pairs, MAX_ORDERED_SWAPS_PER_IMAGE)
    results = []
    for target_idx, donor_idx in ordered_pairs:
        # Keep q_target fixed. Swap ONLY the latent.
        target_q = q[target_idx:target_idx + 1]
        donor_z_min = z_min[donor_idx:donor_idx + 1]
        swapped_logits = vqa_head(donor_z_min, target_q)
        swapped_probs = F.softmax(swapped_logits, dim=-1)
        swapped_pred = int(swapped_logits.argmax(dim=-1).item())
        label = int(labels[target_idx].item())
        matched_prediction = int(matched_pred[target_idx].item())
        p_matched = float(matched_true_prob[target_idx].item())
        p_swapped = float(swapped_probs[0, label].item())
        p_drop = p_matched - p_swapped
        matched_correct = matched_prediction == label
        swapped_correct = swapped_pred == label
        prediction_flip = swapped_pred != matched_prediction
        same_answer_label = int(rows[target_idx]["label"]) == int(rows[donor_idx]["label"])
        results.append({"image_name": image_name, "target_dataset_index": int(rows[target_idx]["dataset_index"]),
                        "donor_dataset_index": int(rows[donor_idx]["dataset_index"]),
                        "target_question": rows[target_idx]["question"], "donor_question": rows[donor_idx]["question"],
                        "target_answer": rows[target_idx]["answer"], "donor_answer": rows[donor_idx]["answer"],
                        "target_label": label, "donor_label": int(rows[donor_idx]["label"]),
                        "same_answer_label": bool(same_answer_label), "matched_prediction": matched_prediction,
                        "swapped_prediction": swapped_pred, "matched_correct": bool(matched_correct),
                        "swapped_correct": bool(swapped_correct), "prediction_flip": bool(prediction_flip),
                        "p_true_matched": p_matched, "p_true_swapped": p_swapped,
                        "true_probability_drop": float(p_drop), "positive_probability_drop": bool(p_drop > 0.0), })
    return results


def summarize(rows):
    if not rows:
        return {"n_pairs": 0, "n_images": 0, "matched_accuracy": None, "swapped_accuracy": None, "accuracy_drop": None,
                "mean_p_true_matched": None, "mean_p_true_swapped": None, "mean_true_probability_drop": None,
                "prediction_flip_rate": None, "positive_probability_drop_fraction": None, }
    matched_acc = mean(float(r["matched_correct"]) for r in rows)
    swapped_acc = mean(float(r["swapped_correct"]) for r in rows)
    return {"n_pairs": len(rows), "n_images": len(set(r["image_name"] for r in rows)), "matched_accuracy": matched_acc,
            "swapped_accuracy": swapped_acc, "accuracy_drop": matched_acc - swapped_acc,
            "mean_p_true_matched": mean(r["p_true_matched"] for r in rows),
            "mean_p_true_swapped": mean(r["p_true_swapped"] for r in rows),
            "mean_true_probability_drop": mean(r["true_probability_drop"] for r in rows),
            "prediction_flip_rate": mean(float(r["prediction_flip"]) for r in rows),
            "positive_probability_drop_fraction": mean(float(r["positive_probability_drop"]) for r in rows), }


def cluster_bootstrap_difference_ci(rows, matched_key, swapped_key, seed):
    """CI for mean(matched) - mean(swapped), resampling images."""
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_name"]].append(row)
    image_names = list(by_image.keys())
    if not image_names:
        return {"difference": None, "ci95": [None, None], "num_images": 0}
    observed = mean(float(r[matched_key]) for r in rows) - mean(float(r[swapped_key]) for r in rows)
    rng = np.random.default_rng(seed)
    boot = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    n_images = len(image_names)
    for b in range(BOOTSTRAP_REPEATS):
        sampled = rng.integers(0, n_images, size=n_images)
        mvals, svals = [], []
        for idx in sampled:
            image_rows = by_image[image_names[int(idx)]]
            mvals.extend(float(r[matched_key]) for r in image_rows)
            svals.extend(float(r[swapped_key]) for r in image_rows)
        boot[b] = np.mean(mvals) - np.mean(svals)
    alpha = 1.0 - CONFIDENCE_LEVEL
    lo, hi = np.percentile(boot, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)], )
    return {"difference": float(observed), "ci95": [float(lo), float(hi)], "num_images": n_images,
            "bootstrap_unit": "image", "repeats": BOOTSTRAP_REPEATS, }


def image_level_probability_drops(rows):
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_name"]].append(float(row["true_probability_drop"]))
    values, details = [], []
    for image_name, drops in by_image.items():
        d = float(np.mean(drops))
        values.append(d)
        details.append({"image_name": image_name, "n_ordered_swaps": len(drops), "mean_true_probability_drop": d, })
    return np.asarray(values, dtype=np.float64), details


def bootstrap_onesample_ci(values, seed):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    boot = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    n = len(values)
    for b in range(BOOTSTRAP_REPEATS):
        idx = rng.integers(0, n, size=n)
        boot[b] = values[idx].mean()
    alpha = 1.0 - CONFIDENCE_LEVEL
    lo, hi = np.percentile(boot, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)], )
    return [float(lo), float(hi)]


def sign_flip_permutation_pvalue(values, seed):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    if np.allclose(values, 0.0):
        return 1.0
    observed = abs(values.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    chunk_size = 5000
    completed = 0
    while completed < PERMUTATION_REPEATS:
        current = min(chunk_size, PERMUTATION_REPEATS - completed)
        signs = rng.choice([-1.0, 1.0], size=(current, len(values)), replace=True)
        permuted = (signs * values[None, :]).mean(axis=1)
        extreme += int(np.sum(np.abs(permuted) >= observed))
        completed += current
    return float((extreme + 1) / (PERMUTATION_REPEATS + 1))


def wilcoxon_pvalue(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    if np.allclose(values, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(values, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception as exc:
        print("WARNING: Wilcoxon unavailable:", exc)
        return None


def same_vs_different_answer_test(rows):
    by_image = defaultdict(lambda: {"same": [], "different": []})
    for row in rows:
        key = "same" if row["same_answer_label"] else "different"
        by_image[row["image_name"]][key].append(float(row["true_probability_drop"]))
    differences = []
    for groups in by_image.values():
        if groups["same"] and groups["different"]:
            differences.append(float(np.mean(groups["different"]) - np.mean(groups["same"])))
    differences = np.asarray(differences, dtype=np.float64)
    ci = bootstrap_onesample_ci(differences, BOOTSTRAP_SEED + 300)
    return {"n_images": len(differences),
            "different_minus_same_mean": None if not len(differences) else float(differences.mean()), "ci95": ci,
            "sign_flip_permutation_p": sign_flip_permutation_pvalue(differences, PERMUTATION_SEED + 300),
            "wilcoxon_p": wilcoxon_pvalue(differences), }


def save_pair_csv(rows):
    if not rows:
        return
    with open(PAIR_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_image_csv(rows):
    if not rows:
        return
    with open(IMAGE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "n_ordered_swaps", "mean_true_probability_drop"], )
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("\n" + "=" * 118)
    print("CAUSALSPLIT-VQA - VQA-RAD FUNCTIONAL QUESTION-SWAP TEST")
    print("Matched Z_min(I,q_target) vs Z_min(I,q_donor), while VQA head always receives q_target")
    print("=" * 118)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nStage-4 script:", STAGE4_SCRIPT)
    print("Target latent budget K:", TARGET_K)
    print("MCSR checkpoint:", MCSR_CHECKPOINT)
    print("Output directory:", OUTPUT_DIR)
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError(
            "Could not find Stage-4 script. Checked:\n" + "\n".join(str(p) for p in STAGE4_CANDIDATES))
    s4 = load_python_module("causalsplit_stage4_vqarad_swap", STAGE4_SCRIPT)
    print("\nLoading VQA-RAD TEST and same-image question groups...")
    test_dataset, all_groups, multi_groups = collect_same_image_question_groups(s4)
    print("Test QA samples:", len(test_dataset))
    print("Unique test images:", len(all_groups))
    print("Images with >=2 unique closed questions:", len(multi_groups))
    counts = [len(v) for v in multi_groups.values()]
    if not counts:
        raise RuntimeError("No same-image multi-question groups found.")
    print("Mean questions per eligible image:", float(np.mean(counts)))
    print("Max questions per eligible image:", int(np.max(counts)))
    (feature_model, learner, vqa_head, num_latents, visual_dim, question_dim, hidden_dim,) = load_models(s4, device)
    print("\nLoaded K:", num_latents)
    print("Visual dim:", visual_dim)
    print("Question dim:", question_dim)
    print("Minimal VQA hidden dim:", hidden_dim)
    all_rows = []
    full_z_differences = []
    print("\nRunning ordered target/donor latent swaps...")
    for image_index, (image_name, rows) in enumerate(sorted(multi_groups.items())):
        encoded = encode_group(feature_model, learner, rows, device)
        full_z_differences.append(encoded["max_full_z_difference"])
        all_rows.extend(evaluate_group(image_name, rows, encoded, vqa_head, device, image_index, ))
        if (image_index + 1) % 20 == 0:
            print(f"  Processed {image_index + 1}/{len(multi_groups)} images | "
                  f"ordered swaps={len(all_rows)}")
    if not all_rows:
        raise RuntimeError("No functional swap rows were generated.")
    overall = summarize(all_rows)
    matched_correct_rows = [r for r in all_rows if r["matched_correct"]]
    matched_correct = summarize(matched_correct_rows)
    same_answer_rows = [r for r in all_rows if r["same_answer_label"]]
    different_answer_rows = [r for r in all_rows if not r["same_answer_label"]]
    same_answer = summarize(same_answer_rows)
    different_answer = summarize(different_answer_rows)
    accuracy_ci = cluster_bootstrap_difference_ci(all_rows, "matched_correct", "swapped_correct", BOOTSTRAP_SEED, )
    probability_ci = cluster_bootstrap_difference_ci(all_rows, "p_true_matched", "p_true_swapped", BOOTSTRAP_SEED + 1, )
    matched_correct_probability_ci = cluster_bootstrap_difference_ci(matched_correct_rows, "p_true_matched",
                                                                     "p_true_swapped", BOOTSTRAP_SEED + 2, )
    image_drops, image_details = image_level_probability_drops(all_rows)
    image_drop_ci = bootstrap_onesample_ci(image_drops, BOOTSTRAP_SEED + 10)
    image_drop_perm_p = sign_flip_permutation_pvalue(image_drops, PERMUTATION_SEED)
    image_drop_wilcoxon_p = wilcoxon_pvalue(image_drops)
    answer_stratification = same_vs_different_answer_test(all_rows)
    max_full_z_difference = float(max(full_z_differences))
    print("\n" + "-" * 118)
    print("FUNCTIONAL QUESTION-SWAP RESULTS")
    print("-" * 118)
    print(f"Eligible images                         : {len(multi_groups)}")
    print(f"Ordered target/donor swaps              : {len(all_rows)}")
    print(f"MCSR latent budget K                    : {num_latents}")
    print(f"Max Full-Z difference sanity check      : {max_full_z_difference:.8e}")
    print("\nALL SWAPS")
    print(f"Matched accuracy                        : {overall['matched_accuracy']:.6f}")
    print(f"Swapped-latent accuracy                 : {overall['swapped_accuracy']:.6f}")
    print(f"Accuracy drop                           : {overall['accuracy_drop']:+.6f}")
    print(f"Mean P_true matched                     : {overall['mean_p_true_matched']:.6f}")
    print(f"Mean P_true swapped                     : {overall['mean_p_true_swapped']:.6f}")
    print(f"Mean true-answer probability drop       : {overall['mean_true_probability_drop']:+.6f}")
    print(f"Prediction flip rate                    : {overall['prediction_flip_rate']:.6f}")
    print(f"Fraction with positive P_true drop      : {overall['positive_probability_drop_fraction']:.6f}")
    print("\nMATCHED-CORRECT SUBSET")
    print(f"Ordered swaps                           : {matched_correct['n_pairs']}")
    print(f"Swapped-latent accuracy                 : {matched_correct['swapped_accuracy']:.6f}")
    print(f"Accuracy drop                           : {matched_correct['accuracy_drop']:+.6f}")
    print(f"Mean P_true matched                     : {matched_correct['mean_p_true_matched']:.6f}")
    print(f"Mean P_true swapped                     : {matched_correct['mean_p_true_swapped']:.6f}")
    print(f"Mean P_true drop                        : {matched_correct['mean_true_probability_drop']:+.6f}")
    print(f"Prediction flip rate                    : {matched_correct['prediction_flip_rate']:.6f}")
    print("\nSAME-ANSWER DONOR SWAPS")
    print(f"N                                      : {same_answer['n_pairs']}")
    print(f"Mean P_true drop                        : {same_answer['mean_true_probability_drop']:+.6f}")
    print(f"Prediction flip rate                    : {same_answer['prediction_flip_rate']:.6f}")
    print("\nDIFFERENT-ANSWER DONOR SWAPS")
    print(f"N                                      : {different_answer['n_pairs']}")
    print(f"Mean P_true drop                        : {different_answer['mean_true_probability_drop']:+.6f}")
    print(f"Prediction flip rate                    : {different_answer['prediction_flip_rate']:.6f}")
    print("\n" + "-" * 118)
    print("STATISTICAL ANALYSIS — PRIMARY CIs RESAMPLE IMAGES")
    print("-" * 118)
    print("Accuracy drop matched - swapped:")
    print(f"  difference = {accuracy_ci['difference']:+.6f}")
    print(f"  95% image-cluster bootstrap CI = "
          f"[{accuracy_ci['ci95'][0]:+.6f}, {accuracy_ci['ci95'][1]:+.6f}]")
    print("\nTrue-answer probability drop matched - swapped:")
    print(f"  difference = {probability_ci['difference']:+.6f}")
    print(f"  95% image-cluster bootstrap CI = "
          f"[{probability_ci['ci95'][0]:+.6f}, {probability_ci['ci95'][1]:+.6f}]")
    print("\nMatched-correct subset P_true drop:")
    print(f"  difference = {matched_correct_probability_ci['difference']:+.6f}")
    print(f"  95% image-cluster bootstrap CI = "
          f"[{matched_correct_probability_ci['ci95'][0]:+.6f}, "
          f"{matched_correct_probability_ci['ci95'][1]:+.6f}]")
    print("\nImage-level mean P_true drop test against zero:")
    print(f"  mean image-level drop = {float(image_drops.mean()):+.6f}")
    print(f"  bootstrap 95% CI = [{image_drop_ci[0]:+.6f}, {image_drop_ci[1]:+.6f}]")
    print(f"  sign-flip permutation p = {image_drop_perm_p}")
    print(f"  Wilcoxon p = {image_drop_wilcoxon_p}")
    print("\nDifferent-answer donor vs same-answer donor (image-level):")
    if answer_stratification["different_minus_same_mean"] is not None:
        print(f"  n_images = {answer_stratification['n_images']}")
        print(f"  different - same P_true drop = {answer_stratification['different_minus_same_mean']:+.6f}")
        print(f"  95% CI = [{answer_stratification['ci95'][0]:+.6f}, "
              f"{answer_stratification['ci95'][1]:+.6f}]")
        print(f"  sign-flip permutation p = {answer_stratification['sign_flip_permutation_p']}")
        print(f"  Wilcoxon p = {answer_stratification['wilcoxon_p']}")
    else:
        print("  Not enough images contain both donor types.")
    save_pair_csv(all_rows)
    save_image_csv(image_details)
    summary = {"dataset": "VQA-RAD", "experiment": "functional_question_swap", "target_k": TARGET_K,
               "stage4_script": str(STAGE4_SCRIPT), "mcsr_checkpoint": str(MCSR_CHECKPOINT),
               "matched_definition": "VQAHead(Z_min(I,q_target), q_target)",
               "swapped_definition": "VQAHead(Z_min(I,q_donor), q_target), q_donor != q_target",
               "test_qa_samples": len(test_dataset), "unique_test_images": len(all_groups),
               "eligible_images": len(multi_groups), "ordered_swaps": len(all_rows), "num_latents": num_latents,
               "max_full_z_difference": max_full_z_difference, "overall": overall,
               "matched_correct_subset": matched_correct, "same_answer_donor": same_answer,
               "different_answer_donor": different_answer,
               "cluster_bootstrap": {"accuracy_drop": accuracy_ci, "true_probability_drop": probability_ci,
                                     "matched_correct_true_probability_drop": matched_correct_probability_ci, },
               "image_level_probability_drop_test": {"mean": float(image_drops.mean()), "ci95": image_drop_ci,
                                                     "sign_flip_permutation_p": image_drop_perm_p,
                                                     "wilcoxon_p": image_drop_wilcoxon_p,
                                                     "n_images": len(image_drops), },
               "different_vs_same_answer_donor": answer_stratification,
               "interpretation": ("Positive matched-minus-swapped accuracy/probability differences support "
                                  "functional question-specificity: a latent generated for the target question "
                                  "is more useful for answering that question than a latent generated for a "
                                  "different question about the same image."), }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nInterpretation guide:")
    print("  1) Full-Z max difference should be ~0.")
    print("  2) Desired: matched accuracy > swapped accuracy.")
    print("  3) Desired: P_true(matched) > P_true(swapped).")
    print("  4) Stronger evidence: 95% CI for matched-minus-swapped P_true is above zero.")
    print("  5) Same-answer donor degradation is especially useful because it argues against")
    print(f"     the K={TARGET_K} latent representation merely encoding the Yes/No label.")
    print("  6) Same image + fixed q_target isolates the effect of swapping only Z_min.")
    print("\nSaved:")
    print("  Summary JSON :", SUMMARY_JSON)
    print("  Pair CSV     :", PAIR_CSV)
    print("  Per-image CSV:", IMAGE_CSV)
    print("=" * 118 + "\n")


if __name__ == "__main__":
    main()
