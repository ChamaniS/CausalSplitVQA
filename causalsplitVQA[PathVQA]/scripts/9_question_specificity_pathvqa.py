# ============================================================
# 9_question_specificity_PathVQA.py
#
# CausalSplit-VQA
# Question-specificity analysis for the learned MCSR representation
#
# Goal:
#   For the SAME PathVQA image, compare Z_min and MCSR source-attention
#   when the QUESTION changes.
#
# Primary quantities:
#   1) cosine similarity / distance between Z_min representations
#   2) cosine similarity between source-attention maps
#   3) Jensen-Shannon divergence between source-attention maps
#   4) top-k source-token overlap (Jaccard)
#
# IMPORTANT:
#   - This is an EVALUATION script only.
#   - It does NOT retrain or overwrite MCSR.
#   - It uses the SAME trained MCSR checkpoint as  Stage-4/5 work.
#   - It uses the PathVQA TEST binary Yes/No subset, matching the PathVQA VQA setup.
# ============================================================
import sys
import json
import csv
import math
import random
import importlib.util
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


STAGE4_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation.py",
                     SCRIPT_DIR / "4_train_minimal_representation_pathvqa.py",
                     PROJECT_ROOT / "4_train_minimal_representation.py",
                     PROJECT_ROOT / "4_train_minimal_representation_pathvqa.py", ]

STAGE4_SCRIPT = next((p for p in STAGE4_CANDIDATES if p.exists()), STAGE4_CANDIDATES[0])

MCSR_CHECKPOINT_CANDIDATES = [
    PROJECT_ROOT / "step4_minimal_representation_pathvqa" / "minimal_representation_best.pth", ]

MCSR_CHECKPOINT = next((p for p in MCSR_CHECKPOINT_CANDIDATES if p.exists()), MCSR_CHECKPOINT_CANDIDATES[0], )

OUTPUT_DIR = PROJECT_ROOT / "step9_question_specificity_pathvqa"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = OUTPUT_DIR / "question_specificity_pathvqa_summary.json"
PAIR_CSV_PATH = OUTPUT_DIR / "question_specificity_pathvqa_pairs.csv"
IMAGE_CSV_PATH = OUTPUT_DIR / "question_specificity_pathvqa_per_image.csv"
EXAMPLES_DIR = OUTPUT_DIR / "attention_examples"
EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_WORKERS = 0
DATA_BATCH_SIZE = 16
MIN_QUESTIONS_PER_IMAGE = 2
TOPK_SOURCE_TOKENS = 20
MAX_PAIRS_PER_IMAGE = None
NUM_VISUAL_EXAMPLES = 10
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 12345
PERMUTATION_REPEATS = 10000
PERMUTATION_SEED = 54321
CONFIDENCE_LEVEL = 0.95
HIST_BINS = 30
SAVE_PDF_FIGURES = True
EPS = 1e-8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def load_python_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def normalize_text(text):
    return " ".join(str(text).strip().lower().split())

def normalize_attention(attn):
    """Normalize last dimension as a probability distribution."""
    attn = torch.clamp(attn, min=0.0)
    return attn / (attn.sum(dim=-1, keepdim=True) + EPS)

def cosine_similarity_1d(a, b):
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=-1).item())

def js_divergence_1d(p, q):
    """
    Jensen-Shannon divergence using natural logarithms.
    Range is [0, ln(2)] for valid distributions.
    """
    p = torch.clamp(p.reshape(-1).float(), min=0.0)
    q = torch.clamp(q.reshape(-1).float(), min=0.0)
    p = p / (p.sum() + EPS)
    q = q / (q.sum() + EPS)
    m = 0.5 * (p + q)

    kl_pm = torch.sum(p * (torch.log(p + EPS) - torch.log(m + EPS)))
    kl_qm = torch.sum(q * (torch.log(q + EPS) - torch.log(m + EPS)))
    return float((0.5 * (kl_pm + kl_qm)).item())


def topk_jaccard(a, b, k):
    k = max(1, min(int(k), a.numel(), b.numel()))
    ia = set(torch.topk(a.reshape(-1), k=k, largest=True).indices.cpu().tolist())
    ib = set(torch.topk(b.reshape(-1), k=k, largest=True).indices.cpu().tolist())
    union = ia | ib
    if not union:
        return 1.0
    return len(ia & ib) / len(union)


def cluster_bootstrap_mean_ci(pair_rows, metric_key, image_key="image_id", repeats=BOOTSTRAP_REPEATS,
                              seed=BOOTSTRAP_SEED):
    """Image-cluster bootstrap CI for the pair-level mean.

    Pairs from the same image are dependent, so resampling individual pairs would
    overstate the effective sample size. We therefore resample images with
    replacement and include all pairs belonging to each sampled image.
    """
    by_image = defaultdict(list)
    for row in pair_rows:
        by_image[row[image_key]].append(float(row[metric_key]))
    images = list(by_image.keys())
    if not images:
        return None

    observed = float(np.mean([float(r[metric_key]) for r in pair_rows]))
    rng = np.random.default_rng(seed)
    boot = np.empty(repeats, dtype=np.float64)
    n_images = len(images)

    for b in range(repeats):
        sampled = rng.integers(0, n_images, size=n_images)
        vals = []
        for idx in sampled:
            vals.extend(by_image[images[int(idx)]])
        boot[b] = np.mean(vals)

    alpha = 1.0 - CONFIDENCE_LEVEL
    lo, hi = np.percentile(boot, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return {"mean": observed, "ci95": [float(lo), float(hi)], "bootstrap_unit": "image", "num_images": n_images,
            "repeats": repeats, }


def image_level_group_difference(pair_rows, metric_key):
    """Compute per-image (different-answer mean - same-answer mean).

    Only images containing at least one same-answer pair AND one different-answer
    pair contribute, allowing a paired image-level comparison.
    """
    by_image = defaultdict(lambda: {"same": [], "different": []})
    for row in pair_rows:
        group = "same" if row["same_answer_label"] else "different"
        by_image[row["image_id"]][group].append(float(row[metric_key]))

    diffs = []
    details = []
    for image_id, groups in by_image.items():
        if groups["same"] and groups["different"]:
            same_mean = float(np.mean(groups["same"]))
            diff_mean = float(np.mean(groups["different"]))
            delta = diff_mean - same_mean
            diffs.append(delta)
            details.append({"image_id": image_id, "same_answer_mean": same_mean, "different_answer_mean": diff_mean,
                            "different_minus_same": delta, "n_same_pairs": len(groups["same"]),
                            "n_different_pairs": len(groups["different"]), })
    return np.asarray(diffs, dtype=np.float64), details


def bootstrap_ci_1sample(values, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(repeats, dtype=np.float64)
    for b in range(repeats):
        idx = rng.integers(0, n, size=n)
        means[b] = values[idx].mean()
    alpha = 1.0 - CONFIDENCE_LEVEL
    lo, hi = np.percentile(means, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return [float(lo), float(hi)]


def sign_flip_permutation_pvalue(values, repeats=PERMUTATION_REPEATS, seed=PERMUTATION_SEED):
    """Two-sided sign-flip permutation test for a paired image-level mean difference."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    observed = abs(values.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(repeats):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(values), replace=True)
        stat = abs(np.mean(values * signs))
        if stat >= observed - 1e-15:
            extreme += 1
    return float((extreme + 1) / (repeats + 1))


def wilcoxon_zero_pvalue(values):
    """Optional two-sided Wilcoxon signed-rank test on image-level paired differences."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    if np.allclose(values, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(values, alternative="two-sided").pvalue)
    except Exception as exc:
        print("WARNING: SciPy Wilcoxon unavailable:", exc)
        return None


def mannwhitney_pvalue(x, y):
    """Pair-level descriptive test only; image-level paired test is primary."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or len(y) == 0:
        return None
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except Exception as exc:
        print("WARNING: SciPy Mann-Whitney unavailable:", exc)
        return None


def spearman_correlation(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return None, None
    try:
        from scipy.stats import spearmanr
        r, p = spearmanr(x, y)
        return float(r), float(p)
    except Exception as exc:
        print("WARNING: SciPy Spearman unavailable:", exc)
        return None, None


def save_distribution_histogram(values, title, xlabel, out_stem):
    fig = plt.figure(figsize=(7.2, 5.2))
    ax = fig.add_subplot(111)
    ax.hist(values, bins=HIST_BINS)
    ax.axvline(float(np.mean(values)), linestyle="--", linewidth=1.5, label=f"Mean = {np.mean(values):.3f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of question pairs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{out_stem}.png", dpi=240, bbox_inches="tight")
    if SAVE_PDF_FIGURES:
        fig.savefig(OUTPUT_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def save_group_boxplot(pair_rows, metric_key, ylabel, out_stem):
    same = [r[metric_key] for r in pair_rows if r["same_answer_label"]]
    different = [r[metric_key] for r in pair_rows if not r["same_answer_label"]]
    fig = plt.figure(figsize=(6.6, 5.2))
    ax = fig.add_subplot(111)
    ax.boxplot([same, different], labels=["Same answer", "Different answer"], showmeans=True)
    ax.set_ylabel(ylabel)
    ax.set_title("Same-image question pairs grouped by answer label")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{out_stem}.png", dpi=240, bbox_inches="tight")
    if SAVE_PDF_FIGURES:
        fig.savefig(OUTPUT_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def save_question_vs_latent_scatter(pair_rows):
    x = [1.0 - r["question_embedding_cosine_similarity"] for r in pair_rows]
    y = [r["zmin_cosine_distance"] for r in pair_rows]
    rho, p = spearman_correlation(x, y)
    fig = plt.figure(figsize=(6.6, 5.4))
    ax = fig.add_subplot(111)
    ax.scatter(x, y, alpha=0.55, s=18)
    title = "Question change vs. minimal-representation change"
    if rho is not None:
        title += f"\nSpearman rho={rho:.3f}, p={p:.3g}"
    ax.set_title(title)
    ax.set_xlabel("Question-embedding cosine distance")
    ax.set_ylabel("Z_min cosine distance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "question_distance_vs_zmin_distance.png", dpi=240, bbox_inches="tight")
    if SAVE_PDF_FIGURES:
        fig.savefig(OUTPUT_DIR / "question_distance_vs_zmin_distance.pdf", bbox_inches="tight")
    plt.close(fig)
    return rho, p


def save_attention_overlay_figure(image_name, row_a, row_b, image_tensor, attn_a, attn_b, metrics, out_path):
    """Save model-input image plus two upsampled attention overlays.

    This is for qualitative inspection only. The displayed image is a robustly
    rescaled version of the network input tensor, not a claim of exact recovery
    of the original radiological intensity window.
    """
    img = image_tensor.detach().cpu().float()
    if img.dim() == 3 and img.size(0) in (1, 3):
        img = img.permute(1, 2, 0)
    img = img.numpy()
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[..., 0]
    lo, hi = np.percentile(img, [1, 99])
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max()) + 1e-8
    img_vis = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)

    n_tokens = int(attn_a.numel())
    side = int(round(math.sqrt(n_tokens)))
    if side * side != n_tokens:
        return

    def upsample(attn):
        m = attn.reshape(1, 1, side, side).float()
        h, w = img_vis.shape[:2]
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        m = m.numpy()
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        return m

    map_a = upsample(attn_a)
    map_b = upsample(attn_b)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_vis, cmap="gray" if img_vis.ndim == 2 else None)
    axes[0].set_title("Same image (model input)")
    axes[0].axis("off")

    axes[1].imshow(img_vis, cmap="gray" if img_vis.ndim == 2 else None)
    axes[1].imshow(map_a, alpha=0.5)
    axes[1].set_title(f"Q1: {row_a['question']}\nAns: {row_a['answer']}", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(img_vis, cmap="gray" if img_vis.ndim == 2 else None)
    axes[2].imshow(map_b, alpha=0.5)
    axes[2].set_title(f"Q2: {row_b['question']}\nAns: {row_b['answer']}", fontsize=9)
    axes[2].axis("off")

    fig.suptitle(f"{image_name} | Zmin dist={metrics['zmin_cosine_distance']:.3f}, "
                 f"Attn JSD={metrics['attention_js_divergence']:.3f}, "
                 f"Top-{TOPK_SOURCE_TOKENS} Jaccard={metrics['topk_attention_jaccard']:.3f}", fontsize=10, )
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def safe_mean(values):
    return float(np.mean(values)) if len(values) else None


def safe_std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if len(values) == 1 else None


def safe_median(values):
    return float(np.median(values)) if len(values) else None


def sanitize_filename(text, max_len=60):
    valid = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_"):
            valid.append(ch)
        else:
            valid.append("_")
    out = "".join(valid)
    while "__" in out:
        out = out.replace("__", "_")
    return out[:max_len].strip("_") or "image"


def extract_source_attention(latent_attention):
    """
    Convert MCSR attention to one source-token distribution per sample.

    Expected common shapes:
      [B, K, 196]
      [B, H, K, 196]  -> average heads

    Then average K learned latents to obtain [B,196].
    For PathVQA K=1 this simply returns the single latent's source attention.
    """
    if latent_attention.dim() == 4:
        latent_attention = latent_attention.mean(dim=1)

    if latent_attention.dim() != 3:
        raise RuntimeError(f"Unexpected latent attention shape: {tuple(latent_attention.shape)}")

    source = latent_attention.mean(dim=1)
    return normalize_attention(source)


def load_mcsr(s4, device):
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find MCSR checkpoint:\n{MCSR_CHECKPOINT}")

    checkpoint = torch.load(str(MCSR_CHECKPOINT), map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected MCSR checkpoint format.")

    if "learner_state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint missing learner_state_dict.")

    num_latents = int(checkpoint.get("num_latents", 1))
    config = checkpoint.get("model_config", {})

    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device)
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False

    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)

    visual_dim_ckpt = int(config.get("visual_dim", visual_dim))
    question_dim_ckpt = int(config.get("question_dim", question_dim))
    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", getattr(s4, "DROPOUT", 0.10)))

    if visual_dim != visual_dim_ckpt:
        raise RuntimeError(f"Visual dimension mismatch: {visual_dim} vs {visual_dim_ckpt}")
    if question_dim != question_dim_ckpt:
        raise RuntimeError(f"Question dimension mismatch: {question_dim} vs {question_dim_ckpt}")

    learner = s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim,
                                                    num_latents=num_latents, num_heads=num_heads, dropout=dropout, ).to(
        device)
    learner.load_state_dict(checkpoint["learner_state_dict"], strict=True)
    learner.eval()
    for p in learner.parameters():
        p.requires_grad = False

    return feature_model, learner, num_latents, visual_dim


# ============================================================
# DATA COLLECTION
# ============================================================

def collect_same_image_question_groups(s4):
    """
    Load the PathVQA TEST binary Yes/No subset used in the project
    and group examples by image_id.

    Only unique question strings are kept within each image.

    PathVQA label mapping:
        NO  -> 0
        YES -> 1
    """

    dataset_dict = s4.load_from_disk(str(s4.PATHVQA_ROOT))

    if "test" not in dataset_dict:
        raise ValueError(f"PathVQA test split not found. "
                         f"Available splits: {list(dataset_dict.keys())}")

    test_base = s4.PathVQADataset(dataset_dict=dataset_dict, split="test", transform=s4.IMAGE_TRANSFORM, )

    test_dataset = s4.IndexedDataset(test_base)

    loader = DataLoader(test_dataset, batch_size=DATA_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                        collate_fn=s4.collate_fn, pin_memory=torch.cuda.is_available(), )

    groups = defaultdict(list)

    for batch in loader:
        batch_size = len(batch["question"])

        for i in range(batch_size):
            image_name = str(batch["image_id"][i])

            label = int(batch["label"][i].view(-1)[0].item())

            answer = ("Yes" if label == 1 else "No")

            dataset_index_value = batch["dataset_index"][i]

            if torch.is_tensor(dataset_index_value):
                dataset_index_value = int(dataset_index_value.item())

            source_index_value = batch["source_index"][i]

            if torch.is_tensor(source_index_value):
                source_index_value = int(source_index_value.item())

            groups[image_name].append({"dataset_index": int(dataset_index_value),

                                       "source_index": int(source_index_value),

                                       "question": str(batch["question"][i]),

                                       "answer": answer,

                                       "label": label,

                                       "image": batch["image"][i].detach().cpu(), })

    # Deduplicate question text within each image.
    deduped = {}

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
            deduped[image_name] = unique_rows

    return (test_dataset, groups, deduped,)


@torch.no_grad()
def encode_same_image_questions(feature_model, learner, rows, device):
    """
    Critically, the exact SAME image tensor is repeated for all questions.
    Therefore any change in Z_min / source-attention is induced by q.
    """
    reference_image = rows[0]["image"]

    # Verify that dataset copies for the same img_name are numerically identical.
    for row in rows[1:]:
        if not torch.allclose(reference_image, row["image"], atol=1e-6, rtol=1e-5):
            raise RuntimeError("Rows with the same img_name produced different image tensors. "
                               "Check PathVQA preprocessing before interpreting question-specificity.")

    questions = [row["question"] for row in rows]
    images = torch.stack([reference_image for _ in questions], dim=0).to(device)

    z_full, q, _ = feature_model.extract(images, questions)

    # z_full should be identical across questions because the image is identical.
    z_reference = z_full[0:1].expand_as(z_full)
    max_full_z_difference = float(torch.max(torch.abs(z_full - z_reference)).item())

    z_min, latent_attention = learner(z_full, q)
    source_attention = extract_source_attention(latent_attention)

    return {"questions": questions, "q": q.detach().cpu(), "z_full": z_full.detach().cpu(),
            "z_min": z_min.detach().cpu(), "source_attention": source_attention.detach().cpu(),
            "max_full_z_difference": max_full_z_difference, }


def save_pair_attention_figure(image_name, row_a, row_b, attn_a, attn_b, metrics, out_path):
    """
    Save the two 14x14 source-attention maps side by side.
    We intentionally visualize the learned MCSR source-attention itself;
    this avoids making assumptions about inverse normalization of the image tensor.
    """
    n_tokens = int(attn_a.numel())
    side = int(round(math.sqrt(n_tokens)))
    if side * side != n_tokens:
        return

    map_a = attn_a.reshape(side, side).numpy()
    map_b = attn_b.reshape(side, side).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(map_a)
    axes[0].set_title(f"Q1: {row_a['question']}\nAnswer: {row_a['answer']}", fontsize=9, )
    axes[0].axis("off")

    axes[1].imshow(map_b)
    axes[1].set_title(f"Q2: {row_b['question']}\nAnswer: {row_b['answer']}", fontsize=9, )
    axes[1].axis("off")

    fig.suptitle(f"Same PathVQA image: {image_name}\n"
                 f"Zmin cosine={metrics['zmin_cosine_similarity']:.4f}, "
                 f"attention cosine={metrics['attention_cosine_similarity']:.4f}, "
                 f"JSD={metrics['attention_js_divergence']:.4f}, "
                 f"Top-{TOPK_SOURCE_TOKENS} Jaccard={metrics['topk_attention_jaccard']:.4f}", fontsize=10, )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    print("\n" + "=" * 110)
    print("CAUSALSPLIT-VQA - PATHVQA QUESTION-SPECIFICITY TEST")
    print("Same image + different questions -> compare Z_min and MCSR source attention")
    print("=" * 110)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nStage-4 script:", STAGE4_SCRIPT)
    print("MCSR checkpoint:", MCSR_CHECKPOINT)

    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find Stage-4 MCSR training script.\n"
                                f"Expected one of:\n" + "\n".join(str(p) for p in STAGE4_CANDIDATES))

    s4 = load_python_module("causalsplit_stage4_pathvqa", STAGE4_SCRIPT)

    print("PathVQA root:", s4.PATHVQA_ROOT)

    print("\nLoading PathVQA TEST binary Yes/No subset and finding images with multiple unique questions...")
    test_dataset, all_groups, multi_groups = collect_same_image_question_groups(s4)

    total_unique_images = len(all_groups)
    eligible_images = len(multi_groups)
    question_counts = [len(v) for v in multi_groups.values()]

    print("Test QA samples:", len(test_dataset))
    print("Unique test images:", total_unique_images)
    print("Images with >=2 unique questions:", eligible_images)
    if question_counts:
        print("Mean questions per eligible image:", np.mean(question_counts))
        print("Max questions for one eligible image:", max(question_counts))

    if eligible_images == 0:
        raise RuntimeError("No same-image/multiple-question groups were found in the PathVQA TEST Yes/No subset.")

    print("\nLoading frozen feature model and trained MCSR...")
    feature_model, learner, num_latents, visual_dim = load_mcsr(s4, device)
    print("Loaded K:", num_latents)
    print("Visual dim:", visual_dim)

    pair_rows = []
    image_rows = []
    qualitative_candidates = []

    full_z_max_differences = []

    print("\nRunning question-specificity analysis...")

    for image_idx, (image_name, rows) in enumerate(sorted(multi_groups.items())):
        encoded = encode_same_image_questions(feature_model, learner, rows, device)
        z_min = encoded["z_min"]
        source_attention = encoded["source_attention"]

        full_z_max_differences.append(encoded["max_full_z_difference"])

        pair_indices = list(combinations(range(len(rows)), 2))
        if MAX_PAIRS_PER_IMAGE is not None and len(pair_indices) > MAX_PAIRS_PER_IMAGE:
            rng = random.Random(SEED + image_idx)
            pair_indices = rng.sample(pair_indices, MAX_PAIRS_PER_IMAGE)

        this_image_metrics = []

        for i, j in pair_indices:
            za = z_min[i]
            zb = z_min[j]
            aa = source_attention[i]
            ab = source_attention[j]

            z_cos = cosine_similarity_1d(za, zb)
            z_dist = 1.0 - z_cos
            a_cos = cosine_similarity_1d(aa, ab)
            a_dist = 1.0 - a_cos
            a_js = js_divergence_1d(aa, ab)
            jacc = topk_jaccard(aa, ab, TOPK_SOURCE_TOKENS)

            q_cos = cosine_similarity_1d(encoded["q"][i], encoded["q"][j])

            metric = {"image_id": image_name, "dataset_index_q1": rows[i]["dataset_index"],
                      "dataset_index_q2": rows[j]["dataset_index"], "question_1": rows[i]["question"],
                      "question_2": rows[j]["question"], "answer_1": rows[i]["answer"], "answer_2": rows[j]["answer"],
                      "label_1": rows[i]["label"], "label_2": rows[j]["label"],
                      "same_answer_label": bool(rows[i]["label"] == rows[j]["label"]),
                      "question_embedding_cosine_similarity": q_cos, "zmin_cosine_similarity": z_cos,
                      "zmin_cosine_distance": z_dist, "attention_cosine_similarity": a_cos,
                      "attention_cosine_distance": a_dist, "attention_js_divergence": a_js,
                      "topk_attention_jaccard": jacc,
                      "max_full_z_difference_same_image": encoded["max_full_z_difference"], }

            pair_rows.append(metric)
            this_image_metrics.append(metric)

            # High JSD gives visually useful examples of changing source attention.
            qualitative_candidates.append((a_js, image_name, rows[i], rows[j], rows[0]["image"], aa, ab, metric))

        if this_image_metrics:
            image_rows.append({"image_id": image_name, "num_questions": len(rows), "num_pairs": len(this_image_metrics),
                               "mean_zmin_cosine_similarity": safe_mean(
                                   [x["zmin_cosine_similarity"] for x in this_image_metrics]),
                               "mean_zmin_cosine_distance": safe_mean(
                                   [x["zmin_cosine_distance"] for x in this_image_metrics]),
                               "mean_attention_cosine_similarity": safe_mean(
                                   [x["attention_cosine_similarity"] for x in this_image_metrics]),
                               "mean_attention_js_divergence": safe_mean(
                                   [x["attention_js_divergence"] for x in this_image_metrics]),
                               "mean_topk_attention_jaccard": safe_mean(
                                   [x["topk_attention_jaccard"] for x in this_image_metrics]),
                               "max_full_z_difference_same_image": encoded["max_full_z_difference"], })

    if not pair_rows:
        raise RuntimeError("No valid same-image/different-question pairs were produced.")

    z_cos_values = [r["zmin_cosine_similarity"] for r in pair_rows]
    z_dist_values = [r["zmin_cosine_distance"] for r in pair_rows]
    attn_cos_values = [r["attention_cosine_similarity"] for r in pair_rows]
    attn_dist_values = [r["attention_cosine_distance"] for r in pair_rows]
    js_values = [r["attention_js_divergence"] for r in pair_rows]
    jacc_values = [r["topk_attention_jaccard"] for r in pair_rows]
    q_cos_values = [r["question_embedding_cosine_similarity"] for r in pair_rows]

    same_answer_pairs = [r for r in pair_rows if r["same_answer_label"]]
    different_answer_pairs = [r for r in pair_rows if not r["same_answer_label"]]

    metric_keys = ["zmin_cosine_distance", "attention_cosine_distance", "attention_js_divergence",
                   "topk_attention_jaccard", ]
    overall_cluster_ci = {key: cluster_bootstrap_mean_ci(pair_rows, key, seed=BOOTSTRAP_SEED + idx) for idx, key in
                          enumerate(metric_keys)}

    group_stats = {}
    for idx, key in enumerate(metric_keys):
        diffs, details = image_level_group_difference(pair_rows, key)
        group_stats[key] = {"comparison": "different-answer minus same-answer",
                            "num_images_with_both_pair_types": int(len(diffs)),
                            "mean_image_level_difference": float(diffs.mean()) if len(diffs) else None,
                            "ci95_image_bootstrap": bootstrap_ci_1sample(diffs, seed=BOOTSTRAP_SEED + 100 + idx),
                            "sign_flip_permutation_p": sign_flip_permutation_pvalue(diffs, seed=PERMUTATION_SEED + idx),
                            "wilcoxon_signed_rank_p": wilcoxon_zero_pvalue(diffs),
                            "pair_level_mann_whitney_p_descriptive_only": mannwhitney_pvalue(
                                [r[key] for r in same_answer_pairs], [r[key] for r in different_answer_pairs], ), }

    q_dist_values = [1.0 - r["question_embedding_cosine_similarity"] for r in pair_rows]
    rho_q_z, p_q_z = spearman_correlation(q_dist_values, z_dist_values)
    rho_q_attn, p_q_attn = spearman_correlation(q_dist_values, attn_dist_values)

    summary = {"experiment": "PathVQA same-image different-question MCSR question-specificity", "dataset": "PathVQA",
               "task": "binary_yes_no", "evaluation_split": "test", "num_latents": num_latents,
               "visual_dim": visual_dim, "num_original_visual_tokens": int(getattr(s4, "NUM_VISUAL_TOKENS", 196)),
               "topk_source_tokens_for_overlap": TOPK_SOURCE_TOKENS, "test_qa_samples": len(test_dataset),
               "unique_test_images": total_unique_images, "eligible_same_image_multi_question_images": eligible_images,
               "total_question_pairs": len(pair_rows), "same_answer_label_pairs": len(same_answer_pairs),
               "different_answer_label_pairs": len(different_answer_pairs), "same_image_full_Z_sanity": {
            "max_absolute_difference_over_all_groups": float(
                max(full_z_max_differences)) if full_z_max_differences else None,
            "mean_max_absolute_difference": safe_mean(full_z_max_differences),
            "interpretation": "Should be approximately zero because the exact same image tensor is used for all questions.", },
               "all_same_image_different_question_pairs": {
                   "question_embedding_cosine_similarity_mean": safe_mean(q_cos_values),
                   "question_embedding_cosine_similarity_std": safe_std(q_cos_values),
                   "zmin_cosine_similarity_mean": safe_mean(z_cos_values),
                   "zmin_cosine_similarity_std": safe_std(z_cos_values),
                   "zmin_cosine_similarity_median": safe_median(z_cos_values),
                   "zmin_cosine_distance_mean": safe_mean(z_dist_values),
                   "zmin_cosine_distance_std": safe_std(z_dist_values),
                   "attention_cosine_similarity_mean": safe_mean(attn_cos_values),
                   "attention_cosine_similarity_std": safe_std(attn_cos_values),
                   "attention_cosine_distance_mean": safe_mean(attn_dist_values),
                   "attention_cosine_distance_std": safe_std(attn_dist_values),
                   "attention_js_divergence_mean": safe_mean(js_values),
                   "attention_js_divergence_std": safe_std(js_values),
                   "attention_js_divergence_median": safe_median(js_values),
                   "topk_attention_jaccard_mean": safe_mean(jacc_values),
                   "topk_attention_jaccard_std": safe_std(jacc_values), },
               "same_answer_label_pairs": {"n": len(same_answer_pairs), "zmin_cosine_distance_mean": safe_mean(
                   [r["zmin_cosine_distance"] for r in same_answer_pairs]), "attention_js_divergence_mean": safe_mean(
                   [r["attention_js_divergence"] for r in same_answer_pairs]), "topk_attention_jaccard_mean": safe_mean(
                   [r["topk_attention_jaccard"] for r in same_answer_pairs]), },
               "different_answer_label_pairs": {"n": len(different_answer_pairs),
                                                "zmin_cosine_distance_mean": safe_mean(
                                                    [r["zmin_cosine_distance"] for r in different_answer_pairs]),
                                                "attention_js_divergence_mean": safe_mean(
                                                    [r["attention_js_divergence"] for r in different_answer_pairs]),
                                                "topk_attention_jaccard_mean": safe_mean(
                                                    [r["topk_attention_jaccard"] for r in different_answer_pairs]), },
               "statistical_analysis": {
                   "note": "Primary confidence intervals resample images (clusters), not individual question pairs, because pairs sharing an image are dependent.",
                   "overall_image_cluster_bootstrap_ci95": overall_cluster_ci,
                   "different_vs_same_answer_image_level_tests": group_stats,
                   "question_change_correlations_pair_level_descriptive": {
                       "question_cosine_distance_vs_zmin_cosine_distance": {"spearman_rho": rho_q_z,
                                                                            "p_value": p_q_z, },
                       "question_cosine_distance_vs_attention_cosine_distance": {"spearman_rho": rho_q_attn,
                                                                                 "p_value": p_q_attn, }, }, }, }

    with open(PAIR_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)

    with open(IMAGE_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(image_rows)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    qualitative_candidates.sort(key=lambda x: x[0], reverse=True)
    selected = qualitative_candidates[:min(NUM_VISUAL_EXAMPLES, len(qualitative_candidates))]

    for rank, (_, image_name, row_a, row_b, image_tensor, aa, ab, metric) in enumerate(selected, start=1):
        stem = f"{rank:02d}_{sanitize_filename(image_name)}"
        save_pair_attention_figure(image_name=image_name, row_a=row_a, row_b=row_b, attn_a=aa, attn_b=ab,
                                   metrics=metric, out_path=EXAMPLES_DIR / f"{stem}_maps.png", )
        save_attention_overlay_figure(image_name=image_name, row_a=row_a, row_b=row_b, image_tensor=image_tensor,
                                      attn_a=aa, attn_b=ab, metrics=metric,
                                      out_path=EXAMPLES_DIR / f"{stem}_overlay.png", )

    save_distribution_histogram(z_dist_values, "Distribution of same-image, different-question Z_min changes",
                                "Z_min cosine distance", "distribution_zmin_cosine_distance", )
    save_distribution_histogram(js_values, "Distribution of question-dependent source-attention changes",
                                "Source-attention Jensen-Shannon divergence", "distribution_attention_jsd", )
    save_distribution_histogram(jacc_values, f"Distribution of Top-{TOPK_SOURCE_TOKENS} source-attention overlap",
                                f"Top-{TOPK_SOURCE_TOKENS} Jaccard overlap", "distribution_topk_attention_jaccard", )
    save_group_boxplot(pair_rows, "zmin_cosine_distance", "Z_min cosine distance",
                       "same_vs_different_answer_zmin_boxplot", )
    save_group_boxplot(pair_rows, "attention_js_divergence", "Source-attention JSD",
                       "same_vs_different_answer_attention_jsd_boxplot", )
    save_question_vs_latent_scatter(pair_rows)

    agg = summary["all_same_image_different_question_pairs"]
    print("\n" + "-" * 110)
    print("QUESTION-SPECIFICITY RESULTS")
    print("-" * 110)
    print(f"Eligible images with >=2 questions : {eligible_images}")
    print(f"Same-image question pairs          : {len(pair_rows)}")
    print(f"MCSR latent budget K               : {num_latents}")
    print(f"Max Full-Z difference sanity check : {summary['same_image_full_Z_sanity']['max_absolute_difference_over_all_groups']:.8e}")
    print()
    print(f"Mean question-embedding cosine sim : {agg['question_embedding_cosine_similarity_mean']:.6f}")
    print(f"Mean Z_min cosine similarity       : {agg['zmin_cosine_similarity_mean']:.6f}")
    print(f"Mean Z_min cosine distance         : {agg['zmin_cosine_distance_mean']:.6f}")
    print(f"Mean source-attention cosine sim   : {agg['attention_cosine_similarity_mean']:.6f}")
    print(f"Mean source-attention cosine dist  : {agg['attention_cosine_distance_mean']:.6f}")
    print(f"Mean source-attention JSD          : {agg['attention_js_divergence_mean']:.6f}")
    print(f"Mean Top-{TOPK_SOURCE_TOKENS} attention Jaccard      : {agg['topk_attention_jaccard_mean']:.6f}")
    print("\nSame-answer-label question pairs:")
    print(json.dumps(summary["same_answer_label_pairs"], indent=2))
    print("\nDifferent-answer-label question pairs:")
    print(json.dumps(summary["different_answer_label_pairs"], indent=2))

    print("\n" + "-" * 110)
    print("STATISTICAL ANALYSIS (PRIMARY CIs RESAMPLE IMAGES, NOT INDIVIDUAL PAIRS)")
    print("-" * 110)
    for key in metric_keys:
        stat = overall_cluster_ci[key]
        print(f"{key:34s} mean={stat['mean']:.6f}  95% cluster-bootstrap CI=[{stat['ci95'][0]:.6f}, {stat['ci95'][1]:.6f}]")

    print("\nDifferent-answer vs same-answer (paired at IMAGE level):")
    for key in metric_keys:
        stat = group_stats[key]
        ci = stat["ci95_image_bootstrap"]
        print(f"{key:34s} diff={stat['mean_image_level_difference']:+.6f}  "
              f"95% CI=[{ci[0]:+.6f}, {ci[1]:+.6f}]  "
              f"perm-p={stat['sign_flip_permutation_p']:.6g}  "
              f"Wilcoxon-p={stat['wilcoxon_signed_rank_p']}  "
              f"n_images={stat['num_images_with_both_pair_types']}")

    print("\nQuestion-change correlations (descriptive, pair level):")
    print(f"  q cosine distance vs Z_min cosine distance       : rho={rho_q_z}, p={p_q_z}")
    print(f"  q cosine distance vs attention cosine distance   : rho={rho_q_attn}, p={p_q_attn}")

    print("\nInterpretation guide:")
    print("  1) Full-Z difference should be ~0: the visual input is identical.")
    print("  2) Z_min cosine distance > 0 means the learned latent changes when q changes.")
    print("  3) Attention JSD > 0 / cosine distance > 0 means MCSR changes which source patches it emphasizes.")
    print("  4) Lower Top-k Jaccard means the most emphasized source patches differ more across questions.")
    print("  5) Do NOT use a universal threshold such as 'cosine < 0.9 proves question specificity'.")
    print("     Report the measured distributions and qualitative attention-map changes.")

    print("\nFiles saved:")
    print(" Summary JSON :", SUMMARY_PATH)
    print(" Pair CSV     :", PAIR_CSV_PATH)
    print(" Per-image CSV:", IMAGE_CSV_PATH)
    print(" Examples     :", EXAMPLES_DIR)
    print(" Figures      :", OUTPUT_DIR)
    print("=" * 110 + "\n")

if __name__ == "__main__":
    main()
