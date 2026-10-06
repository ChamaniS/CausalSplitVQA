import sys
import math
import json
import random
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder

SLAKE_ROOT = r"C:\Users\csj5\Projects\Data\Slake\SLAKE"
PROXY_MODEL_PATH = PROJECT_ROOT / "proxy_attention_best.pth"
GROUNDING_MODEL_PATH = (PROJECT_ROOT / "grounding_question_specific_enhanced.pth")
OUTPUT_DIR = PROJECT_ROOT / "step5_minimal_representation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = (OUTPUT_DIR / "minimal_representation_best.pth")
RESULTS_FILE = (OUTPUT_DIR / "minimal_representation_results.json")
TRAIN_SIGNAL_CACHE = (OUTPUT_DIR / "train_counterfactual_signal_cache.pt")
VAL_SIGNAL_CACHE = (OUTPUT_DIR / "val_counterfactual_signal_cache.pt")

GRID_SIZE = 14
NUM_VISUAL_TOKENS = GRID_SIZE * GRID_SIZE  # 196
NUM_CLASSES = 2
GROUP_SIZE = 3
GROUP_STRIDE = 2
TARGET_GROUNDING_FRACTION = 0.25
CONTROL_GROUNDING_FRACTION = 0.25
BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 60
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 12

LAMBDA_VQA = 1.0
LAMBDA_SUFF = 1.0
LAMBDA_MIN_FINAL = 0.15
MINIMALITY_WARMUP_EPOCHS = 10
LAMBDA_GUIDANCE = 0.10
GUIDANCE_WEIGHT_GROUNDING = 0.30
GUIDANCE_WEIGHT_ATTENTION = 0.20
GUIDANCE_WEIGHT_CAUSAL = 0.50
INITIAL_TEMPERATURE = 1.0
FINAL_TEMPERATURE = 0.35
MASK_THRESHOLD = 0.50
ENSURE_AT_LEAST_ONE_TOKEN = True

BEST_SCORE_AGREEMENT_WEIGHT = 0.20
BEST_SCORE_SPARSITY_WEIGHT = 0.10
MAX_ALLOWED_ACCURACY_DROP = 0.03
MIN_CHECKPOINT_AGREEMENT = 0.90
MIN_CHECKPOINT_REDUCTION = 0.80

CAUSAL_MARGIN_SCORE_WEIGHT = 1.0
CAUSAL_EVAL_CORRECT_FULL_ONLY = True
SEED = 42
EPS = 1e-8

FORCE_REBUILD_SIGNAL_CACHE = False

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def collate(batch):
    return {"image": torch.stack([sample["image"] for sample in batch]),
            "question": [sample["question"] for sample in batch], "answer": [sample["answer"] for sample in batch],
            "label": torch.stack([sample["label"] for sample in batch]),
            "img_name": [sample["img_name"] for sample in batch], }

def keep_patch_tokens_only(x):
    if x.dim() != 3:
        raise RuntimeError(f"Expected [B,N,D], got {tuple(x.shape)}")
    if x.size(1) == NUM_VISUAL_TOKENS:
        return x
    if x.size(1) == NUM_VISUAL_TOKENS + 1:
        return x[:, 1:, :]
    raise RuntimeError(f"Expected 196 or 197 ViT tokens, got {x.size(1)}")

class EnhancedQuestionGuidedGrounding(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, dropout=0.10, ):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.question_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim, ), nn.Sigmoid(), )
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim // 2, 1, ), )
    def forward(self, visual_tokens, question_embedding, ):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        q_exp = q.unsqueeze(1)
        gate = self.question_gate(q).unsqueeze(1)
        gated_v = v * gate
        fused = torch.cat([gated_v, q_exp.expand_as(gated_v), gated_v * q_exp, torch.abs(gated_v - q_exp), ], dim=-1, )
        logits = self.fusion(fused).squeeze(-1)
        return torch.sigmoid(logits)

class FrozenFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        print("Loading pretrained ViT-S/16...")
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, )
        print("Loading DistilBERT from Hugging Face/cache...")
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        self.grounder = (
            EnhancedQuestionGuidedGrounding(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                                            hidden_dim=256, dropout=0.10, ))
    @torch.no_grad()
    def extract(self, images, questions, ):
        z = keep_patch_tokens_only(self.vision_encoder(images))
        q = self.question_encoder(questions, images.device, )
        g = self.grounder(z, q, )
        if z.size(1) != NUM_VISUAL_TOKENS:
            raise RuntimeError(f"Expected 196 visual tokens, got {z.shape}")
        return z, q, g

class QuestionConditionedProxy(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(0.10),
                                        nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(0.10),
                                        nn.Linear(hidden_dim // 2, num_classes, ), )
    def forward(self, visual_tokens, question_embedding, return_attention=False, ):
        v = self.visual_norm(self.visual_projection(visual_tokens))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(-1)
        scores = (scores / math.sqrt(self.hidden_dim))
        attention = F.softmax(scores, dim=1, )
        attended_visual = (attention.unsqueeze(-1) * v).sum(1)
        interaction = (attended_visual * q)
        fused = torch.cat([attended_visual, q, interaction, ], dim=-1, )
        logits = self.classifier(fused)
        if return_attention:
            return logits, attention
        return logits

class MinimalCausalRepresentationSelector(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=192, dropout=0.10, ):
        super().__init__()
        self.visual_projection = nn.Sequential(nn.Linear(visual_dim, hidden_dim, ), nn.LayerNorm(hidden_dim),
                                               nn.GELU(), )
        self.question_projection = nn.Sequential(nn.Linear(question_dim, hidden_dim, ), nn.LayerNorm(hidden_dim),
                                                 nn.GELU(), )
        # We concatenate:
        #   v
        #   q
        #   v*q
        #   |v-q|
        #   grounding
        #   attention
        #   causal evidence
        fusion_dim = (hidden_dim * 4 + 3)
        self.selector = nn.Sequential(nn.Linear(fusion_dim, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden_dim // 2, 1, ), )
        # Initial bias slightly favors retention so training does
        # not begin with an almost-empty representation.
        nn.init.constant_(self.selector[-1].bias, 1.0, )
    def forward(self, visual_tokens, question_embedding, grounding, attention, causal_evidence, ):
        v = self.visual_projection(visual_tokens)
        q = self.question_projection(question_embedding).unsqueeze(1)
        q_rep = q.expand_as(v)
        features = torch.cat(
            [v, q_rep, v * q_rep, torch.abs(v - q_rep), grounding.unsqueeze(-1), attention.unsqueeze(-1),
             causal_evidence.unsqueeze(-1), ], dim=-1, )
        logits = self.selector(features).squeeze(-1)
        return logits

def normalize_per_sample(x, ):
    minimum = x.min(dim=1, keepdim=True, ).values
    maximum = x.max(dim=1, keepdim=True, ).values
    return (x - minimum) / (maximum - minimum + EPS)

def build_overlapping_groups():
    groups = []
    for r0 in range(0, GRID_SIZE, GROUP_STRIDE, ):
        for c0 in range(0, GRID_SIZE, GROUP_STRIDE, ):
            group = []
            for r in range(r0, min(r0 + GROUP_SIZE, GRID_SIZE, ), ):
                for c in range(c0, min(c0 + GROUP_SIZE, GRID_SIZE, ), ):
                    group.append(r * GRID_SIZE + c)
            if group:
                groups.append(group)
    return groups

def group_grounding_scores(grounding, groups, ):
    values = []
    for group in groups:
        idx = torch.tensor(group, dtype=torch.long, device=grounding.device, )
        values.append(grounding[idx].mean())
    return torch.stack(values)

def fraction_ids(values, fraction, largest, ):
    k = max(1, int(math.ceil(values.numel() * fraction)), )
    return torch.topk(values, k=k, largest=largest, ).indices

def compute_neutral_token(z, grounding, ):
    # Mean of the lowest-grounding half.
    k = max(1, z.size(0) // 2, )
    low_idx = torch.topk(grounding, k=k, largest=False, ).indices
    return z[low_idx].mean(dim=0, keepdim=True, )

def create_cf_batch(z, groups, neutral, ):
    cf_batch = (z.unsqueeze(0).repeat(len(groups), 1, 1, ))
    for gid, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=z.device, )
        cf_batch[gid, idx,] = neutral
    return cf_batch

def aggregate_group_signal_to_tokens(group_signal, groups, ):
    token_sum = torch.zeros(NUM_VISUAL_TOKENS, dtype=group_signal.dtype, device=group_signal.device, )
    token_count = torch.zeros(NUM_VISUAL_TOKENS, dtype=group_signal.dtype, device=group_signal.device, )
    for gid, group in enumerate(groups):
        idx = torch.tensor(group, dtype=torch.long, device=group_signal.device, )
        token_sum[idx] += group_signal[gid]
        token_count[idx] += 1.0
    return (token_sum / token_count.clamp_min(1.0))

@torch.no_grad()
def compute_one_sample_signals(z, q, grounding, proxy, groups, ):
    """
    Returns:
        attention          [196]
        causal_evidence    [196], normalized to [0,1]
    Counterfactual evidence:
        E_j = max(0, Delta_j - mean(low-grounding Delta))
    """
    original_logits, attention_b = proxy(z.unsqueeze(0), q.unsqueeze(0), return_attention=True, )
    original_prob = F.softmax(original_logits, dim=-1, )[0]
    original_class = int(original_prob.argmax().item())
    original_confidence = (original_prob[original_class])
    neutral = compute_neutral_token(z, grounding, )
    cf_z = create_cf_batch(z, groups, neutral, )
    cf_q = (q.unsqueeze(0).repeat(len(groups), 1, ))
    cf_logits = proxy(cf_z, cf_q, return_attention=False, )
    cf_prob = F.softmax(cf_logits, dim=-1, )
    group_effect = torch.abs(original_confidence - cf_prob[:, original_class])
    group_grounding = (group_grounding_scores(grounding, groups, ))
    low_ids = fraction_ids(group_grounding, CONTROL_GROUNDING_FRACTION, largest=False, )
    control_reference = (group_effect[low_ids].mean())
    corrected_effect = torch.clamp(group_effect - control_reference, min=0.0, )
    token_evidence = (aggregate_group_signal_to_tokens(corrected_effect, groups, ))
    # Per-sample normalization.
    token_evidence = (token_evidence - token_evidence.min()) / (token_evidence.max() - token_evidence.min() + EPS)
    attention = attention_b[0]
    return (attention, token_evidence,)


@torch.no_grad()
def build_signal_cache(dataset, feature_model, proxy, device, cache_path, split_name, ):
    print("\n" + "=" * 72)
    print(f"BUILDING {split_name.upper()} "
          f"COUNTERFACTUAL SIGNAL CACHE")
    print("=" * 72)
    groups = build_overlapping_groups()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate, )
    grounding_all = []
    attention_all = []
    causal_all = []
    labels_all = []
    img_names = []
    questions = []
    for index, batch in enumerate(loader):
        images = batch["image"].to(device)
        z_b, q_b, g_b = (feature_model.extract(images, batch["question"], ))
        z = z_b[0]
        q = q_b[0]
        grounding = g_b[0]
        attention, causal = (compute_one_sample_signals(z, q, grounding, proxy, groups, ))
        grounding_all.append(grounding.detach().cpu())
        attention_all.append(attention.detach().cpu())
        causal_all.append(causal.detach().cpu())
        labels_all.append(batch["label"][0].detach().cpu())
        img_names.append(batch["img_name"][0])
        questions.append(batch["question"][0])
        if ((index + 1) % 100 == 0 or (index + 1) == len(dataset)):
            print(f"  cached "
                  f"{index + 1}/"
                  f"{len(dataset)}")
    cache = {"split": split_name, "num_samples": len(dataset),
             "grounding": torch.stack(grounding_all).float(),
             "attention": torch.stack(attention_all).float(),
             "causal": torch.stack(causal_all).float(),
             "labels": torch.stack(labels_all).long(),
             "img_names": img_names, "questions": questions, }
    torch.save(cache, cache_path, )
    print("Saved cache:", cache_path, )
    print("Grounding:", tuple(cache["grounding"].shape))
    print("Attention:", tuple(cache["attention"].shape))
    print("Causal:", tuple(cache["causal"].shape))
    return cache

def load_or_build_signal_cache(dataset, feature_model, proxy, device, cache_path, split_name, ):
    if (cache_path.exists() and not FORCE_REBUILD_SIGNAL_CACHE):
        print(f"\nLoading cached {split_name} "
              f"counterfactual signals:")
        print(cache_path)
        cache = torch.load(cache_path, map_location="cpu", )
        if (int(cache["num_samples"]) != len(dataset)):
            print("Cache size does not match dataset; "
                  "rebuilding.")
        else:
            return cache
    return build_signal_cache(dataset, feature_model, proxy, device, cache_path, split_name, )


def get_cached_signals(cache, indices, device, ):
    idx = torch.tensor(indices, dtype=torch.long, )
    grounding = cache["grounding"][idx].to(device)
    attention = cache["attention"][idx].to(device)
    causal = cache["causal"][idx].to(device)
    return (grounding, attention, causal,)


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, ):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, index, ):
        sample = self.dataset[index]
        sample = dict(sample)
        sample["_dataset_index"] = index
        return sample
def indexed_collate(batch):
    out = collate(batch)
    out["dataset_index"] = [int(sample["_dataset_index"]) for sample in batch]
    return out


def temperature_for_epoch(epoch, ):
    if NUM_EPOCHS <= 1:
        return FINAL_TEMPERATURE
    progress = (epoch - 1) / (NUM_EPOCHS - 1)
    # Exponential interpolation.
    ratio = (FINAL_TEMPERATURE / INITIAL_TEMPERATURE)
    return (INITIAL_TEMPERATURE * (ratio ** progress))
def minimality_lambda_for_epoch(epoch, ):
    if MINIMALITY_WARMUP_EPOCHS <= 0:
        return LAMBDA_MIN_FINAL
    progress = min(1.0, epoch / float(MINIMALITY_WARMUP_EPOCHS), )
    return (LAMBDA_MIN_FINAL * progress)


def sample_straight_through_mask(gate_logits, temperature, ):
    """
    Training:
      sample soft Binary-Concrete probabilities, then use a
      straight-through hard gate in the forward pass.
    Gradients flow through the soft probabilities.
    """
    u = torch.rand_like(gate_logits).clamp(EPS, 1.0 - EPS, )
    logistic_noise = torch.log(u) - torch.log(1.0 - u)
    soft = torch.sigmoid((gate_logits + logistic_noise) / temperature)
    hard = (soft >= 0.5).float()
    straight_through = (hard + soft - soft.detach())
    return (straight_through, soft,)
def deterministic_mask(gate_logits, ):
    probabilities = torch.sigmoid(gate_logits)
    hard = (probabilities >= MASK_THRESHOLD).float()
    if ENSURE_AT_LEAST_ONE_TOKEN:
        empty = (hard.sum(dim=1) == 0)
        if empty.any():
            rows = torch.where(empty)[0]
            best_idx = probabilities[rows].argmax(dim=1)
            hard[rows, best_idx,] = 1.0
    return (hard, probabilities,)


def compute_neutral_batch(visual_tokens, grounding, ):
    """
    For each sample, compute one neutral token from the lowest
    half of grounding scores.
    """
    batch_neutral = []
    for b in range(visual_tokens.size(0)):
        neutral = compute_neutral_token(visual_tokens[b], grounding[b], )
        batch_neutral.append(neutral)
    return torch.stack(batch_neutral, dim=0, )
def apply_token_mask(visual_tokens, mask, grounding, ):
    """
    Fixed-shape training representation:
        Z_min = m * Z + (1-m) * neutral
    This lets the frozen proxy receive its expected 196-token
    tensor while the original information of non-selected tokens
    is removed.
    Later, at the actual split point, selected tokens can be
    physically packed/transmitted instead of sending neutral
    placeholders.
    """
    neutral = compute_neutral_batch(visual_tokens, grounding, )
    return (mask.unsqueeze(-1) * visual_tokens + (1.0 - mask.unsqueeze(-1)) * neutral)


def distillation_kl(student_logits, teacher_logits, temperature=1.0, ):
    teacher_prob = F.softmax(teacher_logits / temperature, dim=-1, )
    student_log_prob = F.log_softmax(student_logits / temperature, dim=-1, )
    return (F.kl_div(student_log_prob, teacher_prob, reduction="batchmean", ) * (temperature ** 2))


def build_guidance_target(grounding, attention, causal, ):
    g = normalize_per_sample(grounding)
    a = normalize_per_sample(attention)
    e = normalize_per_sample(causal)
    target = (GUIDANCE_WEIGHT_GROUNDING * g + GUIDANCE_WEIGHT_ATTENTION * a + GUIDANCE_WEIGHT_CAUSAL * e)
    return target.clamp(0.0, 1.0, )

def guidance_drop_penalty(selector_prob, guidance_target, ):
    """
    Penalize dropping tokens that have high causal/question
    evidence. This guides the learned mask without directly
    imposing a fixed rank or a fixed number of tokens.
    """
    return ((1.0 - selector_prob) * guidance_target).mean()


def train_one_epoch(selector, feature_model, proxy, loader, signal_cache, optimizer, device, epoch, ):
    selector.train()
    temperature = temperature_for_epoch(epoch)
    lambda_min = (minimality_lambda_for_epoch(epoch))
    totals = {"n": 0, "loss": 0.0, "vqa": 0.0, "suff": 0.0, "min": 0.0, "guide": 0.0, "correct": 0, "agreement": 0,
              "soft_fraction": 0.0, "hard_fraction": 0.0, }
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].long().view(-1).to(device)
        indices = batch["dataset_index"]
        with torch.no_grad():
            z, q, _ = (feature_model.extract(images, batch["question"], ))
            full_logits, _ = proxy(z, q, return_attention=True, )
        (grounding, attention, causal,) = get_cached_signals(signal_cache, indices, device, )
        gate_logits = selector(z, q, grounding, attention, causal, )
        (mask_st, selector_prob,) = (sample_straight_through_mask(gate_logits, temperature, ))
        z_min = apply_token_mask(z, mask_st, grounding, )
        minimal_logits = proxy(z_min, q, return_attention=False, )
        loss_vqa = F.cross_entropy(minimal_logits, labels, )
        loss_suff = distillation_kl(minimal_logits, full_logits.detach(), )
        loss_min = (selector_prob.mean())
        guidance_target = (build_guidance_target(grounding, attention, causal, ))
        loss_guide = (guidance_drop_penalty(selector_prob, guidance_target, ))
        loss = (LAMBDA_VQA * loss_vqa + LAMBDA_SUFF * loss_suff + lambda_min * loss_min + LAMBDA_GUIDANCE * loss_guide)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(selector.parameters(), max_norm=5.0, )
        optimizer.step()
        batch_size = labels.size(0)
        pred = minimal_logits.argmax(dim=-1)
        full_pred = full_logits.argmax(dim=-1)
        hard_fraction = (mask_st.detach().mean().item())
        totals["n"] += batch_size
        totals["loss"] += (loss.item() * batch_size)
        totals["vqa"] += (loss_vqa.item() * batch_size)
        totals["suff"] += (loss_suff.item() * batch_size)
        totals["min"] += (loss_min.item() * batch_size)
        totals["guide"] += (loss_guide.item() * batch_size)
        totals["correct"] += int((pred == labels).sum().item())
        totals["agreement"] += int((pred == full_pred).sum().item())
        totals["soft_fraction"] += (selector_prob.detach().mean().item() * batch_size)
        totals["hard_fraction"] += (hard_fraction * batch_size)
    n = totals["n"]
    return {"loss": totals["loss"] / n, "vqa_loss": totals["vqa"] / n, "sufficiency_loss": totals["suff"] / n,
            "minimality_loss": totals["min"] / n, "guidance_loss": totals["guide"] / n,
            "accuracy": totals["correct"] / n, "agreement": totals["agreement"] / n,
            "soft_token_fraction": (totals["soft_fraction"] / n), "hard_token_fraction": (totals["hard_fraction"] / n),
            "temperature": temperature, "lambda_min": lambda_min, }

def apply_removed_token_mask(visual_tokens, remove_mask, grounding, ):
    """
    Remove tokens marked by remove_mask while keeping the tensor shape.
        Z_without_S = (1-remove_mask) * Z + remove_mask * neutral
    """
    neutral = compute_neutral_batch(visual_tokens, grounding, )
    return ((1.0 - remove_mask.unsqueeze(-1)) * visual_tokens + remove_mask.unsqueeze(-1) * neutral)

def build_matched_control_masks(selector_prob, selected_mask, dataset_indices, ):
    """
    Create SAME-SIZE controls for every sample:
      1) deterministic random token removal
      2) lowest-selector-score token removal
    k is exactly the number of tokens selected by the learned selector.
    """
    batch_size, num_tokens = selector_prob.shape
    device = selector_prob.device
    random_masks = torch.zeros(batch_size, num_tokens, dtype=selector_prob.dtype, device=device, )
    low_masks = torch.zeros_like(random_masks)
    selected_hard = (selected_mask.detach() >= 0.5)
    prob_detached = selector_prob.detach()
    for b in range(batch_size):
        k = int(selected_hard[b].sum().item())
        k = max(1, min(k, num_tokens), )
        low_idx = torch.topk(prob_detached[b], k=k, largest=False, ).indices
        low_masks[b, low_idx,] = 1.0
        # Dataset-index-specific seed makes the random baseline
        # identical across validation epochs.
        sample_index = int(dataset_indices[b])
        generator = torch.Generator(device='cpu')
        generator.manual_seed(SEED + 1000003 * sample_index)
        rand_idx = torch.randperm(num_tokens, generator=generator, )[:k].to(device)
        random_masks[b, rand_idx,] = 1.0
    return random_masks, low_masks

@torch.no_grad()
@torch.no_grad()
def evaluate(selector, feature_model, proxy, loader, signal_cache, device, ):
    """
    Evaluate minimality/sufficiency AND matched causal necessity.
    For every sample we compare removal of the learned selected set with
    removal of equally sized random and lowest-score token sets.
    """
    selector.eval()
    totals = {'n': 0, 'correct_min': 0, 'correct_full': 0, 'agreement': 0, 'selected_tokens': 0.0,
              'selected_tokens_sq': 0.0, 'soft_tokens': 0.0, 'sufficiency_kl': 0.0, 'full_true_probability': 0.0,
              'minimal_true_probability': 0.0,
              'remove_selected_correct': 0, 'remove_selected_flip': 0,
              'causal_n': 0, 'delta_selected_sum': 0.0, 'delta_random_sum': 0.0, 'delta_low_sum': 0.0,
              'margin_random_sum': 0.0, 'margin_low_sum': 0.0, 'selected_gt_random': 0, 'selected_gt_low': 0, }
    per_sample_counts = []
    for batch in loader:
        images = batch['image'].to(device)
        labels = batch['label'].long().view(-1).to(device)
        indices = batch['dataset_index']
        z, q, _ = feature_model.extract(images, batch['question'], )
        full_logits, _ = proxy(z, q, return_attention=True, )
        grounding, attention, causal = get_cached_signals(signal_cache, indices, device, )
        gate_logits = selector(z, q, grounding, attention, causal, )
        hard_mask, probabilities = deterministic_mask(gate_logits)
        z_min = apply_token_mask(z, hard_mask, grounding, )
        minimal_logits = proxy(z_min, q, return_attention=False, )
        full_prob = F.softmax(full_logits, dim=-1, )
        minimal_prob = F.softmax(minimal_logits, dim=-1, )
        pred_full = full_logits.argmax(dim=-1)
        pred_min = minimal_logits.argmax(dim=-1)
        batch_size = labels.size(0)
        rows = torch.arange(batch_size, device=device, )
        z_without_selected = apply_removed_token_mask(z, hard_mask, grounding, )
        random_remove_mask, low_remove_mask = (build_matched_control_masks(probabilities, hard_mask, indices, ))
        z_without_random = apply_removed_token_mask(z, random_remove_mask, grounding, )
        z_without_low = apply_removed_token_mask(z, low_remove_mask, grounding, )
        removed_selected_logits = proxy(z_without_selected, q, return_attention=False, )
        removed_random_logits = proxy(z_without_random, q, return_attention=False, )
        removed_low_logits = proxy(z_without_low, q, return_attention=False, )
        removed_selected_prob = F.softmax(removed_selected_logits, dim=-1, )
        removed_random_prob = F.softmax(removed_random_logits, dim=-1, )
        removed_low_prob = F.softmax(removed_low_logits, dim=-1, )
        removed_selected_pred = (removed_selected_logits.argmax(dim=-1))
        full_reference_probability = full_prob[rows, pred_full,]
        delta_selected = (full_reference_probability - removed_selected_prob[rows, pred_full])
        delta_random = (full_reference_probability - removed_random_prob[rows, pred_full])
        delta_low = (full_reference_probability - removed_low_prob[rows, pred_full])
        if CAUSAL_EVAL_CORRECT_FULL_ONLY:
            causal_valid = (pred_full == labels)
        else:
            causal_valid = torch.ones_like(labels, dtype=torch.bool, )
        selected = hard_mask.sum(dim=1)
        for value in selected.detach().cpu().tolist():
            per_sample_counts.append(float(value))
        totals['n'] += batch_size
        totals['correct_full'] += int((pred_full == labels).sum().item())
        totals['correct_min'] += int((pred_min == labels).sum().item())
        totals['agreement'] += int((pred_min == pred_full).sum().item())
        totals['selected_tokens'] += selected.sum().item()
        totals['selected_tokens_sq'] += (selected ** 2).sum().item()
        totals['soft_tokens'] += probabilities.sum().item()
        kl = distillation_kl(minimal_logits, full_logits, )
        totals['sufficiency_kl'] += (kl.item() * batch_size)
        totals['full_true_probability'] += full_prob[rows, labels,].sum().item()
        totals['minimal_true_probability'] += minimal_prob[rows, labels,].sum().item()
        totals['remove_selected_correct'] += int((removed_selected_pred == labels).sum().item())
        totals['remove_selected_flip'] += int((removed_selected_pred != pred_full).sum().item())
        valid_count = int(causal_valid.sum().item())
        if valid_count > 0:
            ds = delta_selected[causal_valid]
            dr = delta_random[causal_valid]
            dl = delta_low[causal_valid]
            totals['causal_n'] += valid_count
            totals['delta_selected_sum'] += ds.sum().item()
            totals['delta_random_sum'] += dr.sum().item()
            totals['delta_low_sum'] += dl.sum().item()
            totals['margin_random_sum'] += (ds - dr).sum().item()
            totals['margin_low_sum'] += (ds - dl).sum().item()
            totals['selected_gt_random'] += int((ds > dr).sum().item())
            totals['selected_gt_low'] += int((ds > dl).sum().item())
    n = totals['n']
    mean_selected = totals['selected_tokens'] / n
    mean_sq = totals['selected_tokens_sq'] / n
    variance = max(0.0, mean_sq - mean_selected ** 2, )
    selected_std = variance ** 0.5
    selected_fraction = mean_selected / NUM_VISUAL_TOKENS
    reduction = 1.0 - selected_fraction
    sorted_counts = sorted(per_sample_counts)
    median_count = (sorted_counts[len(sorted_counts) // 2] if sorted_counts else 0.0)
    causal_n_raw = totals['causal_n']
    causal_n = max(1, causal_n_raw)
    mean_delta_selected = (totals['delta_selected_sum'] / causal_n)
    mean_delta_random = (totals['delta_random_sum'] / causal_n)
    mean_delta_low = (totals['delta_low_sum'] / causal_n)
    mean_margin_random = (totals['margin_random_sum'] / causal_n)
    mean_margin_low = (totals['margin_low_sum'] / causal_n)
    selected_gt_random_fraction = (totals['selected_gt_random'] / causal_n)
    selected_gt_low_fraction = (totals['selected_gt_low'] / causal_n)
    causal_checkpoint_score = (
            selected_gt_random_fraction + selected_gt_low_fraction + CAUSAL_MARGIN_SCORE_WEIGHT * mean_margin_random + CAUSAL_MARGIN_SCORE_WEIGHT * mean_margin_low)
    return {'num_samples': n, 'full_proxy_accuracy': totals['correct_full'] / n,
            'minimal_accuracy': totals['correct_min'] / n, 'prediction_agreement': totals['agreement'] / n,
            'mean_selected_tokens': mean_selected, 'std_selected_tokens': selected_std,
            'median_selected_tokens': median_count,
            'min_selected_tokens': (min(per_sample_counts) if per_sample_counts else 0.0),
            'max_selected_tokens': (max(per_sample_counts) if per_sample_counts else 0.0),
            'selected_fraction': selected_fraction, 'representation_reduction': reduction,
            'mean_soft_effective_tokens': totals['soft_tokens'] / n, 'sufficiency_kl': totals['sufficiency_kl'] / n,
            'full_true_probability': totals['full_true_probability'] / n,
            'minimal_true_probability': totals['minimal_true_probability'] / n,
            'remove_selected_accuracy': (totals['remove_selected_correct'] / n),
            'remove_selected_flip_rate': (totals['remove_selected_flip'] / n),
            'causal_eval_samples': causal_n_raw, 'mean_delta_selected': mean_delta_selected,
            'mean_delta_random': mean_delta_random, 'mean_delta_low': mean_delta_low,
            'mean_selected_vs_random_margin': mean_margin_random, 'mean_selected_vs_low_margin': mean_margin_low,
            'selected_gt_random_fraction': selected_gt_random_fraction,
            'selected_gt_low_fraction': selected_gt_low_fraction, 'causal_checkpoint_score': causal_checkpoint_score, }

def unwrap_state_dict(checkpoint, ):
    if isinstance(checkpoint, dict, ):
        if ("state_dict" in checkpoint):
            checkpoint = checkpoint["state_dict"]
        elif ("model_state_dict" in checkpoint):
            checkpoint = checkpoint["model_state_dict"]
    return checkpoint

def load_grounder_checkpoint(feature_model, path, device, ):
    checkpoint = torch.load(path, map_location=device, )
    state = unwrap_state_dict(checkpoint)
    cleaned = {}
    for key, value in state.items():
        new_key = key
        if new_key.startswith("grounder."):
            new_key = new_key[len("grounder."):]
        cleaned[new_key] = value
    feature_model.grounder.load_state_dict(cleaned, strict=True, )

def load_proxy_checkpoint(proxy, path, device, ):
    checkpoint = torch.load(path, map_location=device, )
    state = unwrap_state_dict(checkpoint)
    # If a larger checkpoint ever contains "proxy." prefixes,
    # strip them defensively.
    cleaned = {}
    for key, value in state.items():
        new_key = key
        if new_key.startswith("proxy."):
            new_key = new_key[len("proxy."):]
        cleaned[new_key] = value
    proxy.load_state_dict(cleaned, strict=True, )


def main():
    print("\n" + "=" * 82)
    print("CAUSALSPLIT-VQA - STEP 5")
    print("MINIMAL CAUSALLY SUFFICIENT REPRESENTATION LEARNING")
    print("=" * 82)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
    print("Project root:", PROJECT_ROOT, )
    print("SLAKE root:", SLAKE_ROOT, )
    print("Proxy checkpoint:", PROXY_MODEL_PATH, )
    print("Grounding checkpoint:", GROUNDING_MODEL_PATH, )
    for path in [PROXY_MODEL_PATH, GROUNDING_MODEL_PATH, ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint:\n{path}")
    print("\nLoading SLAKE datasets...")
    train_base = SlakeDataset(slake_root=SLAKE_ROOT, split="train", english_only=True, closed_only=True, )
    val_base = SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True, )
    print("Train samples:", len(train_base), )
    print("Validation samples:", len(val_base), )
    print("\nBuilding frozen feature model...")
    feature_model = FrozenFeatureModel().to(device)
    load_grounder_checkpoint(feature_model, GROUNDING_MODEL_PATH, device, )
    feature_model.eval()
    for parameter in feature_model.parameters():
        parameter.requires_grad = False

    print("\nLoading frozen Step-2 proxy...")
    proxy = QuestionConditionedProxy(visual_dim=feature_model.vision_encoder.dim,
                                     question_dim=feature_model.question_encoder.dim, hidden_dim=256,
                                     num_classes=NUM_CLASSES, ).to(device)
    load_proxy_checkpoint(proxy, PROXY_MODEL_PATH, device, )
    proxy.eval()
    for parameter in proxy.parameters():
        parameter.requires_grad = False

    train_cache = load_or_build_signal_cache(train_base, feature_model, proxy, device, TRAIN_SIGNAL_CACHE, "train", )
    val_cache = load_or_build_signal_cache(val_base, feature_model, proxy, device, VAL_SIGNAL_CACHE, "validate", )

    train_dataset = IndexedDataset(train_base)
    val_dataset = IndexedDataset(val_base)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
                              num_workers=NUM_WORKERS, collate_fn=indexed_collate, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            collate_fn=indexed_collate, )

    selector = (MinimalCausalRepresentationSelector(visual_dim=feature_model.vision_encoder.dim,
                                                    question_dim=feature_model.question_encoder.dim, hidden_dim=192,
                                                    dropout=0.10, ).to(device))
    trainable_parameters = sum(p.numel() for p in selector.parameters() if p.requires_grad)
    print("\nTrainable selector parameters:", f"{trainable_parameters:,}", )
    optimizer = torch.optim.AdamW(selector.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, ))

    print("\nEvaluating untrained selector...")
    initial_val = evaluate(selector, feature_model, proxy, val_loader, val_cache, device, )
    print("Initial full proxy accuracy :", f"{initial_val['full_proxy_accuracy']:.4f}", )
    print("Initial minimal accuracy    :", f"{initial_val['minimal_accuracy']:.4f}", )
    print("Initial agreement           :", f"{initial_val['prediction_agreement']:.4f}", )
    print("Initial selected tokens     :", f"{initial_val['mean_selected_tokens']:.2f}/196", )

    history = []
    best_score = float('-inf')
    best_epoch = -1
    best_is_eligible = False
    seen_eligible_checkpoint = False
    best_fallback_score = float('-inf')
    epochs_without_improvement = 0
    print('\n' + '=' * 82)
    print('TRAINING MINIMAL REPRESENTATION SELECTOR')
    print('=' * 82)
    for epoch in range(1, NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(selector, feature_model, proxy, train_loader, train_cache, optimizer, device,
                                        epoch, )
        val_metrics = evaluate(selector, feature_model, proxy, val_loader, val_cache, device, )
        accuracy_floor = (val_metrics['full_proxy_accuracy'] - MAX_ALLOWED_ACCURACY_DROP)
        eligible = (val_metrics['minimal_accuracy'] >= accuracy_floor and val_metrics[
            'prediction_agreement'] >= MIN_CHECKPOINT_AGREEMENT and val_metrics[
                        'representation_reduction'] >= MIN_CHECKPOINT_REDUCTION)
        fallback_score = (val_metrics['minimal_accuracy'] + BEST_SCORE_AGREEMENT_WEIGHT * val_metrics[
            'prediction_agreement'] + BEST_SCORE_SPARSITY_WEIGHT * val_metrics['representation_reduction'])
        causal_score = val_metrics['causal_checkpoint_score']
        # LR scheduler sees the same criterion that is currently
        # relevant: causal score once eligible, fallback otherwise.
        scheduler_metric = (causal_score if eligible else fallback_score)
        scheduler.step(scheduler_metric)
        current_lr = optimizer.param_groups[0]['lr']
        row = {'epoch': epoch, 'lr': current_lr, 'eligible_checkpoint': bool(eligible),
               'accuracy_floor': float(accuracy_floor), 'fallback_score': float(fallback_score),
               'causal_score': float(causal_score), 'train': train_metrics, 'validate': val_metrics, }
        history.append(row)
        print(f'\nEpoch {epoch:03d}/{NUM_EPOCHS}')
        print(f"  Train loss       : {train_metrics['loss']:.5f}")
        print(f"  Train acc        : {train_metrics['accuracy']:.4f}")
        print(f"  Train agreement  : {train_metrics['agreement']:.4f}")
        print(f"  Temp / lambda_min: "
              f"{train_metrics['temperature']:.3f} / "
              f"{train_metrics['lambda_min']:.4f}")
        print(f"  Val full acc     : "
              f"{val_metrics['full_proxy_accuracy']:.4f}")
        print(f"  Val minimal acc  : "
              f"{val_metrics['minimal_accuracy']:.4f}")
        print(f"  Val agreement    : "
              f"{val_metrics['prediction_agreement']:.4f}")
        print(f"  Selected tokens  : "
              f"{val_metrics['mean_selected_tokens']:.2f} "
              f"± {val_metrics['std_selected_tokens']:.2f} / 196")
        print(f"  Reduction        : "
              f"{100.0 * val_metrics['representation_reduction']:.2f}%")
        print(f"  Sufficiency KL   : "
              f"{val_metrics['sufficiency_kl']:.6f}")
        print(f"  Selection range  : "
              f"{val_metrics['min_selected_tokens']:.0f} - "
              f"{val_metrics['max_selected_tokens']:.0f}")
        print(f"  Remove-sel acc   : "
              f"{val_metrics['remove_selected_accuracy']:.4f}")
        print(f"  Remove-sel flip  : "
              f"{val_metrics['remove_selected_flip_rate']:.4f}")
        print(f"  Δ selected/rand/low: "
              f"{val_metrics['mean_delta_selected']:+.6f} / "
              f"{val_metrics['mean_delta_random']:+.6f} / "
              f"{val_metrics['mean_delta_low']:+.6f}")
        print(f"  Selected > random: "
              f"{val_metrics['selected_gt_random_fraction']:.4f}")
        print(f"  Selected > low   : "
              f"{val_metrics['selected_gt_low_fraction']:.4f}")
        print(f"  Margin sel-rand  : "
              f"{val_metrics['mean_selected_vs_random_margin']:+.6f}")
        print(f"  Margin sel-low   : "
              f"{val_metrics['mean_selected_vs_low_margin']:+.6f}")
        print(f"  Causal samples   : "
              f"{val_metrics['causal_eval_samples']}")
        print(f"  Eligible         : {eligible} "
              f"(acc≥{accuracy_floor:.4f}, "
              f"agree≥{MIN_CHECKPOINT_AGREEMENT:.2f}, "
              f"reduct≥{MIN_CHECKPOINT_REDUCTION:.2f})")
        print(f'  Causal score     : {causal_score:.6f}')
        print(f'  Fallback score   : {fallback_score:.6f}')
        save_this_epoch = False
        checkpoint_mode = None
        checkpoint_score = None
        if eligible:
            if not seen_eligible_checkpoint:
                seen_eligible_checkpoint = True
                best_is_eligible = True
                best_score = causal_score
                best_epoch = epoch
                epochs_without_improvement = 0
                save_this_epoch = True
                checkpoint_mode = 'causal_constrained'
                checkpoint_score = causal_score
            elif causal_score > best_score:
                best_score = causal_score
                best_epoch = epoch
                best_is_eligible = True
                epochs_without_improvement = 0
                save_this_epoch = True
                checkpoint_mode = 'causal_constrained'
                checkpoint_score = causal_score
            else:
                epochs_without_improvement += 1
        else:
            if not seen_eligible_checkpoint:
                if fallback_score > best_fallback_score:
                    best_fallback_score = fallback_score
                    best_score = fallback_score
                    best_epoch = epoch
                    best_is_eligible = False
                    save_this_epoch = True
                    checkpoint_mode = 'fallback_utility'
                    checkpoint_score = fallback_score
                # Do not early-stop before an eligible model exists.
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        if save_this_epoch:
            checkpoint = {'epoch': epoch, 'selector_state_dict': selector.state_dict(),
                          'selector_config': {'visual_dim': feature_model.vision_encoder.dim,
                                              'question_dim': feature_model.question_encoder.dim, 'hidden_dim': 192,
                                              'mask_threshold': MASK_THRESHOLD, },
                          'training_config': {'lambda_vqa': LAMBDA_VQA, 'lambda_suff': LAMBDA_SUFF,
                                              'lambda_min_final': LAMBDA_MIN_FINAL, 'lambda_guidance': LAMBDA_GUIDANCE,
                                              'guidance_grounding': GUIDANCE_WEIGHT_GROUNDING,
                                              'guidance_attention': GUIDANCE_WEIGHT_ATTENTION,
                                              'guidance_causal': GUIDANCE_WEIGHT_CAUSAL, },
                          'checkpoint_selection': {'mode': checkpoint_mode, 'eligible': bool(eligible),
                                                   'score': float(checkpoint_score),
                                                   'max_allowed_accuracy_drop': MAX_ALLOWED_ACCURACY_DROP,
                                                   'min_agreement': MIN_CHECKPOINT_AGREEMENT,
                                                   'min_reduction': MIN_CHECKPOINT_REDUCTION, },
                          'validation': val_metrics, 'val_score': float(checkpoint_score), }
            torch.save(checkpoint, BEST_MODEL_PATH, )
            print('  >>> Saved new best selector '
                  f'({checkpoint_mode}):', BEST_MODEL_PATH, )
        # Early stopping starts only after at least one eligible
        # causal checkpoint has appeared.
        if (seen_eligible_checkpoint and epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print('\nEarly stopping:')
            print('No eligible causal-score improvement for '
                  f'{EARLY_STOPPING_PATIENCE} epochs.')
            break

    print("\nLoading best selector...")
    best_checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, )
    selector.load_state_dict(best_checkpoint["selector_state_dict"])
    selector.eval()
    final_val = evaluate(selector, feature_model, proxy, val_loader, val_cache, device, )

    output = {"experiment": ("CausalSplit-VQA Step 5 - "
                             "Minimal Causally Sufficient "
                             "Representation Learning"),
              "research_role": ("Learns an adaptive question-conditioned "
                                "token mask rather than applying a fixed "
                                "KEEP/COMPRESS/DROP budget."),
              "best_epoch": best_epoch,
              "best_score": best_score,
              "best_checkpoint": str(BEST_MODEL_PATH),
              "settings": {"num_visual_tokens": NUM_VISUAL_TOKENS, "mask_threshold": MASK_THRESHOLD,
                           "loss": ("L_vqa + lambda_suff*L_suff + "
                                    "lambda_min*L_min + "
                                    "lambda_guidance*L_guidance"),
                           "lambda_vqa": LAMBDA_VQA, "lambda_suff": LAMBDA_SUFF, "lambda_min_final": LAMBDA_MIN_FINAL,
                           "lambda_guidance": LAMBDA_GUIDANCE,
                           "checkpoint_selection": {"max_allowed_accuracy_drop": MAX_ALLOWED_ACCURACY_DROP,
                                                    "min_agreement": MIN_CHECKPOINT_AGREEMENT,
                                                    "min_reduction": MIN_CHECKPOINT_REDUCTION,
                                                    "causal_margin_score_weight": CAUSAL_MARGIN_SCORE_WEIGHT, },
                           "guidance_weights": {"grounding": GUIDANCE_WEIGHT_GROUNDING,
                                                "attention": GUIDANCE_WEIGHT_ATTENTION,
                                                "causal": GUIDANCE_WEIGHT_CAUSAL, },
                           "initial_temperature": INITIAL_TEMPERATURE, "final_temperature": FINAL_TEMPERATURE, },
              "initial_validation": initial_val,
              "final_validation": final_val,
              "history": history, }
    with open(RESULTS_FILE, "w", encoding="utf-8", ) as f:
        json.dump(output, f, indent=2, )

    print("\n" + "=" * 82)
    print("FINAL STEP 5 RESULTS")
    print("=" * 82)
    print("Best epoch                 :", best_epoch, )
    print("Full proxy accuracy        :", f"{final_val['full_proxy_accuracy']:.4f}", )
    print("Minimal representation acc.:", f"{final_val['minimal_accuracy']:.4f}", )
    print("Prediction agreement       :", f"{final_val['prediction_agreement']:.4f}", )
    print("Mean selected tokens       :", f"{final_val['mean_selected_tokens']:.2f} "
    f"± {final_val['std_selected_tokens']:.2f} / 196", )
    print("Median selected tokens     :", f"{final_val['median_selected_tokens']:.0f}", )
    print("Selected-token range       :", f"{final_val['min_selected_tokens']:.0f} - "
    f"{final_val['max_selected_tokens']:.0f}", )
    print("Representation reduction   :", f"{100.0 * final_val['representation_reduction']:.2f}%", )
    print("Sufficiency KL             :", f"{final_val['sufficiency_kl']:.6f}", )
    print("Full true-class probability:", f"{final_val['full_true_probability']:.4f}", )
    print("Minimal true-class prob.    :", f"{final_val['minimal_true_probability']:.4f}", )
    print("Remove-selected accuracy   :", f"{final_val['remove_selected_accuracy']:.4f}", )
    print("Remove-selected flip rate  :", f"{final_val['remove_selected_flip_rate']:.4f}", )
    print("Mean Δ selected/random/low :", f"{final_val['mean_delta_selected']:+.6f} / "
    f"{final_val['mean_delta_random']:+.6f} / "
    f"{final_val['mean_delta_low']:+.6f}", )
    print("Selected > random fraction :", f"{final_val['selected_gt_random_fraction']:.4f}", )
    print("Selected > low fraction    :", f"{final_val['selected_gt_low_fraction']:.4f}", )
    print("Mean sel-random margin     :", f"{final_val['mean_selected_vs_random_margin']:+.6f}", )
    print("Mean sel-low margin        :", f"{final_val['mean_selected_vs_low_margin']:+.6f}", )
    print("Causal checkpoint score    :", f"{final_val['causal_checkpoint_score']:.6f}", )
    print("\nBest model saved:")
    print(BEST_MODEL_PATH)
    print("\nResults saved:")
    print(RESULTS_FILE)
    print("\nSignal caches:")
    print(TRAIN_SIGNAL_CACHE)
    print(VAL_SIGNAL_CACHE)
    print("\nNext step:")
    print("Run causal sufficiency + necessity verification "
          "on Z, Z_min, and Z\\Z_min.")
    print("=" * 82 + "\n")

if __name__ == "__main__":
    main()
