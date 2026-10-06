import math
import torch
import torch.nn.functional as F


def js_divergence_from_logits(logits_p, logits_q, eps=1e-8):
    """
    Jensen-Shannon divergence. Natural-log version is bounded by ln(2).
    We divide by ln(2) so the returned score is approximately [0,1].
    """
    p = F.softmax(logits_p, dim=-1).clamp_min(eps)
    q = F.softmax(logits_q, dim=-1).clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    js = 0.5 * (kl_pm + kl_qm)
    return js / math.log(2.0)


def cps_scores(original_logits, target_logits, control_logits,
               alpha=0.7, beta=0.3):
    """
    Target sensitivity: high when target intervention changes prediction.
    Control stability: high when control intervention leaves prediction stable.
    """
    s = js_divergence_from_logits(original_logits, target_logits)
    d_ctrl = js_divergence_from_logits(original_logits, control_logits)
    c = torch.exp(-d_ctrl)
    cps = alpha * s + beta * c
    return cps, s, c


def expand_group_cps_to_tokens(evidence, group_cps):
    """
    Simple prototype:
    combine per-sample counterfactual score with question-guided evidence
    to obtain token-level CPS.
    More advanced implementation can intervene on multiple token groups.
    """
    e = evidence / evidence.amax(dim=1, keepdim=True).clamp_min(1e-6)
    return e * group_cps.unsqueeze(1)


def grounding_loss(pred_mask, true_mask=None):
    if true_mask is None:
        # No mask supervision available: return zero.
        # Use SLAKE mask/detection supervision where aligned/available.
        return pred_mask.sum() * 0.0
    return F.binary_cross_entropy(pred_mask, true_mask.float())


def target_counterfactual_loss(original_logits, target_logits, margin=0.30):
    d = js_divergence_from_logits(original_logits, target_logits)
    return F.relu(margin - d).mean()


def control_consistency_loss(original_logits, control_logits):
    return js_divergence_from_logits(original_logits, control_logits).mean()


def token_budget_loss(gate):
    """Penalizes how much information is transmitted."""
    return gate.mean()


def proxy_distillation_loss(proxy_logits, server_logits, temperature=2.0):
    """
    Train small local proxy to mimic the server distribution.
    In a real SplitFed loop, server logits are detached before sending
    only the soft target / permitted training signal back to the client.
    """
    T = temperature
    teacher = F.softmax(server_logits.detach() / T, dim=-1)
    student = F.log_softmax(proxy_logits / T, dim=-1)
    return F.kl_div(student, teacher, reduction="batchmean") * (T * T)


def total_loss(
    server_logits, labels,
    evidence,
    original_proxy_logits, target_proxy_logits, control_proxy_logits,
    gate,
    true_mask=None,
    lambda_ground=1.0,
    lambda_target=0.5,
    lambda_control=0.5,
    lambda_budget=0.05,
    lambda_proxy=0.2,
):
    l_vqa = F.cross_entropy(server_logits, labels)
    l_ground = grounding_loss(evidence, true_mask)
    l_target = target_counterfactual_loss(
        original_proxy_logits, target_proxy_logits
    )
    l_control = control_consistency_loss(
        original_proxy_logits, control_proxy_logits
    )
    l_budget = token_budget_loss(gate)
    l_proxy = proxy_distillation_loss(original_proxy_logits, server_logits)

    total = (
        l_vqa
        + lambda_ground * l_ground
        + lambda_target * l_target
        + lambda_control * l_control
        + lambda_budget * l_budget
        + lambda_proxy * l_proxy
    )
    return {
        "total": total,
        "vqa": l_vqa,
        "ground": l_ground,
        "target": l_target,
        "control": l_control,
        "budget": l_budget,
        "proxy": l_proxy,
    }
