from copy import deepcopy
import torch


def quality_score(metrics, eps=1e-6):
    """
    Example quality score for aggregation.
    High VQA accuracy + high control stability + high target sensitivity.
    Supply metrics normalized to [0,1].
    """
    acc = metrics.get("accuracy", 0.0)
    sens = metrics.get("target_sensitivity", 0.0)
    stab = metrics.get("control_stability", 0.0)
    return max(eps, 0.5 * acc + 0.25 * sens + 0.25 * stab)


def quality_aware_fedavg(client_states, client_metrics, sample_counts):
    """
    Weighted FedAvg:
      weight_k ∝ sample_count_k * quality_k
    Aggregates only keys present in all client state dicts.
    """
    qs = [
        sample_counts[k] * quality_score(client_metrics[k])
        for k in range(len(client_states))
    ]
    denom = sum(qs)
    weights = [q / denom for q in qs]

    out = deepcopy(client_states[0])
    for key in out:
        if not torch.is_floating_point(out[key]):
            continue
        out[key] = sum(
            weights[k] * client_states[k][key]
            for k in range(len(client_states))
        )
    return out, weights
