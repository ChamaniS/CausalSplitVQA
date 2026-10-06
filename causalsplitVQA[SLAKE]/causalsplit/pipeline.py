import torch
import torch.nn as nn

from .models import (
    FrozenVisionEncoder,
    FrozenQuestionEncoder,
    QuestionGuidedGrounding,
    CounterfactualScoringHead,
    group_counterfactuals,
    CPSGate,
    ServerVQAModel,
)
from .losses import cps_scores, expand_group_cps_to_tokens


class causalsplitModel(nn.Module):
    def __init__(
        self,
        vision_name="vit_small_patch16_224",
        question_name="distilbert-base-uncased",
        proxy_hidden=256,
        server_hidden=384,
        alpha=0.7,
        beta=0.3,
        high=0.70,
        medium=0.35,
        group_size=8,
    ):
        super().__init__()
        self.vision = FrozenVisionEncoder(vision_name)
        self.question = FrozenQuestionEncoder(question_name)
        self.grounder = QuestionGuidedGrounding(
            self.vision.dim, self.question.dim
        )
        self.proxy = CounterfactualScoringHead(
            self.vision.dim, self.question.dim,
            hidden_dim=proxy_hidden, num_classes=2
        )
        self.gate = CPSGate(high=high, medium=medium)
        self.server = ServerVQAModel(
            self.vision.dim, self.question.dim,
            hidden_dim=server_hidden, num_classes=2
        )
        self.alpha = alpha
        self.beta = beta
        self.group_size = group_size

    def forward(self, images, questions):
        device = images.device

        with torch.no_grad():
            z = self.vision(images)
            q = self.question(questions, device)

        evidence = self.grounder(z, q)

        z_targ, z_ctrl, target_idx, control_idx = group_counterfactuals(
            z, evidence, group_size=self.group_size
        )

        p = self.proxy(z, q)
        p_targ = self.proxy(z_targ, q)
        p_ctrl = self.proxy(z_ctrl, q)

        group_cps, sensitivity, stability = cps_scores(
            p, p_targ, p_ctrl, alpha=self.alpha, beta=self.beta
        )

        token_cps = expand_group_cps_to_tokens(evidence, group_cps)
        z_protected, gate = self.gate(z, token_cps)

        server_logits = self.server(z_protected, q)

        return {
            "z": z,
            "q": q,
            "evidence": evidence,
            "z_target": z_targ,
            "z_control": z_ctrl,
            "proxy_logits": p,
            "target_proxy_logits": p_targ,
            "control_proxy_logits": p_ctrl,
            "sensitivity": sensitivity,
            "stability": stability,
            "group_cps": group_cps,
            "token_cps": token_cps,
            "gate": gate,
            "protected_tokens": z_protected,
            "server_logits": server_logits,
            "target_idx": target_idx,
            "control_idx": control_idx,
        }
