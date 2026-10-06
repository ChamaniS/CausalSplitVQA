import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from transformers import AutoModel, AutoTokenizer


class FrozenVisionEncoder(nn.Module):
    """ViT encoder returning patch tokens [B, N, D]."""
    def __init__(self, name="vit_small_patch16_224", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            name, pretrained=pretrained, num_classes=0
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.dim = self.backbone.num_features

    def forward(self, images):
        # timm ViT forward_features usually returns [B, 1+N, D].
        z = self.backbone.forward_features(images)
        if z.ndim == 4:  # some backbones return feature maps
            z = z.flatten(2).transpose(1, 2)
        if z.ndim == 3 and z.shape[1] > 1:
            z = z[:, 1:, :]  # drop CLS token
        return z


class FrozenQuestionEncoder(nn.Module):
    def __init__(self, name="distilbert-base-uncased"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name)
        for p in self.model.parameters():
            p.requires_grad = False
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def forward(self, questions, device):
        toks = self.tokenizer(
            list(questions), padding=True, truncation=True,
            max_length=48, return_tensors="pt"
        ).to(device)
        h = self.model(**toks).last_hidden_state
        mask = toks["attention_mask"].unsqueeze(-1)
        q = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        return q


class QuestionGuidedGrounding(nn.Module):
    """
    Lightweight learned cross-modal scoring:
    each visual token is projected against the question embedding.
    Produces soft evidence scores [B,N].
    """
    def __init__(self, visual_dim, question_dim, hidden_dim=256):
        super().__init__()
        self.v_proj = nn.Linear(visual_dim, hidden_dim)
        self.q_proj = nn.Linear(question_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, z, q):
        v = self.v_proj(z)
        qh = self.q_proj(q).unsqueeze(1)
        logits = self.score(torch.tanh(v + qh)).squeeze(-1)
        return torch.sigmoid(logits)


class CounterfactualScoringHead(nn.Module):
    """
    This is the lightweight local 'VQA proxy':
    mean pooled visual tokens + question vector -> small 2-layer MLP.
    It is NOT the server VLM.
    """
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(visual_dim + question_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z, q, token_mask=None):
        if token_mask is None:
            v = z.mean(dim=1)
        else:
            w = token_mask.float().unsqueeze(-1)
            v = (z * w).sum(1) / w.sum(1).clamp_min(1.0)
        return self.net(torch.cat([v, q], dim=-1))


def group_counterfactuals(z, evidence, group_size=8):
    """
    Creates target and control counterfactuals for groups of tokens.

    Target groups: highest-grounding tokens.
    Control groups: lowest-grounding tokens.

    Replacement uses the sample's mean token so the edit is mild and
    does not inject random noise.
    """
    B, N, D = z.shape
    G = max(1, min(group_size, N // 4))
    target_idx = evidence.topk(G, dim=1, largest=True).indices
    control_idx = evidence.topk(G, dim=1, largest=False).indices

    neutral = z.mean(dim=1, keepdim=True)
    z_targ = z.clone()
    z_ctrl = z.clone()

    for b in range(B):
        z_targ[b, target_idx[b]] = neutral[b]
        z_ctrl[b, control_idx[b]] = neutral[b]

    return z_targ, z_ctrl, target_idx, control_idx


class CPSGate(nn.Module):
    """
    Converts CPS into a differentiable soft gate during training.
    For evaluation, thresholds can be used for keep/compress/drop.
    """
    def __init__(self, high=0.70, medium=0.35):
        super().__init__()
        self.high = high
        self.medium = medium

    def forward(self, z, cps_per_token):
        # Soft gate: allows gradients and serves as a proof-of-concept.
        gate = cps_per_token.clamp(0, 1).unsqueeze(-1)
        protected = z * gate
        return protected, gate.squeeze(-1)

    def discrete_policy(self, cps):
        policy = torch.zeros_like(cps, dtype=torch.long)
        policy[cps >= self.medium] = 1   # compress
        policy[cps >= self.high] = 2     # keep
        return policy


class ServerVQAModel(nn.Module):
    """
    Compact server-side multimodal Transformer for prototyping.
    Replace this module with the final medical VLM while preserving
    the same inputs: protected visual tokens + question embedding.
    """
    def __init__(self, visual_dim, question_dim, hidden_dim=384, num_classes=2):
        super().__init__()
        self.v_proj = nn.Linear(visual_dim, hidden_dim)
        self.q_proj = nn.Linear(question_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=6,
            dim_feedforward=hidden_dim * 4
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, z_protected, q):
        v = self.v_proj(z_protected)
        qt = self.q_proj(q).unsqueeze(1)
        h = torch.cat([qt, v],dim=1)
        h = h.transpose(0, 1)
        h = self.encoder(h)
        h = h.transpose(0, 1)
        output = h[:, 0]
        logits = self.cls(output)
        return logits