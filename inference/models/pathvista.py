"""PathVista: spatial attention over the cells of a patch, tensor fusion with the patch embedding, and gated attention pooling over patches."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAwareAttention(nn.Module):
    """Self-attention over [CLS, cells] with minus the pairwise distance (level-0 pixels) as attention bias."""

    def __init__(self, cell_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.query_proj = nn.Linear(cell_dim, hidden_dim)
        self.key_proj = nn.Linear(cell_dim, hidden_dim)
        self.value_proj = nn.Linear(cell_dim, hidden_dim)
        self.pre_norm = nn.LayerNorm(cell_dim)
        self.post_norm = nn.LayerNorm(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, cell_dim))

    def forward(self, patch_xy, cells, cell_xy):
        """patch_xy [1, 2], cells [1, n, cell_dim], cell_xy [1, n, 2] -> CLS embedding [1, hidden_dim], CLS attention [1, n + 1]"""
        x = torch.cat([self.cls_token, self.pre_norm(cells)], dim=1)
        q, k, v = self.query_proj(x), self.key_proj(x), self.value_proj(x)
        xy = torch.cat([patch_xy.unsqueeze(0), cell_xy], dim=1)                      # CLS sits at the patch's top-left corner
        distance = torch.sqrt(((xy.unsqueeze(2) - xy.unsqueeze(1)) ** 2).sum(-1) + 1e-8)
        attention = F.softmax(q @ k.transpose(-2, -1) / self.hidden_dim ** 0.5 - distance, dim=-1)
        return self.post_norm(attention @ v)[:, 0], attention[:, 0]


class TensorFusion(nn.Module):
    """Outer product of the two vectors (each extended by a 1), projected to output_dim."""

    def __init__(self, dim1, dim2, output_dim):
        super().__init__()
        self.projection = nn.Linear((dim1 + 1) * (dim2 + 1), output_dim)

    def forward(self, a, b):
        one = a.new_ones(a.shape[0], 1)
        a, b = torch.cat([a, one], 1), torch.cat([b, one], 1)
        return self.projection((a.unsqueeze(2) @ b.unsqueeze(1)).flatten(1))


class PatchProcessor(nn.Module):
    def __init__(self, patch_dim, cell_dim, hidden_dim):
        super().__init__()
        self.cell_attention = SpatialAwareAttention(cell_dim, hidden_dim)
        self.patch_projection = nn.Linear(patch_dim, hidden_dim)
        self.fusion = TensorFusion(hidden_dim, hidden_dim, hidden_dim)

    def forward(self, patch_xy, patch, cells, cell_xy):
        cls, attention = self.cell_attention(patch_xy, cells, cell_xy)
        return self.fusion(cls, self.patch_projection(patch)), attention


class AttentionMIL(nn.Module):
    """Gated attention with a two-dimensional score per patch, reduced by its L2 norm."""

    def __init__(self, input_dim, hidden_dim, attention_dim, projection_dim):
        super().__init__()
        self.feature_extractor = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.attention_V = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid())
        self.attention_weights = nn.Linear(attention_dim, projection_dim, bias=False)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, 1))

    def forward(self, x):
        x = self.feature_extractor(x)
        score = self.attention_weights(self.attention_V(x) * self.attention_U(x)).norm(dim=1)
        attention = F.softmax(score, dim=0)
        return self.classifier(attention @ x), attention


class PathVista(nn.Module):
    def __init__(self, patch_dim=1536, cell_dim=1024, hidden_dim=512, attention_dim=256, projection_dim=2):
        super().__init__()
        self.patch_processor = PatchProcessor(patch_dim, cell_dim, hidden_dim)
        self.attention_mil = AttentionMIL(hidden_dim, hidden_dim, attention_dim, projection_dim)

    def forward(self, patches):
        """patches: list of (patch_xy [2], patch_embedding [1536], cell_embeddings [n, 1024], cell_xy [n, 2]) tensors.
        Returns the slide logit, the attention of each patch, and per patch the attention of the CLS token on its cells."""
        device = next(self.parameters()).device
        fused, cell_attention = [], []
        for patch in patches:
            xy, embedding, cells, cell_xy = (t.to(device, non_blocking=True).unsqueeze(0) for t in patch)
            z, attention = self.patch_processor(xy, embedding, cells, cell_xy)
            fused.append(z)
            cell_attention.append(attention[0, 1:])
        logit, patch_attention = self.attention_mil(torch.cat(fused))
        return logit.view(()), patch_attention, cell_attention
