"""Classification heads trained on cached frozen features.

M2 baselines share one head so that the only thing that changes is which modality goes in:
  text   -> MLPHead([768])        (unimodal A, RoBERTa)
  image  -> MLPHead([768])        (unimodal B, ViT)
  concat -> MLPHead([768, 768])   (simple feature-level fusion; no auxiliary unimodal heads/losses)

M3 improved model:
  gated  -> GatedFusion([768, 768])
            per-modality projection -> per-sample, per-dimension sigmoid gate between text and image
            -> MLP classifier, plus one auxiliary linear head per modality (aux losses, see train.py)
            and modality dropout (a whole modality is zeroed for a random subset of training samples).

Each input gets its own LayerNorm because RoBERTa and ViT features live on very different scales.
"""
import torch
from torch import nn

from config import DROPOUT, HIDDEN

MODALITIES = {"text": ("text",), "image": ("image",), "concat": ("text", "image"), "gated": ("text", "image")}


class MLPHead(nn.Module):
    def __init__(self, input_dims, num_classes, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.input_dims = list(input_dims)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for d in self.input_dims)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(sum(self.input_dims), hidden),  # 768 (or 1536 for concat) -> 512
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),           # 512 -> 24
        )

    def forward(self, *features):
        x = torch.cat([norm(f) for norm, f in zip(self.norms, features)], dim=-1)
        return self.classifier(x)


class GatedFusion(nn.Module):
    """Gated intermediate fusion of a text and an image vector.

      h_t = GELU(W_t LN(x_t)),  h_i = GELU(W_i LN(x_i))                   (d = hidden)
      g   = sigmoid(W_g [h_t ; h_i])                                       (one weight per dimension and sample)
      z   = g * h_t + (1 - g) * h_i
      y   = MLP(z),  y_t = A_t h_t,  y_i = A_i h_i                          (fusion + auxiliary logits)

    `keep` is a (batch, 2) 0/1 mask for [text, image]; a missing modality is replaced by h = 0,
    which the gate learns to recognise when the model is trained with modality dropout.
    """

    def __init__(self, input_dims, num_classes, hidden=HIDDEN, dropout=DROPOUT, modality_dropout=0.0):
        super().__init__()
        self.input_dims = list(input_dims)
        self.modality_dropout = modality_dropout
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, hidden), nn.GELU())
            for d in self.input_dims)
        self.gate = nn.Linear(2 * hidden, hidden)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self.aux_heads = nn.ModuleList(nn.Linear(hidden, num_classes) for _ in self.input_dims)

    def sample_keep(self, batch, device):
        """Modality dropout: drop text with prob p, image with prob p, never both."""
        u = torch.rand(batch, device=device)
        p = self.modality_dropout
        keep = torch.ones(batch, 2, device=device)
        keep[u < p, 0] = 0
        keep[(u >= p) & (u < 2 * p), 1] = 0
        return keep

    def forward_all(self, text, image, keep=None):
        h = [enc(x) for enc, x in zip(self.encoders, (text, image))]
        aux = [head(hm) for head, hm in zip(self.aux_heads, h)]  # aux heads always see the real modality
        if keep is None and self.training and self.modality_dropout > 0:
            keep = self.sample_keep(len(text), text.device)
        if keep is not None:
            h = [hm * keep[:, m:m + 1] for m, hm in enumerate(h)]
        g = torch.sigmoid(self.gate(torch.cat(h, dim=-1)))
        z = g * h[0] + (1 - g) * h[1]
        return self.classifier(z), aux, g

    def forward(self, text, image, keep=None):
        return self.forward_all(text, image, keep)[0]


def build_model(kind, dims, num_classes, hidden, dropout, modality_dropout=0.0):
    input_dims = [dims[m] for m in MODALITIES[kind]]
    if kind == "gated":
        return GatedFusion(input_dims, num_classes, hidden, dropout, modality_dropout)
    return MLPHead(input_dims, num_classes, hidden, dropout)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
