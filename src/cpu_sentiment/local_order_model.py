"""Order-probe adapter for an inherited WordPiece Transformer.

Only the sign of the left-minus-right *local input* is randomized away in the
symmetric arm. The full Transformer keeps its positional inputs in both arms.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .repr_model import WordPieceTransformer

KIND = 'wordpiece_local_order_v1'


def neighborhood_features(x, content, signed):
    """Masked center and unordered/directional neighbor summaries at 1 and 2."""
    x = x * content[..., None]
    result = [x]
    for offset in (1, 2):
        d = min(x.shape[1], offset)
        left = F.pad(x[:, :-d], (0, 0, d, 0))
        right = F.pad(x[:, d:], (0, 0, 0, d))
        count = F.pad(content[:, :-d], (d, 0)).to(x.dtype) + F.pad(content[:, d:], (0, d)).to(x.dtype)
        scale = count.clamp_min(1).rsqrt()[..., None]
        contrast = (left-right)*scale
        result.extend(((left+right)*scale, contrast if signed else contrast.abs()))
    return torch.cat(result, dim=-1)


class LocalOrderTransformer(WordPieceTransformer):
    def __init__(self, *, adapter_width, order, **arch):
        super().__init__(**arch)
        if order not in ('symmetric', 'signed'):
            raise ValueError('Expected symmetric or signed local features')
        self.order = order
        width = arch['width']
        self.local_in = nn.Linear(5*width, adapter_width)
        self.local_out = nn.Linear(adapter_width, width, bias=False)
        nn.init.zeros_(self.local_out.weight)

    def forward(self, ids, mask, features=False):
        pos = torch.arange(ids.shape[1], device=ids.device)
        raw = self.tokens(ids)
        # Fixed IDs in the pinned WordPiece vocab: [CLS]=101 and [SEP]=102.
        content = mask & (ids != 101) & (ids != 102)
        h = neighborhood_features(raw, content, self.order == 'signed')
        residual = self.local_out(F.gelu(self.local_in(h))) * content[..., None]
        x = self.drop(self.norm(raw + residual + self.positions(pos)))
        halfway = None
        for i, layer in enumerate(self.layers):
            x = layer(x, src_key_padding_mask=~mask)
            if i == (len(self.layers)-1)//2:
                halfway = x
        valid = mask.unsqueeze(-1)
        mean = x.masked_fill(~valid, 0).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)
        maximum = x.masked_fill(~valid, -math.inf).amax(1)
        maximum = torch.where(valid.any(1), maximum, 0.)
        out = self.classifier(torch.cat((x[:, 0], mean, maximum), dim=-1))
        return (out, halfway, x) if features else out
