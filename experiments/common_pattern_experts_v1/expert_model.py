"""Dense two-expert heads on a shared phrase Transformer; input-only routing."""
import copy
import torch
from torch import nn
from base_model import PhraseTransformer, pack


class ExpertTransformer(PhraseTransformer):
    def __init__(self, arch, experts=1):
        super().__init__(**arch)
        self.experts = nn.ModuleList(copy.deepcopy(self.head) for _ in range(experts))
        del self.head
        self.router = nn.Linear(arch['width'], experts)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def load_parent(self, state):
        copied = {k: v for k, v in state.items() if not k.startswith('head.')}
        for i in range(len(self.experts)):
            copied.update({f'experts.{i}.' + k[5:]: v for k, v in state.items() if k.startswith('head.')})
        copied.update({k: v for k, v in self.state_dict().items() if k.startswith('router.')})
        self.load_state_dict(copied, strict=True)

    def forward(self, ids, details=False):
        mask = ids.ne(0)
        count = mask.sum(1).clamp_min(1).float()
        x = self.project(self.words(ids))
        query = self.queries[None].expand(len(ids), -1, -1)
        h, _ = self.attention(query, x, x, key_padding_mask=~mask, need_weights=False)
        lengths = torch.stack((torch.log1p(count), count.rsqrt(), count.sqrt() / 32), -1)
        h = query + h * count.sqrt()[:, None, None] + self.length(lengths)[:, None, :]
        for layer in self.layers:
            h = layer(h)
        h = h.mean(1)
        scores = torch.cat([head(h) for head in self.experts], dim=1)
        routing = self.router(h)
        gates = routing.softmax(-1)
        result = (gates * scores).sum(-1)
        return (result, scores, routing) if details else result
