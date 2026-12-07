"""Independent implementation of Wang numerical inference architecture.

No author source or weights are vendored. Parameter names match the audited
state_dict. Only the small 6D/30D/5-head/3-layer sylOnly checkpoint is supported.
Raw classes follow the author's notebook: [unstressed, secondary, primary].
"""
import math

import torch
from torch import nn


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(30, 90)
        self.c_proj = nn.Linear(30, 30)

    def forward(self, x, padding):
        b, s, _ = x.shape
        q, k, v = [a.reshape(b, s, 5, 6).transpose(1, 2) for a in self.c_attn(x).chunk(3, dim=-1)]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(6)
        weights = scores.masked_fill(padding[:, None, None, :], -torch.inf).softmax(dim=-1)
        return self.c_proj((weights @ v).transpose(1, 2).reshape(b, s, 30))


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc = nn.Linear(30, 90)
        self.c_proj = nn.Linear(90, 30)

    def forward(self, x):
        return self.c_proj(torch.relu(self.c_fc(x)))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(30), nn.LayerNorm(30)
        self.attn, self.mlp = _Attention(), _MLP()

    def forward(self, x, padding):
        x = x + self.attn(self.ln_1(x), padding)
        return x + self.mlp(self.ln_2(x))


class WangStressClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.ModuleDict(dict(wte=nn.Linear(6, 30), wpe=nn.Embedding(17, 30),
                                              h=nn.ModuleList([_Block() for _ in range(3)]),
                                              ln_f=nn.LayerNorm(30)))
        self.lm_head = nn.Linear(30, 3, bias=False)

    def forward(self, features, lengths):
        if features.ndim != 3 or features.shape[2] != 6 or not 1 <= features.shape[1] <= 17:
            raise ValueError("Expected nonempty [W,S<=17,6]")
        if features.shape[0] == 0 or lengths.shape != features.shape[:1] or lengths.dtype != torch.long:
            raise ValueError("Expected word lengths long [W]")
        if features.device != lengths.device or features.device != self.lm_head.weight.device:
            raise ValueError("Device mismatch")
        if features.dtype != self.lm_head.weight.dtype or not torch.isfinite(features).all():
            raise ValueError("Expected finite features with parameter dtype")
        if ((lengths < 1) | (lengths > features.shape[1])).any():
            raise ValueError("All word lengths must be in [1,S]")
        position = torch.arange(features.shape[1], device=features.device)
        padding = position[None, :] >= lengths[:, None]
        x = self.transformer.wte(features) + self.transformer.wpe(position)[None]
        for block in self.transformer.h:
            x = block(x, padding)
        return self.lm_head(self.transformer.ln_f(x))
