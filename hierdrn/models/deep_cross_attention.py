"""Bidirectional encoder adaptation of DCA, arXiv:2502.06785v2, Figs. 3–4.

History contains the input and raw residual-block contributions, not cumulative
hidden states. Three independent GRN-v3 routers compose Q/K/V. Routing follows
Fig. 3: ReLU(static per-feature biases + projection of normalized history).
Attention is bidirectional with the original padding mask; no decoder causal
mask is introduced. The feed-forward skip arrangement follows Fig. 4.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class DepthRouter(nn.Module):
    def __init__(self, dimension, history_size):
        super().__init__()
        self.dimension = dimension
        self.history_size = history_size
        self.bias = nn.Parameter(torch.ones(history_size, dimension))
        self.input_weight = nn.Parameter(torch.zeros(dimension))

    def weights(self, history):
        if history.shape[-2:] != (self.history_size, self.dimension):
            raise ValueError('DCA history shape differs from router contract')
        normalized = F.layer_norm(history, (self.dimension,))
        dynamic = torch.einsum('...kd,d->...k', normalized, self.input_weight)
        return F.relu(self.bias + dynamic.unsqueeze(-1))

    def forward(self, history):
        return (history * self.weights(history)).sum(dim=-2)


class DCALayer(nn.Module):
    def __init__(self, template, history_size):
        super().__init__()
        dimension = template.self_attn.embed_dim
        self.self_attn = copy.deepcopy(template.self_attn)
        self.linear1 = copy.deepcopy(template.linear1)
        self.linear2 = copy.deepcopy(template.linear2)
        self.dropout = copy.deepcopy(template.dropout)
        self.dropout1 = copy.deepcopy(template.dropout1)
        self.dropout2 = copy.deepcopy(template.dropout2)
        self.norm1 = copy.deepcopy(template.norm1)
        self.q_norm = copy.deepcopy(template.norm1)
        self.k_norm = copy.deepcopy(template.norm1)
        self.v_norm = copy.deepcopy(template.norm1)
        self.activation = template.activation
        self.query_router = DepthRouter(dimension, history_size)
        self.key_router = DepthRouter(dimension, history_size)
        self.value_router = DepthRouter(dimension, history_size)

    def forward(self, history, padding_mask=None, attention_mask=None):
        q = self.q_norm(self.query_router(history))
        k = self.k_norm(self.key_router(history))
        v = self.v_norm(self.value_router(history))
        attended = self.self_attn(q, k, v, key_padding_mask=padding_mask,
                                 attn_mask=attention_mask, need_weights=False)[0]
        attended = self.dropout1(attended)
        # Fig. 4: the history skip enters the FFN input, not the block output.
        ff_input = self.norm1(history.sum(dim=-2) + attended)
        feedforward = self.linear2(self.dropout(self.activation(self.linear1(ff_input))))
        contribution = attended + self.dropout2(feedforward)
        if padding_mask is not None:
            contribution = contribution.masked_fill(padding_mask.unsqueeze(-1), 0.)
        return contribution


class DCAEncoder(nn.Module):
    """Same [batch, sequence, dimension] interface as TransformerEncoder."""
    def __init__(self, template):
        super().__init__()
        self.num_layers = len(template.layers)
        self.layers = nn.ModuleList(DCALayer(layer, index + 1)
                                    for index, layer in enumerate(template.layers))
        dimension = template.layers[0].self_attn.embed_dim
        self.output_router = DepthRouter(dimension, self.num_layers + 1)
        self.norm = copy.deepcopy(template.norm)
        self.enable_nested_tensor = False
        self.use_nested_tensor = False

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        if src.dim() != 3:
            raise ValueError('DCA requires batch-first [B,L,D] input')
        if is_causal:
            raise ValueError('This registered DCA study uses bidirectional encoders')
        pad = src_key_padding_mask
        if pad is not None:
            if pad.dtype != torch.bool or pad.shape != src.shape[:2] or pad.all(1).any():
                raise ValueError('DCA requires bool padding mask and nonempty rows')
            src = src.masked_fill(pad.unsqueeze(-1), 0.)
        history = [src]
        for layer in self.layers:
            history.append(layer(torch.stack(history, dim=-2), pad, mask))
        output = self.output_router(torch.stack(history, dim=-2))
        if self.norm is not None:
            output = self.norm(output)
        return output.masked_fill(pad.unsqueeze(-1), 0.) if pad is not None else output


def replace_all_transformers(model):
    """Replace exactly the three encoder stacks; retain Phone MHSA and CGA MHCA."""
    sites = ((model.input_encoder, 'transformer_encoder'),
             (model.phoneme_unit_cga, 'global_encoder'),
             (model.word_level, 'cga_encoder'))
    for parent, name in sites:
        original = getattr(parent, name)
        if type(original) is not nn.TransformerEncoder:
            raise ValueError('Expected original TransformerEncoder at ' + name)
        setattr(parent, name, DCAEncoder(original))
