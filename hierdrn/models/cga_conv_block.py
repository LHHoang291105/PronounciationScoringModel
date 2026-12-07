"""C2-K: reused legacy baseline; see StressLPR_C2K provenance and parity reports."""
import torch
import torch.nn as nn


class ZeroConvBranch(nn.Module):
    """Registered NO_CNN replacement: zero output, no convolution parameters."""
    def forward(self,x,mask=None):
        return torch.zeros_like(x)


class CGAConvBlock(nn.Module):
    """
    Configurable convolution branch for the CGA module.

    Each depth iteration consists of 3 sub-layers:
        1. Conv1d (default kernel1) → GLU → LayerNorm
        2. Depthwise Conv1d (default kernel3) → ReLU → LayerNorm
        3. Conv1d (default kernel1) → ReLU → LayerNorm

    Optional outer kernel3 preserves length with symmetric padding. The separate
    conv2d_time_feature operator uses its explicitly documented 2D layout.

    The block is stacked `depth` times (default=3, per paper "×3").
    Each full block uses a residual connection: x = x + dropout(block(x)).

    Input/Output shape: [B, L, D] (batch_first format).
    """
    def __init__(self, hidden_dim, conv_expansion=2, depth=3, dropout=0.1, *, kernel_size=3, operator='conv1d',
                 input_kernel_size=1, output_kernel_size=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        if operator not in ('conv1d', 'conv2d_time_feature'):raise ValueError('Unsupported convolution operator')
        self.operator = operator
        if kernel_size not in (3,5):raise ValueError("Temporal kernel must be 3 or 5")
        for size in (input_kernel_size, output_kernel_size):
            if type(size) is not int or size not in (1,3):
                raise ValueError('Outer temporal kernels must be 1 or 3')
        self.depth = depth
        self.dropout = nn.Dropout(dropout)

        expanded_dim = hidden_dim * conv_expansion

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            block = nn.ModuleDict({
                # Sub-layer 1: 1x1 Conv → GLU → LN
                # GLU halves channels: Conv outputs 2*expanded, GLU → expanded
                "conv1": nn.Conv1d(hidden_dim, expanded_dim * 2, kernel_size=input_kernel_size,
                                   padding=input_kernel_size//2),
                "glu": nn.GLU(dim=1),
                "ln1": nn.LayerNorm(expanded_dim),

                # Sub-layer 2: 3x3 Depthwise Conv → ReLU → LN
                "conv2": (nn.Conv2d(1, 1, kernel_size=kernel_size, padding=kernel_size//2)
                          if operator == 'conv2d_time_feature' else nn.Conv1d(
                    expanded_dim, expanded_dim,
                    kernel_size=kernel_size, padding=kernel_size//2, groups=expanded_dim
                )),
                "ln2": nn.LayerNorm(expanded_dim),

                # Sub-layer 3: 1x1 Pointwise Conv → ReLU → LN (downsample back to D)
                "conv3": nn.Conv1d(expanded_dim, hidden_dim, kernel_size=output_kernel_size,
                                   padding=output_kernel_size//2),
                "ln3": nn.LayerNorm(hidden_dim),
            })
            self.blocks.append(block)

    def forward(self, x, mask=None):
        """
        Args:
            x: [B, L, D] — input features (batch_first).
            mask: [B, L] — boolean mask where True = padding. Optional.

        Returns:
            [B, L, D] — output features, same shape as input.
        """
        assert x.dim() == 3, f"Expected 3D input [B,L,D], got {x.dim()}D"
        assert x.shape[-1] == self.hidden_dim, (
            f"Last dim must be {self.hidden_dim}, got {x.shape[-1]}"
        )
        spatial = self.operator == 'conv2d_time_feature'
        if mask is not None:
            if mask.shape != x.shape[:2] or mask.dtype != torch.bool or mask.device != x.device:
                raise ValueError('CNN mask must be bool [B,L] on the input device; True=padding')
            # Mask BEFORE convolution too, including nonfinite padded inputs.
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)

        for block in self.blocks:
            residual = x

            # Transpose to channels-first for Conv1d: [B, L, D] → [B, D, L]
            z = x.transpose(1, 2)

            # Sub-layer 1: 1x1 Conv → GLU → LayerNorm
            z = block["conv1"](z)            # [B, 2*expanded, L]
            z = block["glu"](z)              # [B, expanded, L]
            z = z.transpose(1, 2)            # [B, L, expanded]
            z = block["ln1"](z)
            # Bias/LayerNorm can recreate nonzero padding. Remove it before
            # the next temporal convolution, for Conv1d AND Conv2d.
            if mask is not None:z = z.masked_fill(mask.unsqueeze(-1), 0.0)
            z = z.transpose(1, 2)            # [B, expanded, L]

            # Sub-layer 2: 3x3 DWConv → ReLU → LayerNorm
            if spatial:
                # Explicit assumption: one map [B,1,L,expanded_features]. A real
                # k x k kernel moves across both axes. No singleton fake spatial axis.
                # groups=1 is depthwise for this one-map layout, not a claim that
                # the author's unspecified channel/layout choices are reproduced.
                z = block['conv2'](z.transpose(1, 2).unsqueeze(1)).squeeze(1).transpose(1, 2)
            else:
                z = block["conv2"](z)            # [B, expanded, L]
            z = torch.relu(z)
            z = z.transpose(1, 2)            # [B, L, expanded]
            z = block["ln2"](z)
            # Bias/LayerNorm can recreate nonzero padding. Remove it before
            # the next temporal convolution, for Conv1d AND Conv2d.
            if mask is not None:z = z.masked_fill(mask.unsqueeze(-1), 0.0)
            z = z.transpose(1, 2)            # [B, expanded, L]

            # Sub-layer 3: 1x1 Conv → ReLU → LayerNorm
            z = block["conv3"](z)            # [B, D, L]
            z = torch.relu(z)
            z = z.transpose(1, 2)            # [B, L, D]
            z = block["ln3"](z)

            # Residual connection: x = x + dropout(block(x))
            x = residual + self.dropout(z)

            # Zero out padding positions
            if mask is not None:
                x = x.masked_fill(mask.unsqueeze(-1), 0.0)

        return x
