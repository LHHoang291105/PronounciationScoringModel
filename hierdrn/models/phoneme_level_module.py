"""C2-K: reused legacy baseline; see StressLPR_C2K provenance and parity reports."""
import torch
import torch.nn as nn

class PhonemeLevelModule(nn.Module):
    """
    Phoneme-level Module for HierDRN-inspired pronunciation assessment model.
    Receives x1 from Input Fusion Encoder.
    Concatenates 3 trainable tokens (representing Total, Accuracy, and Stress strategies),
    processes the sequence with a non-bidirectional LSTM and Multi-Head Self-Attention (MHSA)
    to model sequence dependencies and global contexts, and then separates the strategy tokens
    from the processed phoneme features (phn_out).
    """
    def __init__(self, hidden_dim=128, num_heads=4, dropout=0.1, *, recurrent_type="lstm", use_cat_projection=False, use_residual=True, use_layernorm=True, use_mhsa=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.use_residual = use_residual
        if type(use_mhsa) is not bool:raise ValueError('use_mhsa must be bool')
        self.use_mhsa = use_mhsa

        # 3 Trainable strategy tokens (T: Total, I: Accuracy, R: Stress)
        self.phn_strategy_tokens = nn.Parameter(torch.randn(3, hidden_dim) * 0.02)
        self.cat_projection = nn.Linear(hidden_dim, hidden_dim) if use_cat_projection else nn.Identity()

        # Sequential sequence modeling
        self.recurrent_type=recurrent_type
        if recurrent_type in ("lstm","bilstm"):
            self.lstm=nn.LSTM(input_size=hidden_dim,
                hidden_size=hidden_dim//2 if recurrent_type=="bilstm" else hidden_dim,
                num_layers=1,batch_first=True,bidirectional=recurrent_type=="bilstm")
        elif recurrent_type=="gru":
            self.gru=nn.GRU(input_size=hidden_dim,hidden_size=hidden_dim,
                num_layers=1,batch_first=True,bidirectional=False)
        elif recurrent_type!="none":raise ValueError("Unknown recurrent type")

        # Global sequence modeling
        self.mhsa = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        ) if use_mhsa else None

        self.norm = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, phone_mask):
        """
        Args:
            x1 (torch.Tensor): [B, L, D] (Output from Input Fusion Encoder)
            phone_mask (torch.Tensor): [B, L] (True = padding, False = valid phone)

        Returns:
            dict: {
                "phn_out": Fused phoneme features [B, L, D]
                "phn_cls_T": Strategy token for Total [B, 1, D]
                "phn_cls_I": Strategy token for Accuracy [B, 1, D]
                "phn_cls_R": Strategy token for Stress [B, 1, D]
                "phn_cls_all": All strategy tokens stacked [B, 3, D]
                "phn_input": Concat pre-LSTM sequence [B, L+3, D]
                "phn_lstm_out": LSTM output sequence [B, L+3, D]
                "phn_ctx": Pre-split contextualized sequence [B, L+3, D]
                "phn_mask": Extended mask with 3 False values prepended [B, L+3]
            }
        """
        B, L, D = x1.shape

        # 1. Expand and prepend the 3 strategy tokens
        strategy_tokens = self.phn_strategy_tokens.unsqueeze(0).expand(B, -1, -1) # [B, 3, D]
        phn_input = torch.cat([strategy_tokens, x1], dim=1)                  # [B, L+3, D]
        phn_input = self.cat_projection(phn_input)

        # 2. Extend the key padding mask to cover the 3 strategy tokens (which are always valid)
        cls_mask = torch.zeros(B, 3, dtype=torch.bool, device=phone_mask.device)
        phn_mask_ext = torch.cat([cls_mask, phone_mask], dim=1)         # [B, L+3]

        # Mandatory mask assertions
        assert phn_mask_ext.shape == (B, L + 3)
        assert phn_mask_ext[:, :3].sum().item() == 0
        assert torch.equal(phn_mask_ext[:, 3:], phone_mask)

        # 3. Packed sequence LSTM processing
        valid_lengths = (~phone_mask).sum(dim=1) + 3 # [B]

        if self.recurrent_type=="none":
            lstm_out=phn_input.masked_fill(phn_mask_ext.unsqueeze(-1),0.0)
        else:
            packed=nn.utils.rnn.pack_padded_sequence(phn_input,valid_lengths.cpu(),
                batch_first=True,enforce_sorted=False)
            recurrent=self.gru if self.recurrent_type=="gru" else self.lstm
            packed_out,_=recurrent(packed)
            lstm_out,_=nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=L+3)

        # 4. Multi-Head Self-Attention processing
        if self.use_mhsa:
            attn_out, _ = self.mhsa(
                lstm_out,
                lstm_out,
                lstm_out,
                key_padding_mask=phn_mask_ext,
                need_weights=True
            )
            # Residual is around attention, so it exists only with that branch.
            phn_ctx = self.norm((lstm_out if self.use_residual else 0) + self.dropout(attn_out))
        else:
            # Direct bypass: keep output dropout/norm without adding GRU to itself.
            phn_ctx = self.norm(self.dropout(lstm_out))

        # 6. Separate the 3 strategy tokens and phoneme sequence features
        phn_strategy_T = phn_ctx[:, 0:1, :]
        phn_strategy_I = phn_ctx[:, 1:2, :]
        phn_strategy_R = phn_ctx[:, 2:3, :]
        phn_strategy_all = phn_ctx[:, :3, :]

        phn_out = phn_ctx[:, 3:, :]
        phn_out = phn_out.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        return {
            "phn_out": phn_out,
            "phn_strategy_T": phn_strategy_T,
            "phn_strategy_I": phn_strategy_I,
            "phn_strategy_R": phn_strategy_R,
            "phn_strategy_all": phn_strategy_all,
            "phn_input": phn_input,
            "phn_lstm_out": lstm_out,
            "phn_ctx": phn_ctx,
            "phn_mask": phn_mask_ext
        }
