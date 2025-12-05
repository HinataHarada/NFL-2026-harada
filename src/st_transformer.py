"""
Spatio-Temporal Transformer for NFL Player Trajectory Prediction (Single Target Version)

IMPROVED APPROACH (Multi-Query Attention):
- Input: [batch, input_frames, 22, features] with player_to_predict identified via index
- ST Layers: Factorized spatial and temporal attention
- Multi-Query Attention: Use ALL 220 tokens (10 frames × 22 players) for prediction
- ResidualMLP Decoder: Deep decoder matching version3 depth
- Output: [batch, output_frames, 2] - single player trajectory

Key improvements over previous version:
- NO information loss: 220 tokens → 55 tokens directly (vs old 220→10→1→55)
- Proper masking: Ignore padding tokens in attention
- Deeper decoder: ResidualMLP with 3 layers (match version3)
"""

import torch
import torch.nn as nn
import math


class ResidualMLP(nn.Module):
    """
    Deep Residual MLP with skip connections (inspired by version3)

    Similar to version3's prediction_head structure for comparable depth
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_layers = num_layers

        # First layer
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Residual layers
        self.residual_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for _ in range(num_layers - 1)
        ])

        # Output projection
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, ..., input_dim]
        Returns:
            x: [B, ..., output_dim]
        """
        # First layer
        x = self.input_layer(x)

        # Residual layers with skip connections
        for layer in self.residual_layers:
            x = x + layer(x)  # Residual connection

        # Output
        x = self.output_layer(x)
        return x


class FutureDecoderLayer(nn.Module):
    """Causal self-attention layer for future timesteps."""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class FactorizedSTTransformerSingleTarget(nn.Module):
    """
    Factorized ST-Transformer for SINGLE player prediction (IMPROVED with Multi-Query)

    Key design:
    1. Input: [B, T_obs, 22, E] - all players (player_to_predict is given by index)
    2. ST Layers: Process spatial and temporal relationships
    3. Cross-Attention: Extract player_to_predict representation from all tokens
    4. Multi-Query Attention: ALL tokens + target context → 55 future tokens
    5. ResidualMLP Decoder: Deep decoder for strong representation
    6. Output: [B, T_out, 2] - single player trajectory
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.2,
        max_timesteps: int = 55,
        decoder_layers: int = 2,
    ):
        """
        Args:
            input_dim: Number of input features
            d_model: Transformer hidden dimension
            nhead: Number of attention heads
            num_layers: Number of factorized ST layers
            dropout: Dropout rate
            max_timesteps: Maximum number of timesteps to predict
            decoder_layers: Number of causal future decoder blocks
        """
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.max_timesteps = max_timesteps
        self.num_layers = num_layers
        self.decoder_layers = decoder_layers

        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)

        # Positional encodings
        self.temporal_pe = PositionalEncoding(d_model, dropout, max_len=100)
        self.spatial_pe = nn.Parameter(torch.randn(1, 1, 22, d_model) * 0.02)  # Learnable

        # Factorized ST layers
        self.st_layers = nn.ModuleList([
            FactorizedSTLayer(d_model, nhead, dropout)
            for _ in range(num_layers)
        ])

        # Cross-Attention to extract target player features
        self.player_cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Multi-Query Temporal Attention (NEW: 55 queries instead of 1)
        # This preserves full spatio-temporal information: [B, T*P=220, D] -> [B, 55, D]
        self.temporal_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.temporal_queries = nn.Parameter(torch.randn(1, max_timesteps, d_model) * 0.02)

        # Deep decoder with ResidualMLP (match version3 depth)
        # version3: 6 encoder + 3 ResidualMLP = 9 layers
        # Current: 4 ST + 3 ResidualMLP + 2 output = 9 layers
        self.future_decoder = ResidualMLP(
            input_dim=d_model,
            hidden_dim=d_model * 2,
            output_dim=d_model,
            num_layers=3,
            dropout=dropout
        )

        # Causal decoder layers over future timesteps
        self.future_decoder_blocks = nn.ModuleList([
            FutureDecoderLayer(d_model, nhead, dropout)
            for _ in range(decoder_layers)
        ])

        # Precompute causal mask for max_timesteps
        self.register_buffer(
            "future_causal_mask",
            torch.triu(torch.ones(max_timesteps, max_timesteps, dtype=torch.bool), diagonal=1),
            persistent=False
        )

        # Output head (single player: 2D output)
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)  # (Δx, Δy)
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _get_future_attn_mask(self, num_timesteps: int) -> torch.Tensor:
        """
        Return causal mask for future decoder (True = mask).
        """
        return self.future_causal_mask[:num_timesteps, :num_timesteps]

    def forward(
        self,
        x: torch.Tensor,
        target_player_idx: torch.Tensor,
        player_mask: torch.Tensor = None,
        frame_mask: torch.Tensor = None,
        num_timesteps: int = None
    ) -> torch.Tensor:
        """
        Forward pass for single player prediction

        Args:
            x: [batch, input_frames, num_players, input_dim]
            target_player_idx: [batch] - token index (0-21) of player_to_predict
            player_mask: [batch, num_players] - True for valid players
            frame_mask: [batch, input_frames] - True for valid frames
            num_timesteps: Number of future timesteps to predict

        Returns:
            predictions: [batch, num_timesteps, 2] - single player trajectory (cumulative Δx, Δy)
        """
        batch_size, input_frames, num_players, _ = x.shape

        if num_timesteps is None:
            num_timesteps = self.max_timesteps

        # 1. Project input
        x = self.input_projection(x)  # [B, T, P, D]

        # 2. Add positional encodings
        # Spatial PE: [1, 1, 22, D] -> broadcast to [B, T, P, D]
        x = x + self.spatial_pe[:, :, :num_players, :]

        # Temporal PE: Need to reshape for temporal encoding
        # x shape: [B, T, P, D]
        # temporal_pe expects [B, T, D], so we process each player separately
        B, T, P, D = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(B * P, T, D)  # [B*P, T, D]
        x_flat = self.temporal_pe(x_flat)  # Add temporal PE
        x = x_flat.reshape(B, P, T, D).permute(0, 2, 1, 3)  # [B, T, P, D]

        # 3. Apply factorized ST layers (process all players with spatial/temporal attention)
        for layer in self.st_layers:
            x = layer(x, player_mask, frame_mask)  # [B, T, P, D]

        # 4. Extract target player features for each frame
        # Gather using target_player_idx to avoid relying on fixed token order
        target_features = []
        for b in range(batch_size):
            target_features.append(x[b, :, target_player_idx[b], :])  # [T, D]
        target_features = torch.stack(target_features)  # [B, T, D]

        # 5. Reshape to [B, T*P, D] to use ALL spatio-temporal tokens
        T, P, D = input_frames, num_players, self.d_model
        x_all = x.reshape(batch_size, T * P, D)  # [B, 220, D]

        # 6. Create combined mask for attention (CRITICAL: ignore padding tokens)
        if player_mask is not None and frame_mask is not None:
            # player_mask: [B, P] - True for valid players
            # frame_mask: [B, T] - True for valid frames
            # Combine: [B, T, P] where True = valid token
            combined_mask = frame_mask.unsqueeze(2) & player_mask.unsqueeze(1)  # [B, T, P]

            key_padding_mask = ~combined_mask.reshape(batch_size, T * P)  # [B, 220]
        else:
            key_padding_mask = None

        # 7. Cross-attention: target features attend to all tokens to build player-specific context
        player_repr, _ = self.player_cross_attn(
            target_features, x_all, x_all,
            key_padding_mask=key_padding_mask
        )  # [B, T, D]

        # 8. Pool over time to get a single target player representation
        if frame_mask is not None:
            mask_t = frame_mask.unsqueeze(-1)  # [B, T, 1]
            masked_player = player_repr * mask_t
            player_repr = masked_player.sum(dim=1) / (frame_mask.sum(dim=1, keepdim=True).float() + 1e-8)  # [B, D]
        else:
            player_repr = player_repr.mean(dim=1)  # [B, D]

        # 9. Multi-Query Attention: 55 queries attend to target context + ALL tokens
        context = player_repr.unsqueeze(1)  # [B, 1, D]
        keys_values = torch.cat([context, x_all], dim=1)  # [B, 1+T*P, D]

        if key_padding_mask is not None:
            context_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device)  # [B, 1]
            extended_mask = torch.cat([context_mask, key_padding_mask], dim=1)  # [B, 1+T*P]
        else:
            extended_mask = None

        queries = self.temporal_queries[:, :num_timesteps, :].expand(batch_size, -1, -1)  # [B, 55, D]
        future_repr, _ = self.temporal_attention(
            queries, keys_values, keys_values,
            key_padding_mask=extended_mask  # Ignore invalid tokens!
        )  # [B, 55, D]

        # 10. Causal decoder over future timesteps
        if self.decoder_layers > 0:
            future_attn_mask = self._get_future_attn_mask(num_timesteps)
            for layer in self.future_decoder_blocks:
                future_repr = layer(future_repr, attn_mask=future_attn_mask)

        # 11. Deep decoder (ResidualMLP with 3 layers)
        future_repr = self.future_decoder(future_repr)  # [B, 55, D]

        # 12. Predict displacements
        predictions = self.output_head(future_repr)  # [B, 55, 2]

        # 13. Convert to cumulative displacements
        predictions = torch.cumsum(predictions, dim=1)

        return predictions


class FactorizedSTLayer(nn.Module):
    """Single factorized ST layer: Temporal → Spatial"""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.temporal_attn = TemporalAttentionLayer(d_model, nhead, dropout)
        self.spatial_attn = SpatialAttentionLayer(d_model, nhead, dropout)

    def forward(self, x: torch.Tensor, player_mask: torch.Tensor = None, frame_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [batch, time, players, d_model]
            player_mask: [batch, players]
            frame_mask: [batch, time] - True for valid frames
        Returns:
            x: [batch, time, players, d_model]
        """
        x = self.temporal_attn(x, frame_mask)
        x = self.spatial_attn(x, player_mask)
        return x


class TemporalAttentionLayer(nn.Module):
    """Temporal attention: each player attends to its own past"""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.d_model = d_model

        # Self-attention over time
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [batch, time, players, d_model]
            frame_mask: [batch, time] - True for valid frames, False for padding
        Returns:
            x: [batch, time, players, d_model]
        """
        B, T, P, D = x.shape

        # Reshape: treat each player independently
        x_flat = x.reshape(B * P, T, D)  # [B*P, T, D]

        # Create key_padding_mask from frame_mask
        # key_padding_mask: True for positions to IGNORE (padding)
        if frame_mask is not None:
            # [batch, time] → [batch, 1, time] → [batch, players, time] → [batch*players, time]
            key_padding_mask = ~frame_mask.unsqueeze(1).expand(-1, P, -1).reshape(B * P, T)
        else:
            key_padding_mask = None

        # Self-attention over time
        attn_out, _ = self.self_attn(x_flat, x_flat, x_flat, key_padding_mask=key_padding_mask)
        x_flat = self.norm1(x_flat + attn_out)

        # FFN
        x_flat = self.norm2(x_flat + self.ffn(x_flat))

        # Reshape back
        x = x_flat.reshape(B, T, P, D)

        return x


class SpatialAttentionLayer(nn.Module):
    """Spatial attention: players interact within each frame"""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.d_model = d_model

        # Self-attention over players
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, player_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [batch, time, players, d_model]
            player_mask: [batch, players] - True for valid
        Returns:
            x: [batch, time, players, d_model]
        """
        B, T, P, D = x.shape

        # Reshape: treat each frame independently
        x_flat = x.reshape(B * T, P, D)  # [B*T, P, D]

        # Create key padding mask
        if player_mask is not None:
            # Expand to all frames
            key_padding_mask = ~player_mask.unsqueeze(1).expand(-1, T, -1)  # [B, T, P]
            key_padding_mask = key_padding_mask.reshape(B * T, P)  # [B*T, P]
        else:
            key_padding_mask = None

        # Self-attention over players
        attn_out, _ = self.self_attn(
            x_flat, x_flat, x_flat,
            key_padding_mask=key_padding_mask
        )
        x_flat = self.norm1(x_flat + attn_out)

        # FFN
        x_flat = self.norm2(x_flat + self.ffn(x_flat))

        # Reshape back
        x = x_flat.reshape(B, T, P, D)

        return x


class PositionalEncoding(nn.Module):
    """
    Positional encoding for sequence information

    Uses sinusoidal encoding: PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
                              PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )  # [d_model/2]

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter, but part of state_dict)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]

        Returns:
            x with positional encoding added
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)
