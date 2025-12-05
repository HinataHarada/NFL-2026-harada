"""
Spatio-Temporal Transformer with Multi-Task Learning
NEW VERSION with:
- Coverage classification (team_coverage_type)
- Route classification (route_of_targeted_receiver)
- Cross-attention for dynamic player feature extraction
- Multi-task feature integration into trajectory prediction
"""

import torch
import torch.nn as nn
import math
from .st_transformer import (
    ResidualMLP,
    FactorizedSTLayer,
    PositionalEncoding
)


class MultiTaskSTTransformer(nn.Module):
    """
    ST-Transformer with Multi-Task Learning

    Architecture:
    1. Input: [B, T_obs, 22, E]
    2. ST Layers: Process spatial and temporal relationships
    3. Multi-Task Heads (parallel):
       - Coverage Classification (9 classes)
       - Route Classification (12 classes)
    4. Cross-Attention: Extract target player features
    5. MLP Decoder: Integrate multi-task features → trajectory
    6. Output: [B, T_out, 2]
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.2,
        max_timesteps: int = 55,
        num_coverage_classes: int = 9,  # 8 coverage types + unknown
        num_route_classes: int = 13,     # 12 route types + unknown
    ):
        """
        Args:
            input_dim: Number of input features
            d_model: Transformer hidden dimension
            nhead: Number of attention heads
            num_layers: Number of factorized ST layers
            dropout: Dropout rate
            max_timesteps: Maximum number of timesteps to predict
            num_coverage_classes: Number of coverage classes
            num_route_classes: Number of route classes
        """
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.max_timesteps = max_timesteps
        self.num_layers = num_layers

        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)

        # Positional encodings
        self.temporal_pe = PositionalEncoding(d_model, dropout, max_len=100)
        self.spatial_pe = nn.Parameter(torch.randn(1, 1, 22, d_model) * 0.02)

        # Factorized ST layers
        self.st_layers = nn.ModuleList([
            FactorizedSTLayer(d_model, nhead, dropout)
            for _ in range(num_layers)
        ])

        # Multi-Task Heads (applied after ST encoder)
        # Global pooling for classification tasks
        # Separate intermediate layers for feature extraction
        self.coverage_intermediate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.coverage_classifier = nn.Linear(d_model // 2, num_coverage_classes)

        self.route_intermediate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.route_classifier = nn.Linear(d_model // 2, num_route_classes)

        # Cross-Attention: Extract target player features
        # Query: target player embedding, Keys/Values: all spatio-temporal tokens
        self.player_cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Multi-Query Temporal Attention (for future prediction)
        self.temporal_attention = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.temporal_queries = nn.Parameter(torch.randn(1, max_timesteps, d_model) * 0.02)

        # NOTE: Multi-task features (coverage/route logits) are only used for loss calculation
        # Trajectory prediction uses only player features from cross-attention

        # Deep decoder with ResidualMLP
        self.future_decoder = ResidualMLP(
            input_dim=d_model,
            hidden_dim=d_model * 2,
            output_dim=d_model,
            num_layers=3,
            dropout=dropout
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

    def forward(
        self,
        x: torch.Tensor,
        target_player_idx: torch.Tensor,
        player_mask: torch.Tensor = None,
        frame_mask: torch.Tensor = None,
        num_timesteps: int = None
    ) -> tuple:
        """
        Forward pass with multi-task learning

        Args:
            x: [batch, input_frames, num_players, input_dim]
            target_player_idx: [batch] - token index (0-21) of player_to_predict
            player_mask: [batch, num_players] - True for valid players
            frame_mask: [batch, input_frames] - True for valid frames
            num_timesteps: Number of future timesteps to predict

        Returns:
            trajectory: [batch, num_timesteps, 2] - predicted trajectory
            coverage_logits: [batch, num_coverage_classes]
            route_logits: [batch, num_route_classes]
        """
        batch_size, input_frames, num_players, _ = x.shape

        if num_timesteps is None:
            num_timesteps = self.max_timesteps

        # 1. Project input
        x = self.input_projection(x)  # [B, T, P, D]

        # 2. Add spatial positional encoding
        x = x + self.spatial_pe[:, :, :num_players, :]

        # 3. Apply factorized ST layers
        for layer in self.st_layers:
            x = layer(x, player_mask, frame_mask)  # [B, T, P, D]

        # 4. Multi-Task Heads (Coverage & Route Classification)
        # Global pooling over space and time
        # Masked pooling: only use valid tokens
        if player_mask is not None and frame_mask is not None:
            # Create combined mask: [B, T, P]
            combined_mask = frame_mask.unsqueeze(2) & player_mask.unsqueeze(1)  # [B, T, P]
            mask_expanded = combined_mask.unsqueeze(-1)  # [B, T, P, 1]

            # Masked mean pooling
            masked_x = x * mask_expanded  # [B, T, P, D]
            sum_x = masked_x.sum(dim=[1, 2])  # [B, D]
            count = combined_mask.sum(dim=[1, 2]).unsqueeze(-1).float()  # [B, 1]
            count = torch.clamp(count, min=1e-8)
            global_repr = sum_x / count  # [B, D]
        else:
            global_repr = x.mean(dim=[1, 2])  # [B, D]

        # Get intermediate representations (before final classification layer)
        # These will be used as auxiliary features for trajectory prediction
        coverage_features = self.coverage_intermediate(global_repr)  # [B, d_model//2]
        route_features = self.route_intermediate(global_repr)        # [B, d_model//2]

        coverage_logits = self.coverage_classifier(coverage_features)  # [B, num_coverage_classes]
        route_logits = self.route_classifier(route_features)          # [B, num_route_classes]

        # 5. Cross-Attention: Extract target player features
        # Extract target player embeddings as queries
        # target_player_idx: [B] -> need to gather from x: [B, T, P, D]
        # We need to index: x[batch_idx, :, player_idx, :]
        # Result should be: [B, T, D]
        target_features = []
        for b in range(batch_size):
            target_features.append(x[b, :, target_player_idx[b], :])  # [T, D]
        target_features = torch.stack(target_features)  # [B, T, D]

        # Reshape to [B, T*P, D] for cross-attention
        T, P, D = input_frames, num_players, self.d_model
        x_all = x.reshape(batch_size, T * P, D)  # [B, 220, D]

        # Create key_padding_mask for attention
        if player_mask is not None and frame_mask is not None:
            combined_mask = frame_mask.unsqueeze(2) & player_mask.unsqueeze(1)  # [B, T, P]
            key_padding_mask = ~combined_mask.reshape(batch_size, T * P)  # [B, 220]
        else:
            key_padding_mask = None

        # Cross-attention: target_features attend to all tokens
        player_repr, _ = self.player_cross_attn(
            target_features, x_all, x_all,
            key_padding_mask=key_padding_mask
        )  # [B, T, D]

        # Pool over time to get single player representation
        if frame_mask is not None:
            # Masked mean pooling
            mask_t = frame_mask.unsqueeze(-1)  # [B, T, 1]
            masked_player = player_repr * mask_t
            player_repr = masked_player.sum(dim=1) / (frame_mask.sum(dim=1, keepdim=True).float() + 1e-8)  # [B, D]
        else:
            player_repr = player_repr.mean(dim=1)  # [B, D]

        # 6. Multi-Query Temporal Attention for future prediction
        # Use player_repr as context (multi-task features not used for trajectory)
        # Expand to [B, 1, D] and concatenate with x_all
        context = player_repr.unsqueeze(1)  # [B, 1, D]
        keys_values = torch.cat([context, x_all], dim=1)  # [B, 1+220, D]

        # Extend key_padding_mask
        if key_padding_mask is not None:
            context_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device)  # [B, 1]
            extended_mask = torch.cat([context_mask, key_padding_mask], dim=1)  # [B, 221]
        else:
            extended_mask = None

        # Temporal queries
        queries = self.temporal_queries[:, :num_timesteps, :].expand(batch_size, -1, -1)  # [B, 55, D]

        future_repr, _ = self.temporal_attention(
            queries, keys_values, keys_values,
            key_padding_mask=extended_mask
        )  # [B, 55, D]

        # 8. Deep decoder
        future_repr = self.future_decoder(future_repr)  # [B, 55, D]

        # 9. Predict displacements
        predictions = self.output_head(future_repr)  # [B, 55, 2]

        # 10. Convert to cumulative displacements
        predictions = torch.cumsum(predictions, dim=1)

        return predictions, coverage_logits, route_logits
