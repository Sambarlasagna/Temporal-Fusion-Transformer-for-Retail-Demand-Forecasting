"""Minimal Temporal Fusion Transformer (TFT) architecture with explainability."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRN(nn.Module):
    """Gated Residual Network with LayerNorm and optional residual projection."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.fc2 = nn.Linear(output_dim, output_dim)
        self.gate = nn.Linear(output_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.project_residual = (
            nn.Linear(input_dim, output_dim) if input_dim != output_dim else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.project_residual is None else self.project_residual(x)
        x = F.elu(self.fc1(x))
        x = self.fc2(x)
        gate = torch.sigmoid(self.gate(x))
        x = gate * x + (1.0 - gate) * residual
        return self.layer_norm(x)


class QuantileLoss(nn.Module):
    """Pinball loss averaged across target quantiles [q10, q50, q90]."""

    def __init__(self, quantiles=None):
        super().__init__()
        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.unsqueeze(-1)
        errors = target - preds
        q = self.quantiles.view(1, 1, -1)
        loss = torch.where(errors >= 0, q * errors, (q - 1.0) * errors)
        return loss.mean()


class VariableSelectionNetwork(nn.Module):
    """Selects salient features per time step conditioned on static context."""

    def __init__(self, num_features: int, d_model: int, context_dim: int | None = None):
        super().__init__()
        self.num_features = num_features
        self.feature_grns = nn.ModuleList([GRN(d_model, d_model) for _ in range(num_features)])
        self.weight_grn = GRN(d_model, d_model)
        self.weight_layer = nn.Linear(d_model, num_features)
        self.context_proj = nn.Linear(context_dim, d_model) if context_dim else None

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        transformed = torch.stack(
            [self.feature_grns[i](x[:, :, i, :]) for i in range(self.num_features)],
            dim=2,
        )
        context_vec = (
            self.context_proj(context).unsqueeze(1)
            if (self.context_proj is not None and context is not None)
            else 0
        )
        weight_context = self.weight_grn(transformed.mean(dim=2) + context_vec)
        weights = torch.softmax(self.weight_layer(weight_context), dim=-1)  # [B, T, F]
        output = (transformed * weights.unsqueeze(-1)).sum(dim=2)
        return output, weights


class FeatureEncoder(nn.Module):
    """Projects each scalar feature channel independently into d_model space."""

    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        self.encoders = nn.ModuleList([nn.Linear(1, d_model) for _ in range(num_features)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [enc(x[:, :, i : i + 1]) for i, enc in enumerate(self.encoders)], dim=2
        )


class TemporalAttention(nn.Module):
    """Multi-head self-attention across the concatenated past+future timeline."""

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, need_weights: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_weights = self.attn(
            x, x, x, need_weights=need_weights, average_attn_weights=True
        )
        return self.layer_norm(x + attn_out), attn_weights


class MinimalTFT(nn.Module):
    """Lightweight Temporal Fusion Transformer outputting [B, forecast_len, num_quantiles]."""

    def __init__(
        self,
        num_items: int,
        num_stores: int,
        num_cats: int,
        num_states: int,
        past_dim: int,
        future_dim: int,
        forecast_len: int = 28,
        d_model: int = 64,
        num_heads: int = 4,
        num_quantiles: int = 3,
    ):
        super().__init__()
        self.forecast_len = forecast_len
        self.d_model = d_model

        self.item_emb = nn.Embedding(num_items, d_model)
        self.store_emb = nn.Embedding(num_stores, d_model)
        self.cat_emb = nn.Embedding(num_cats, d_model)
        self.state_emb = nn.Embedding(num_states, d_model)
        self.static_proj = nn.Linear(d_model * 4, d_model)

        self.past_encoder = FeatureEncoder(past_dim, d_model)
        self.future_encoder = FeatureEncoder(future_dim, d_model)

        self.past_vsn = VariableSelectionNetwork(past_dim, d_model, context_dim=d_model)
        self.future_vsn = VariableSelectionNetwork(future_dim, d_model, context_dim=d_model)

        self.seq_encoder = nn.LSTM(d_model, d_model, batch_first=True)
        self.temporal_attn1 = TemporalAttention(d_model, num_heads)
        self.temporal_attn2 = TemporalAttention(d_model, num_heads)
        self.dropout = nn.Dropout(0.1)
        self.layernorm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, num_quantiles)

    def forward(
        self,
        static: torch.Tensor,
        past: torch.Tensor,
        future: torch.Tensor,
        return_explainability: bool = False,
    ):
        t_hist = past.shape[1]

        static_emb = self.static_proj(
            torch.cat(
                [
                    self.item_emb(static[:, 0]),
                    self.store_emb(static[:, 1]),
                    self.cat_emb(static[:, 2]),
                    self.state_emb(static[:, 3]),
                ],
                dim=-1,
            )
        )

        past_sel, past_weights = self.past_vsn(self.past_encoder(past), context=static_emb)
        future_sel, future_weights = self.future_vsn(
            self.future_encoder(future), context=static_emb
        )

        past_encoded, _ = self.seq_encoder(past_sel)
        temporal_input = torch.cat([past_encoded, future_sel[:, t_hist:]], dim=1)
        temporal_input = self.layernorm(temporal_input + static_emb.unsqueeze(1))

        attn_out, _ = self.temporal_attn1(temporal_input, need_weights=False)
        attn_out = self.dropout(attn_out)
        attn_out, attn_weights = self.temporal_attn2(attn_out, need_weights=return_explainability)

        forecast = self.output_layer(attn_out[:, -self.forecast_len :])
        if return_explainability:
            return forecast, {
                "past_vsn_weights": past_weights,
                "future_vsn_weights": future_weights,
                "temporal_attn_weights": attn_weights,
            }
        return forecast

