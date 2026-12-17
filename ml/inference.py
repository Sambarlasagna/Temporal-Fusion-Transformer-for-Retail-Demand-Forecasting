"""Inference service wrapping MinimalTFT and precomputed M5 artifact bundle."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ml.data import KNOWN_CALENDAR_COLS, PAST_FEATURE_NAMES
from ml.model import MinimalTFT


class RetailForecastService:
    """Loads tft_28d_bundle.pt + m5_inference_data.npz for fast CPU/GPU SKU forecasting."""

    def __init__(self, artifacts_dir: str | Path = "artifacts", device: str | None = None):
        self.artifacts_dir = Path(artifacts_dir)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        bundle = torch.load(
            self.artifacts_dir / "tft_28d_bundle.pt",
            map_location=self.device,
            weights_only=False,
        )
        self.config = bundle["config"]
        self.vocab = bundle["vocab_sizes"]

        self.model = MinimalTFT(
            num_items=self.vocab["num_items"],
            num_stores=self.vocab["num_stores"],
            num_cats=self.vocab["num_cats"],
            num_states=self.vocab["num_states"],
            past_dim=self.config["past_dim"],
            future_dim=self.config["future_dim"],
            forecast_len=self.config["forecast_len"],
            d_model=self.config["d_model"],
            num_heads=self.config["num_heads"],
            num_quantiles=self.config["num_quantiles"],
        ).to(self.device)
        self.model.load_state_dict(bundle["model_state_dict"])
        self.model.eval()

        data = np.load(self.artifacts_dir / "m5_inference_data.npz", allow_pickle=True)
        self.sales_values = data["sales_values"]
        self.means = data["means"]
        self.stds = data["stds"]
        self.past_features = data["past_features"]
        self.known_features = data["known_features"]
        self.prices_matrix = data["prices_matrix"]
        self.prices_norm = data["prices_norm"]
        self.price_means = data["price_means"]
        self.price_stds = data["price_stds"]
        self.static_features = data["static_features"]
        self.dates = [str(d) for d in data["dates"]]
        self.series_meta = pd.read_csv(self.artifacts_dir / "series_meta.csv")

        self.history = int(self.config["history"])
        self.forecast_len = int(self.config["forecast_len"])

    @torch.no_grad()
    def predict_series(
        self,
        series_idx: int,
        price_override: float | None = None,
        return_explainability: bool = False,
    ) -> dict:
        """Predict 28-day q10/q50/q90 demand for a single series index."""
        t_total = self.past_features.shape[1]
        t_anchor = t_total - self.forecast_len
        t_start = t_anchor - self.history

        past_np = self.past_features[series_idx, t_start:t_anchor, :]
        known_np = self.known_features[t_start : t_anchor + self.forecast_len, :]
        price_np = self.prices_norm[series_idx, t_start : t_anchor + self.forecast_len].copy()

        if price_override is not None:
            norm_override = (float(price_override) - float(self.price_means[series_idx, 0])) / float(
                self.price_stds[series_idx, 0]
            )
            price_np[self.history :] = norm_override

        future_np = np.concatenate([known_np, price_np[:, None]], axis=-1)

        static_t = torch.tensor(self.static_features[series_idx : series_idx + 1], dtype=torch.long, device=self.device)
        past_t = torch.tensor(past_np[None, :, :], dtype=torch.float32, device=self.device)
        future_t = torch.tensor(future_np[None, :, :], dtype=torch.float32, device=self.device)

        if return_explainability:
            preds, expl = self.model(static_t, past_t, future_t, return_explainability=True)
        else:
            preds = self.model(static_t, past_t, future_t)
            expl = None

        mean_val = float(self.means[series_idx, 0])
        std_val = float(self.stds[series_idx, 0])
        preds_raw = np.maximum(0.0, preds[0].cpu().numpy() * std_val + mean_val)
        # Enforce quantile monotonicity q10 <= q50 <= q90
        preds_raw = np.sort(preds_raw, axis=-1)

        out = {
            "series_idx": int(series_idx),
            "dates": self.dates[t_anchor : t_anchor + self.forecast_len],
            "q10": [round(float(x), 2) for x in preds_raw[:, 0]],
            "q50": [round(float(x), 2) for x in preds_raw[:, 1]],
            "q90": [round(float(x), 2) for x in preds_raw[:, 2]],
            "actuals": [round(float(x), 2) for x in self.sales_values[series_idx, t_anchor : t_anchor + self.forecast_len]],
            "base_price": round(float(self.prices_matrix[series_idx, t_anchor]), 2),
        }

        if expl is not None:
            past_w = expl["past_vsn_weights"][0].mean(dim=0).cpu().numpy()
            fut_w = expl["future_vsn_weights"][0, self.history :].mean(dim=0).cpu().numpy()
            future_names = KNOWN_CALENDAR_COLS + ["sell_price"]
            out["explainability"] = {
                "past_features": [
                    {"name": n, "weight": round(float(w), 4)}
                    for n, w in zip(PAST_FEATURE_NAMES, past_w)
                ],
                "future_features": [
                    {"name": n, "weight": round(float(w), 4)}
                    for n, w in zip(future_names, fut_w)
                ],
            }
        return out

