"""M5 dataset loading, feature engineering, normalization, and RMSSE metrics."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

KNOWN_CALENDAR_COLS = [
    "day_of_week",
    "week_of_year",
    "month",
    "is_weekend",
    "snap",
    "is_sporting",
    "is_cultural",
    "is_national",
    "is_religious",
]

PAST_FEATURE_NAMES = [
    "raw_sales",
    "rolling_mean_7d",
    "rolling_std_7d",
    "lag_1",
    "lag_7",
]


@dataclass
class M5Bundle:
    """Processed M5 arrays, encoders, and metadata for training and inference."""

    sales_values: np.ndarray
    sales_norm: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    past_features: np.ndarray
    known_features: np.ndarray
    prices_matrix: np.ndarray
    prices_norm: np.ndarray
    price_means: np.ndarray
    price_stds: np.ndarray
    static_features: np.ndarray
    rmsse_denoms: np.ndarray
    dates: list[str]
    series_meta: pd.DataFrame
    vocab_sizes: dict[str, int]


def compute_past_features(sales_norm: np.ndarray) -> np.ndarray:
    """Precompute [N, T, 5] past channels: raw, 7d mean/std, lag-1, lag-7."""
    n_series, n_days = sales_norm.shape
    features = np.zeros((n_series, n_days, 5), dtype=np.float32)
    df = pd.DataFrame(sales_norm)
    features[:, :, 0] = sales_norm
    features[:, :, 1] = df.T.rolling(7, min_periods=1).mean().T.values
    features[:, :, 2] = df.T.rolling(7, min_periods=1).std().fillna(0).T.values
    features[:, 1:, 3] = sales_norm[:, :-1]
    features[:, 7:, 4] = sales_norm[:, :-7]
    return features


def compute_rmsse_denominator(train_raw: np.ndarray) -> np.ndarray:
    """Compute per-series M5 RMSSE denominator from raw historical sales."""
    diffs = np.diff(train_raw, axis=1) ** 2
    denom = np.mean(diffs, axis=1, keepdims=True)
    return np.maximum(denom, 1e-6)


def compute_rmsse(y_true_raw: np.ndarray, y_pred_raw: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """Compute per-sample RMSSE given raw actuals, predictions, and denominators."""
    mse = np.mean((y_true_raw - y_pred_raw) ** 2, axis=1, keepdims=True)
    return np.sqrt(mse / denom).squeeze(-1)


def load_m5_bundle(
    data_dir: str | Path = ".",
    max_series: int = 10000,
    num_days: int = 400,
) -> M5Bundle:
    """Load and align M5 sales, calendar, and sell_prices for the last `num_days`."""
    data_path = Path(data_dir)
    sales = pd.read_csv(data_path / "sales_train_validation.csv")
    calendar = pd.read_csv(data_path / "calendar.csv")
    prices_df = pd.read_csv(data_path / "sell_prices.csv")

    sales = sales.iloc[:max_series].copy()
    day_cols = [c for c in sales.columns if c.startswith("d_")][-num_days:]

    calendar["date"] = pd.to_datetime(calendar["date"])
    calendar["day_of_week"] = calendar["date"].dt.weekday
    calendar["week_of_year"] = calendar["date"].dt.isocalendar().week.astype(int)
    calendar["month"] = calendar["date"].dt.month
    calendar["is_weekend"] = calendar["day_of_week"].isin([5, 6]).astype(int)
    calendar["snap"] = (
        calendar["snap_CA"] | calendar["snap_TX"] | calendar["snap_WI"]
    ).astype(int)
    calendar["is_sporting"] = (calendar["event_type_1"] == "Sporting").astype(int)
    calendar["is_cultural"] = (calendar["event_type_1"] == "Cultural").astype(int)
    calendar["is_national"] = (calendar["event_type_1"] == "National").astype(int)
    calendar["is_religious"] = (calendar["event_type_1"] == "Religious").astype(int)

    cal_aligned = calendar.set_index("d").loc[day_cols]
    dates = cal_aligned["date"].dt.strftime("%Y-%m-%d").tolist()
    known_features = cal_aligned[KNOWN_CALENDAR_COLS].values.astype(np.float32)

    sales_values = sales[day_cols].values.astype(np.float32)
    means = sales_values.mean(axis=1, keepdims=True)
    stds = sales_values.std(axis=1, keepdims=True) + 1e-6
    sales_norm = (sales_values - means) / stds

    # Align weekly sell prices to each day in day_cols
    keys = sales[["store_id", "item_id"]].drop_duplicates()
    prices_subset = pd.merge(keys, prices_df, on=["store_id", "item_id"], how="inner")
    prices_pivot = prices_subset.pivot_table(
        index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price"
    )
    prices_aligned = (
        pd.merge(
            sales[["store_id", "item_id"]],
            prices_pivot.reset_index(),
            on=["store_id", "item_id"],
            how="left",
        )
        .drop(columns=["store_id", "item_id"])
    )
    cal_wks = cal_aligned["wm_yr_wk"].values
    prices_matrix = np.zeros((len(sales), len(cal_wks)), dtype=np.float32)
    for i, wk in enumerate(cal_wks):
        if wk in prices_aligned.columns:
            prices_matrix[:, i] = prices_aligned[wk].values
    prices_matrix = pd.DataFrame(prices_matrix).ffill(axis=1).bfill(axis=1).fillna(0).values.astype(np.float32)
    price_means = prices_matrix.mean(axis=1, keepdims=True)
    price_stds = prices_matrix.std(axis=1, keepdims=True) + 1e-6
    prices_norm = (prices_matrix - price_means) / price_stds

    series_meta = sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    static_cols = ["item_id", "store_id", "cat_id", "state_id"]
    static_codes = np.column_stack(
        [series_meta[col].astype("category").cat.codes.values for col in static_cols]
    ).astype(np.int64)

    vocab_sizes = {
        "num_items": int(series_meta["item_id"].nunique()),
        "num_stores": int(series_meta["store_id"].nunique()),
        "num_cats": int(series_meta["cat_id"].nunique()),
        "num_states": int(series_meta["state_id"].nunique()),
    }

    past_features = compute_past_features(sales_norm)
    rmsse_denoms = compute_rmsse_denominator(sales_values)

    return M5Bundle(
        sales_values=sales_values,
        sales_norm=sales_norm,
        means=means,
        stds=stds,
        past_features=past_features,
        known_features=known_features,
        prices_matrix=prices_matrix,
        prices_norm=prices_norm,
        price_means=price_means,
        price_stds=price_stds,
        static_features=static_codes,
        rmsse_denoms=rmsse_denoms,
        dates=dates,
        series_meta=series_meta,
        vocab_sizes=vocab_sizes,
    )


class M5Dataset(Dataset):
    """Sliding-window PyTorch Dataset over M5Bundle arrays."""

    def __init__(
        self,
        past_features: np.ndarray,
        known_features: np.ndarray,
        sales_norm: np.ndarray,
        prices_norm: np.ndarray | None = None,
        history: int = 90,
        forecast: int = 28,
        t_start: int | None = None,
        t_end: int | None = None,
    ):
        self.past = past_features
        self.known = known_features
        self.target = sales_norm
        self.prices = prices_norm
        self.history = history
        self.forecast = forecast
        self.n_series, self.n_days = sales_norm.shape

        self.t_start = t_start if t_start is not None else self.history
        self.t_end = t_end if t_end is not None else (self.n_days - self.forecast)
        self.time_steps = self.t_end - self.t_start
        self.total_samples = self.n_series * self.time_steps

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int):
        series_idx = idx // self.time_steps
        time_offset = idx % self.time_steps
        t = self.t_start + time_offset

        past_tensor = torch.from_numpy(self.past[series_idx, t - self.history : t, :]).float()
        known_tensor = torch.from_numpy(self.known[t - self.history : t + self.forecast]).float()
        if self.prices is not None:
            price_window = self.prices[series_idx, t - self.history : t + self.forecast]
            price_tensor = torch.from_numpy(price_window).float().unsqueeze(-1)
            known_tensor = torch.cat([known_tensor, price_tensor], dim=-1)

        target_tensor = torch.from_numpy(self.target[series_idx, t : t + self.forecast]).float()
        return series_idx, past_tensor, known_tensor, target_tensor

