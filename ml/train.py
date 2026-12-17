"""Reproducible 28-day MinimalTFT training, evaluation, and artifact export script."""

import argparse
import json
from pathlib import Path
import time
import mlflow
import numpy as np
import torch

from ml.data import (
    KNOWN_CALENDAR_COLS,
    PAST_FEATURE_NAMES,
    compute_rmsse,
    load_m5_bundle,
)
from ml.model import MinimalTFT, QuantileLoss


def build_window_indices(
    n_series: int, t_start: int, t_end: int, stride: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flat (series_idx, t) index tensors for sliding windows in [t_start, t_end)."""
    s = torch.arange(n_series, dtype=torch.long)
    t = torch.arange(t_start, t_end, stride, dtype=torch.long)
    grid_s, grid_t = torch.meshgrid(s, t, indexing="ij")
    return grid_s.reshape(-1), grid_t.reshape(-1)


def gather_batch(
    s_idx: torch.Tensor,
    t_idx: torch.Tensor,
    past_t: torch.Tensor,
    known_t: torch.Tensor,
    prices_t: torch.Tensor,
    sales_t: torch.Tensor,
    history: int,
    forecast_len: int,
):
    """Vectorized slice of [B, history, 5], [B, history+forecast, F], [B, forecast] on device."""
    hist_offsets = torch.arange(-history, 0, device=past_t.device)
    fut_offsets = torch.arange(-history, forecast_len, device=past_t.device)
    tgt_offsets = torch.arange(0, forecast_len, device=past_t.device)

    t_hist = t_idx.unsqueeze(1) + hist_offsets.unsqueeze(0)   # [B, H]
    t_fut = t_idx.unsqueeze(1) + fut_offsets.unsqueeze(0)     # [B, H+F]
    t_tgt = t_idx.unsqueeze(1) + tgt_offsets.unsqueeze(0)     # [B, F]

    s_hist = s_idx.unsqueeze(1)
    past_b = past_t[s_hist, t_hist]                           # [B, H, 5]
    cal_b = known_t[t_fut]                                    # [B, H+F, 9]
    price_b = prices_t[s_hist, t_fut].unsqueeze(-1)           # [B, H+F, 1]
    future_b = torch.cat([cal_b, price_b], dim=-1)            # [B, H+F, 10]
    target_b = sales_t[s_hist, t_tgt]                         # [B, F]
    return past_b, future_b, target_b


@torch.no_grad()
def evaluate_split(
    model: MinimalTFT,
    s_all: torch.Tensor,
    t_all: torch.Tensor,
    static_tensor: torch.Tensor,
    past_t: torch.Tensor,
    known_t: torch.Tensor,
    prices_t: torch.Tensor,
    sales_t: torch.Tensor,
    means: np.ndarray,
    stds: np.ndarray,
    rmsse_denoms: np.ndarray,
    history: int,
    forecast_len: int,
    batch_size: int,
) -> dict:
    """Evaluate TFT against last-day naive and lag-7 seasonal naive baselines."""
    model.eval()
    all_ids, all_preds, all_trues, all_naive, all_seasonal = [], [], [], [], []
    n_samples = s_all.shape[0]

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        s_b = s_all[start:end]
        t_b = t_all[start:end]
        past_b, future_b, target_b = gather_batch(
            s_b, t_b, past_t, known_t, prices_t, sales_t, history, forecast_len
        )
        outputs = model(static_tensor[s_b], past_b, future_b)
        median_preds = outputs[:, :, 1]

        naive = past_b[:, -1, 0].unsqueeze(1).expand(-1, forecast_len)
        last_7 = past_b[:, -7:, 0]
        repeats = (forecast_len + 6) // 7
        seasonal = last_7.repeat(1, repeats)[:, :forecast_len]

        all_ids.append(s_b.cpu())
        all_preds.append(median_preds.cpu())
        all_trues.append(target_b.cpu())
        all_naive.append(naive.cpu())
        all_seasonal.append(seasonal.cpu())

    ids_np = torch.cat(all_ids).numpy()
    preds_np = torch.cat(all_preds).numpy()
    trues_np = torch.cat(all_trues).numpy()
    naive_np = torch.cat(all_naive).numpy()
    seasonal_np = torch.cat(all_seasonal).numpy()

    tft_mae = float(np.mean(np.abs(preds_np - trues_np)))
    naive_mae = float(np.mean(np.abs(naive_np - trues_np)))
    seasonal_mae = float(np.mean(np.abs(seasonal_np - trues_np)))

    b_means = means[ids_np]
    b_stds = stds[ids_np]
    b_denoms = rmsse_denoms[ids_np]

    preds_raw = np.maximum(0.0, (preds_np * b_stds) + b_means)
    trues_raw = (trues_np * b_stds) + b_means
    naive_raw = np.maximum(0.0, (naive_np * b_stds) + b_means)
    seasonal_raw = np.maximum(0.0, (seasonal_np * b_stds) + b_means)

    tft_rmsse = float(np.mean(compute_rmsse(trues_raw, preds_raw, b_denoms)))
    naive_rmsse = float(np.mean(compute_rmsse(trues_raw, naive_raw, b_denoms)))
    seasonal_rmsse = float(np.mean(compute_rmsse(trues_raw, seasonal_raw, b_denoms)))
    horizon_mae = [float(np.abs(preds_np[:, h] - trues_np[:, h]).mean()) for h in range(forecast_len)]

    return {
        "tft_mae_norm": tft_mae,
        "naive_mae_norm": naive_mae,
        "seasonal_mae_norm": seasonal_mae,
        "tft_rmsse": tft_rmsse,
        "naive_rmsse": naive_rmsse,
        "seasonal_rmsse": seasonal_rmsse,
        "horizon_mae_norm": horizon_mae,
    }


def export_inference_artifacts(
    bundle,
    model_state_dict: dict,
    config: dict,
    out_dir: Path,
    keep_days: int = 120,
) -> None:
    """Save lightweight model + inference bundle for backend/S3 deployment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model_state_dict,
            "config": config,
            "vocab_sizes": bundle.vocab_sizes,
            "known_calendar_cols": KNOWN_CALENDAR_COLS,
            "past_feature_names": PAST_FEATURE_NAMES,
        },
        out_dir / "tft_28d_bundle.pt",
    )
    np.savez_compressed(
        out_dir / "m5_inference_data.npz",
        sales_values=bundle.sales_values[:, -keep_days:],
        sales_norm=bundle.sales_norm[:, -keep_days:],
        means=bundle.means,
        stds=bundle.stds,
        past_features=bundle.past_features[:, -keep_days:, :],
        known_features=bundle.known_features[-keep_days:, :],
        prices_matrix=bundle.prices_matrix[:, -keep_days:],
        prices_norm=bundle.prices_norm[:, -keep_days:],
        price_means=bundle.price_means,
        price_stds=bundle.price_stds,
        static_features=bundle.static_features,
        dates=np.array(bundle.dates[-keep_days:]),
    )
    bundle.series_meta.to_csv(out_dir / "series_meta.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Train 28-day MinimalTFT on M5 dataset.")
    parser.add_argument("--data-dir", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="artifacts")
    parser.add_argument("--max-series", type=int, default=10000)
    parser.add_argument("--num-days", type=int, default=400)
    parser.add_argument("--history", type=int, default=90)
    parser.add_argument("--forecast-len", type=int, default=28)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    t0 = time.time()
    bundle = load_m5_bundle(args.data_dir, max_series=args.max_series, num_days=args.num_days)
    n_series, t_total = bundle.sales_norm.shape
    print(f"Loaded M5 bundle in {time.time() - t0:.1f}s | series={n_series} | days={t_total}", flush=True)

    t_train_end = int(t_total * 0.70)
    t_val_end = int(t_total * 0.85)
    t_test_end = t_total - args.forecast_len

    train_s, train_t = build_window_indices(n_series, args.history, t_train_end, stride=args.stride)
    val_s, val_t = build_window_indices(n_series, t_train_end, t_val_end, stride=args.stride)
    test_s, test_t = build_window_indices(n_series, t_val_end, t_test_end, stride=args.stride)

    train_s, train_t = train_s.to(device), train_t.to(device)
    val_s, val_t = val_s.to(device), val_t.to(device)
    test_s, test_t = test_s.to(device), test_t.to(device)
    print(f"Samples -> train: {len(train_s):,} | val: {len(val_s):,} | test: {len(test_s):,}", flush=True)

    past_t = torch.from_numpy(bundle.past_features).float().to(device)
    known_t = torch.from_numpy(bundle.known_features).float().to(device)
    prices_t = torch.from_numpy(bundle.prices_norm).float().to(device)
    sales_t = torch.from_numpy(bundle.sales_norm).float().to(device)
    static_tensor = torch.from_numpy(bundle.static_features).long().to(device)

    future_dim = bundle.known_features.shape[1] + 1
    config = {
        "past_dim": 5,
        "future_dim": future_dim,
        "forecast_len": args.forecast_len,
        "history": args.history,
        "d_model": args.d_model,
        "num_heads": args.num_heads,
        "num_quantiles": 3,
    }

    model = MinimalTFT(
        num_items=bundle.vocab_sizes["num_items"],
        num_stores=bundle.vocab_sizes["num_stores"],
        num_cats=bundle.vocab_sizes["num_cats"],
        num_states=bundle.vocab_sizes["num_states"],
        past_dim=config["past_dim"],
        future_dim=config["future_dim"],
        forecast_len=config["forecast_len"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_quantiles=config["num_quantiles"],
    ).to(device)

    criterion = QuantileLoss([0.1, 0.5, 0.9]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.7, patience=3, min_lr=1e-6
    )

    mlflow.set_tracking_uri(f"file:///{Path('.').resolve().as_posix()}/mlruns")
    mlflow.set_experiment("TFT-M5-Forecasting")
    run_name = f"tft-{args.forecast_len}day-d{args.d_model}"

    best_val_loss = float("inf")
    early_stop = 0
    n_train = len(train_s)
    n_val = len(val_s)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            **config,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "max_series": args.max_series,
        })

        for epoch in range(args.epochs):
            ep_start = time.time()
            model.train()
            perm = torch.randperm(n_train, device=device)
            train_loss = 0.0
            n_batches = 0

            for start in range(0, n_train, args.batch_size):
                idx = perm[start : start + args.batch_size]
                s_b, t_b = train_s[idx], train_t[idx]
                past_b, future_b, target_b = gather_batch(
                    s_b, t_b, past_t, known_t, prices_t, sales_t, args.history, args.forecast_len
                )
                optimizer.zero_grad()
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    preds = model(static_tensor[s_b], past_b, future_b)
                    loss = criterion(preds, target_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
                n_batches += 1
                if n_batches % 500 == 0:
                    print(f"  Epoch {epoch:02d} batch {n_batches} ({time.time() - ep_start:.1f}s)", flush=True)

            avg_train_loss = train_loss / n_batches

            model.eval()
            val_loss = 0.0
            val_mae = 0.0
            v_batches = 0
            with torch.no_grad():
                for start in range(0, n_val, args.batch_size):
                    end = min(start + args.batch_size, n_val)
                    s_b, t_b = val_s[start:end], val_t[start:end]
                    past_b, future_b, target_b = gather_batch(
                        s_b, t_b, past_t, known_t, prices_t, sales_t, args.history, args.forecast_len
                    )
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        preds = model(static_tensor[s_b], past_b, future_b)
                        val_loss += criterion(preds, target_b).item()
                        val_mae += torch.abs(preds[:, :, 1] - target_b).mean().item()
                    v_batches += 1

            avg_val_loss = val_loss / v_batches
            avg_val_mae = val_mae / v_batches
            scheduler.step(avg_val_loss)
            cur_lr = optimizer.param_groups[0]["lr"]

            mlflow.log_metrics(
                {"train_loss": avg_train_loss, "val_loss": avg_val_loss, "val_mae": avg_val_mae, "lr": cur_lr},
                step=epoch,
            )
            print(
                f"Epoch {epoch:02d} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | "
                f"Val MAE: {avg_val_mae:.4f} | LR: {cur_lr:.6f} | {time.time() - ep_start:.1f}s",
                flush=True,
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                early_stop = 0
                torch.save(model.state_dict(), "best_model.pt")
                print(f"  -> Saved best_model.pt (val_loss={best_val_loss:.4f})", flush=True)
            else:
                early_stop += 1
                if early_stop >= args.patience:
                    print("Early stopping triggered.", flush=True)
                    break

        model.load_state_dict(torch.load("best_model.pt", map_location=device, weights_only=True))
        val_metrics = evaluate_split(
            model, val_s, val_t, static_tensor, past_t, known_t, prices_t, sales_t,
            bundle.means, bundle.stds, bundle.rmsse_denoms, args.history, args.forecast_len, args.batch_size
        )
        test_metrics = evaluate_split(
            model, test_s, test_t, static_tensor, past_t, known_t, prices_t, sales_t,
            bundle.means, bundle.stds, bundle.rmsse_denoms, args.history, args.forecast_len, args.batch_size
        )

        mlflow.log_metrics({
            "best_val_loss": best_val_loss,
            "val_tft_mae": val_metrics["tft_mae_norm"],
            "val_tft_rmsse": val_metrics["tft_rmsse"],
            "test_tft_mae": test_metrics["tft_mae_norm"],
            "test_naive_mae": test_metrics["naive_mae_norm"],
            "test_seasonal_mae": test_metrics["seasonal_mae_norm"],
            "test_tft_rmsse": test_metrics["tft_rmsse"],
            "test_naive_rmsse": test_metrics["naive_rmsse"],
            "test_seasonal_rmsse": test_metrics["seasonal_rmsse"],
        })

        export_inference_artifacts(
            bundle=bundle,
            model_state_dict={k: v.cpu() for k, v in model.state_dict().items()},
            config=config,
            out_dir=Path(args.out_dir),
        )
        with open(Path(args.out_dir) / "eval_summary.json", "w", encoding="utf-8") as f:
            json.dump({"val": val_metrics, "test": test_metrics, "mlflow_run_id": run.info.run_id}, f, indent=2)

        print("\n=== TEST SET EVALUATION (28-DAY HORIZON) ===", flush=True)
        print(f"TFT Median MAE (Norm)      : {test_metrics['tft_mae_norm']:.4f}", flush=True)
        print(f"Naive Last-Day MAE (Norm)  : {test_metrics['naive_mae_norm']:.4f}", flush=True)
        print(f"Seasonal Lag-7 MAE (Norm)  : {test_metrics['seasonal_mae_norm']:.4f}", flush=True)
        print(f"TFT Mean RMSSE (Raw)       : {test_metrics['tft_rmsse']:.4f}", flush=True)
        print(f"Naive Mean RMSSE (Raw)     : {test_metrics['naive_rmsse']:.4f}", flush=True)
        print(f"Seasonal Mean RMSSE (Raw)  : {test_metrics['seasonal_rmsse']:.4f}", flush=True)


if __name__ == "__main__":
    main()
