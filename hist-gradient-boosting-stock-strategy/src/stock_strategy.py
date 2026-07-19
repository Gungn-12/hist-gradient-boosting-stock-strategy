"""Leakage-aware stock-direction modelling and long-only strategy backtest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_5", "lag_10",
    "dist_ma20", "vol_20", "rsi_14",
]


def load_prices(path: Path) -> pd.DataFrame:
    """Load and validate a daily OHLCV CSV file."""
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.lower()
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    for column in required - {"date"}:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=list(required - {"date"}))
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    if (frame["close"] <= 0).any():
        raise ValueError("Close prices must be positive.")
    return frame.set_index("date")


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Create technical features using information available by each close."""
    data = prices.copy()
    data["log_ret"] = np.log(data["close"] / data["close"].shift(1))
    for lag in (1, 2, 3, 5, 10):
        data[f"lag_{lag}"] = data["log_ret"].shift(lag)

    data["ma20"] = data["close"].rolling(20).mean()
    data["dist_ma20"] = data["close"] / data["ma20"] - 1
    data["vol_20"] = data["log_ret"].rolling(20).std()

    delta = data["close"].diff()
    average_gain = delta.clip(lower=0).rolling(14).mean()
    average_loss = (-delta.clip(upper=0)).rolling(14).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    data["rsi_14"] = 100 - 100 / (1 + relative_strength)

    # The label and realised return belong to t+1. Rows without a future value
    # are removed before conversion, avoiding a false label on the last day.
    data["forward_ret"] = data["close"].pct_change().shift(-1)
    data["target"] = np.where(
        data["forward_ret"].notna(), (data["forward_ret"] > 0).astype(float), np.nan
    )
    return data.dropna(subset=FEATURES + ["target", "forward_ret"])


def position_from_probability(probability: pd.Series, above_ma: pd.Series) -> pd.Series:
    """Map model confidence to exposure using regime-dependent thresholds."""
    lower = pd.Series(np.where(above_ma, 0.40, 0.60), index=probability.index)
    upper = lower + 0.02
    scaled = (probability - lower) / (upper - lower)
    return scaled.clip(0, 1).where(probability > lower, 0.05)


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def annualised_return(equity: pd.Series) -> float:
    periods = max(len(equity) - 1, 1)
    return float(equity.iloc[-1] ** (252 / periods) - 1)


def run_backtest(
    data: pd.DataFrame,
    split_date: str,
    transaction_cost_bps: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    split = pd.Timestamp(split_date)
    train, test = data.loc[data.index < split], data.loc[data.index >= split].copy()
    if train.empty or test.empty:
        raise ValueError("The split date must leave non-empty training and test sets.")
    if train["target"].nunique() < 2:
        raise ValueError("Training data must contain both up and down days.")

    model = HistGradientBoostingClassifier(
        max_iter=500, max_depth=4, learning_rate=0.03, random_state=42
    )
    model.fit(train[FEATURES], train["target"].astype(int))
    test["prob_up"] = model.predict_proba(test[FEATURES])[:, 1]
    test["prediction"] = (test["prob_up"] >= 0.5).astype(int)
    test["position"] = position_from_probability(
        test["prob_up"], test["close"] > test["ma20"]
    )

    turnover = test["position"].diff().abs().fillna(test["position"].iloc[0])
    test["cost"] = turnover * transaction_cost_bps / 10_000
    test["strategy_ret"] = test["position"] * test["forward_ret"] - test["cost"]
    test["strategy_equity"] = (1 + test["strategy_ret"]).cumprod()
    test["benchmark_equity"] = (1 + test["forward_ret"]).cumprod()

    y_true = test["target"].astype(int)
    volatility = test["strategy_ret"].std(ddof=1)
    metrics = {
        "test_observations": int(len(test)),
        "accuracy": float(accuracy_score(y_true, test["prediction"])),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, test["prediction"])),
        "roc_auc": float(roc_auc_score(y_true, test["prob_up"])),
        "strategy_total_return": float(test["strategy_equity"].iloc[-1] - 1),
        "benchmark_total_return": float(test["benchmark_equity"].iloc[-1] - 1),
        "strategy_annualised_return": annualised_return(test["strategy_equity"]),
        "strategy_annualised_volatility": float(volatility * np.sqrt(252)),
        "strategy_sharpe_zero_rf": float(
            np.sqrt(252) * test["strategy_ret"].mean() / volatility
        ) if volatility > 0 else 0.0,
        "strategy_max_drawdown": max_drawdown(test["strategy_equity"]),
        "benchmark_max_drawdown": max_drawdown(test["benchmark_equity"]),
    }
    return test, metrics


def save_plot(results: pd.DataFrame, destination: Path) -> None:
    import matplotlib.pyplot as plt

    drawdown = results["strategy_equity"] / results["strategy_equity"].cummax() - 1
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    top.plot(results.index, results["strategy_equity"], label="Strategy", color="#c43c39")
    top.plot(results.index, results["benchmark_equity"], "--", label="Buy & hold", color="#555555")
    top.set(title="Out-of-sample cumulative performance", ylabel="Growth of 1 CNY")
    top.legend()
    top.grid(alpha=0.25)
    bottom.fill_between(results.index, drawdown, 0, color="#c43c39", alpha=0.25)
    bottom.plot(results.index, drawdown, color="#c43c39", linewidth=0.8)
    bottom.set(title="Strategy drawdown", ylabel="Drawdown", xlabel="Date")
    bottom.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to the OHLCV CSV")
    parser.add_argument("--split-date", default="2024-01-01")
    parser.add_argument("--transaction-cost-bps", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.transaction_cost_bps < 0:
        raise ValueError("Transaction cost cannot be negative.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(load_prices(args.data))
    results, metrics = run_backtest(dataset, args.split_date, args.transaction_cost_bps)
    results.to_csv(args.output_dir / "backtest_results.csv")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_plot(results, args.output_dir / "performance.png")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
