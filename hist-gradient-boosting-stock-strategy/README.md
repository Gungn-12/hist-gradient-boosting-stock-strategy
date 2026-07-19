# HistGradientBoosting for Stock Direction and Strategy Backtesting

A machine-learning project that predicts the next-day direction of Tencent's stock from daily OHLCV data and converts model confidence into a long-only trading position. The repository emphasizes chronological evaluation, leakage-aware feature construction, and reproducible reporting.

> Educational research only. This project is not investment advice and does not model every real-world trading constraint.

## Highlights

- Eight interpretable time-series features: lagged log returns, distance to a 20-day moving average, rolling volatility, and 14-day RSI.
- `HistGradientBoostingClassifier` for nonlinear binary classification.
- Strict date-based train/test split: historical data before 2024 is used for training; later observations are out-of-sample.
- Confidence- and trend-conditioned exposure from 5% to 100%.
- Optional turnover-based transaction costs.
- Classification and portfolio metrics, including ROC AUC, annualised return/volatility, Sharpe ratio, and maximum drawdown.
- Automated tests for the most important anti-leakage and risk calculations.

## Repository structure

```text
.
├── data/                  # Put the input CSV here (not included)
├── docs/                  # Original project report
├── src/stock_strategy.py  # End-to-end experiment
├── tests/                 # Unit tests
├── requirements.txt
└── README_CN.md           # Chinese documentation
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/stock_strategy.py \
  --data data/data_for_ml.csv \
  --split-date 2024-01-01 \
  --transaction-cost-bps 5
pytest
```

The program writes `metrics.json`, `backtest_results.csv`, and `performance.png` to `outputs/`.

## Data format

The source dataset is not redistributed. Supply a chronologically sortable CSV with these columns:

```csv
date,open,high,low,close,volume
2020-01-02,100.0,102.0,99.5,101.2,123456
```

Column names are case-insensitive. Duplicate dates retain the last record; invalid numeric rows are removed.

## Method

At the close of day `t`, the model uses only information observable at or before that close. It predicts whether the close-to-close return from `t` to `t+1` is positive. The resulting probability is mapped to exposure using separate thresholds above and below the 20-day moving average. Strategy return is then calculated from the next day's realised return, less optional costs caused by changes in exposure.

This temporal alignment is central: the final observation has no known next-day label and is explicitly excluded. Random train/test splitting is avoided because it would not represent deployment on future data.

## Results and reproducibility

The original experiment report records a 2024-01-01 to 2025-04-24 evaluation and reports 76.18% directional accuracy, a final strategy value of CNY 128,450 from CNY 100,000, and a CNY 115,200 buy-and-hold final value. These figures are **historical claims from the report, not independently reproduced in this repository**, because the original market dataset was not present in the project archive.

Running the script on the source CSV regenerates all metrics from code. Results can differ from the report because this version fixes the final-row label bug, reports a broader metric set, and optionally deducts transaction costs.

## Limitations

- A single chronological holdout is less robust than walk-forward validation.
- Hyperparameters and decision thresholds were not nested inside a separate validation period.
- The backtest does not include slippage, liquidity limits, taxes, dividends, or an explicit risk-free rate.
- A single stock and a short evaluation horizon are insufficient evidence of generalisable alpha.
- Technical-indicator features may degrade under regime shifts.

Natural extensions include walk-forward retraining, threshold tuning on validation windows, calibration analysis, permutation importance, and evaluation across multiple securities and market regimes.
