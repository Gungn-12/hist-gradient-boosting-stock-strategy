import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from stock_strategy import FEATURES, build_dataset, max_drawdown, position_from_probability


def test_dataset_has_no_label_on_final_price_row():
    dates = pd.date_range("2020-01-01", periods=80, freq="B")
    close = 100 * np.exp(np.linspace(0, 0.2, len(dates)) + 0.02 * np.sin(np.arange(len(dates))))
    prices = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1000},
        index=dates,
    )
    dataset = build_dataset(prices)
    assert dataset.index.max() < prices.index.max()
    assert dataset[FEATURES + ["target", "forward_ret"]].notna().all().all()


def test_position_is_bounded():
    probabilities = pd.Series([0.1, 0.41, 0.8])
    positions = position_from_probability(probabilities, pd.Series([True, True, False]))
    assert positions.between(0, 1).all()
    assert positions.iloc[0] == 0.05


def test_max_drawdown():
    assert np.isclose(max_drawdown(pd.Series([1.0, 1.2, 0.9, 1.1])), -0.25)
