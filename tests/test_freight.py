import numpy as np
import pandas as pd
import pytest

from freight import data
from freight.features import lane_features, time_features
from freight.model import RateModel, is_bad_price, trend_features


def make_loads(rows: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Made-up loads that follow a known rule: $2 a mile, reefers 10% more, 1% noise."""
    rng = np.random.default_rng(seed)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], rows)
    distance = rng.uniform(100, 3000, rows)
    rate = (
        2 * distance * np.where(equipment == "Reefer", 1.1, 1) * np.exp(rng.normal(0, 0.01, rows))
    )
    return pd.DataFrame(
        {
            "pickup": "A",
            "delivery": "B",
            "pickup_lat": rng.uniform(28, 44, rows),
            "pickup_lon": rng.uniform(-120, -70, rows),
            "delivery_lat": rng.uniform(28, 44, rows),
            "delivery_lon": rng.uniform(-120, -70, rows),
            "distance": distance,
            "equipment": equipment,
            "weight": rng.uniform(5000, 47500, rows),
            "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 200, rows), "D"),
            "market_index": rng.uniform(0.9, 1.1, rows),
            "quote_signal": rng.uniform(1, 3, rows),
            "posted_rate": rate,
        }
    )


def test_clean_repairs_values_and_keeps_every_row():
    loads = make_loads(4)
    loads["weight"] = [-30000.0, np.nan, 20000.0, 25000.0]
    loads.loc[2, "market_index"] = np.nan
    market = pd.Series(1.05, index=loads["date"].unique())
    result = data.clean(loads, market, typical_weight=31000)
    assert result["weight"].tolist() == [30000, 31000, 20000, 25000]
    assert result.loc[2, "market_index"] == 1.05
    assert loads.loc[0, "weight"] == -30000, "the input must not change"


def test_clean_refuses_a_date_without_a_market_index():
    loads = make_loads(2).drop(columns="market_index")
    with pytest.raises(ValueError, match="market index"):
        data.clean(loads, pd.Series(dtype=float), typical_weight=31000)


def test_quarter_end_rises_in_the_last_month_only():
    dates = pd.to_datetime(["2025-11-30", "2025-12-01", "2025-12-30", "2026-01-01"])
    frame = pd.DataFrame({"date": dates, "market_index": 1.0})
    assert time_features(frame)["quarter_end"].round(3).tolist() == [0, 0.033, 1, 0]


def test_no_feature_uses_the_price_or_quote_signal():
    loads = make_loads(50)
    changed = loads.assign(posted_rate=1.0, quote_signal=99.0)
    pd.testing.assert_frame_equal(trend_features(loads), trend_features(changed))
    pd.testing.assert_frame_equal(lane_features(loads), lane_features(changed))


def test_wrong_prices_are_found():
    loads = make_loads()
    loads.loc[[5, 50], "posted_rate"] *= [3, 0.3]
    assert loads.index[is_bad_price(loads)].tolist() == [5, 50]


def test_model_recovers_a_known_rule_despite_wrong_prices():
    train, test = make_loads(seed=1), make_loads(500, seed=2)
    train.loc[:60, "posted_rate"] *= 4
    error = np.abs(RateModel().fit(train).predict(test) / test["posted_rate"] - 1)
    assert error.mean() < 0.02
