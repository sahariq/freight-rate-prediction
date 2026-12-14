"""Load the files and repair the known data problems."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN_FILE = DATA / "train_test.csv"
VALIDATION_FILE = DATA / "validation.csv"
TEMPLATE_FILE = DATA / "validation_predictions_template.csv"
DECEMBER_FILE = DATA / "december_chart_inputs.csv"


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Median market index per day. Every load on a day sees nearly the same market."""
    rows = pd.concat([frame[["date", "market_index"]] for frame in frames])
    return rows.groupby("date")["market_index"].median()


def clean(frame: pd.DataFrame, market: pd.Series, typical_weight: float) -> pd.DataFrame:
    """Fix input values. Never drops a row, so every load gets a prediction.

    - Negative weights are sign errors: their size matches the normal range.
    - Missing weights get the typical training weight.
    - Missing market index gets that day's median.
    """
    result = frame.copy()
    result["weight"] = result["weight"].abs().fillna(typical_weight)
    if "market_index" not in result:
        result["market_index"] = float("nan")
    result["market_index"] = result["market_index"].fillna(result["date"].map(market))
    if result["market_index"].isna().any():
        raise ValueError("No market index is known for some dates")
    return result


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One latitude and longitude per city, for rows that only give the city name."""
    parts = [
        frame[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for frame in frames
        for side in ("pickup", "delivery")
    ]
    return pd.concat(parts).drop_duplicates("city").set_index("city")
