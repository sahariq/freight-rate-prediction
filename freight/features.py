"""Features. quote_signal is left out on purpose, see the README."""

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """What moves the whole market from day to day."""
    date = frame["date"].dt
    features = pd.DataFrame(
        {
            "market_index": frame["market_index"],
            "days": (frame["date"] - START).dt.days / 100,
            # Rates climb through the last month of each quarter, then reset.
            "quarter_end": np.where(date.month % 3 == 0, date.day / 30, 0.0),
        },
        index=frame.index,
    )
    for day in range(1, 7):
        features[f"weekday_{day}"] = (date.weekday == day).astype(float)
    return features


def lane_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """A smooth description of the load itself, for the linear model."""
    miles = np.log(frame["distance"])
    tons = frame["weight"] / 10_000
    features = pd.DataFrame(
        {
            "miles": miles,
            "miles_2": miles**2,
            "miles_3": miles**3,
            "weight": tons,
            "weight_2": tons**2,
            "reefer": (frame["equipment"] == "Reefer").astype(float),
            "flatbed": (frame["equipment"] == "Flatbed").astype(float),
        },
        index=frame.index,
    )
    for column in COORDINATES:
        centre, scale = (36, 5) if column.endswith("lat") else (-91, 13)
        position = (frame[column] - centre) / scale
        features[column] = position
        features[f"{column}_2"] = position**2
    return features


def lane_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The load itself, for the trees. No date in here, so the trees cannot memorise one."""
    features = frame[["distance", "weight", *COORDINATES]].copy()
    features["equipment"] = frame["equipment"].map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
    return features
