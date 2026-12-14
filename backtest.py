"""Check the model the way it will be used: train on the past, predict the next two months."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from freight import data
from freight.features import lane_features
from freight.model import (
    TREE_ROUNDS,
    TREE_SETTINGS,
    RateModel,
    fit_linear,
    is_bad_price,
    log_rate_per_mile,
    trend_features,
)

LAST_TRAINING_MONTHS = range(4, 9)
NEW_CITY_GROUPS = 8


def price_per_mile(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    rate = (train["posted_rate"] / train["distance"]).groupby(train["equipment"]).median()
    return (test["equipment"].map(rate) * test["distance"]).to_numpy()


def trees_only(*extra: str):
    """The usual approach: give one tree model the columns as they come."""

    def columns(frame: pd.DataFrame) -> pd.DataFrame:
        return lane_features(frame).assign(
            weekday=frame["date"].dt.weekday, **{name: frame[name] for name in extra}
        )

    def predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        labels = lgb.Dataset(columns(train), log_rate_per_mile(train))
        model = lgb.train(TREE_SETTINGS, labels, TREE_ROUNDS)
        return np.exp(model.predict(columns(test))) * test["distance"].to_numpy()

    return predict


def linear_only(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    train = train[~is_bad_price(train)]
    model = fit_linear(trend_features(train), log_rate_per_mile(train))
    return np.exp(model.predict(trend_features(test))) * test["distance"].to_numpy()


def chosen(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return RateModel().fit(train).predict(test)


MODELS = {
    "Price per mile": price_per_mile,
    "Trees without quote_signal": trees_only("market_index"),
    "Trees with quote_signal": trees_only("market_index", "quote_signal"),
    "Linear only": linear_only,
    "Linear plus trees (chosen)": chosen,
}


def score(actual: pd.Series, predicted: np.ndarray, bad: pd.Series) -> dict[str, float]:
    error = np.abs(predicted - actual.to_numpy())
    good = ~bad.to_numpy()
    return {
        "mape_good": float(100 * np.mean(error[good] / actual.to_numpy()[good])),
        "mae_good": float(error[good].mean()),
        "mape_all": float(100 * np.mean(error / actual.to_numpy())),
        "mae_all": float(error.mean()),
        "rmse_all": float(np.sqrt(np.mean(error**2))),
    }


def time_backtest(frame: pd.DataFrame, bad: pd.Series) -> pd.DataFrame:
    month = frame["date"].dt.month
    rows = []
    for last in LAST_TRAINING_MONTHS:
        train = frame[month <= last]
        test = frame[month.between(last + 1, last + 2)]
        for name, predict in MODELS.items():
            result = score(test["posted_rate"], predict(train, test), bad[test.index])
            rows.append({"model": name, "test_months": f"{last + 1} and {last + 2}", **result})
    return pd.DataFrame(rows)


def new_city_backtest(frame: pd.DataFrame, bad: pd.Series) -> dict[str, float]:
    """Hide whole cities and later months together, as validation.csv has 8 cities never seen."""
    cities = np.array(sorted(set(frame["pickup"]) | set(frame["delivery"])))
    np.random.default_rng(1).shuffle(cities)
    month = frame["date"].dt.month
    scores = []
    for hidden in np.array_split(cities, NEW_CITY_GROUPS):
        touches = frame["pickup"].isin(hidden) | frame["delivery"].isin(hidden)
        test = frame[touches & (month >= 9)]
        predicted = chosen(frame[~touches & (month <= 8)], test)
        scores.append(score(test["posted_rate"], predicted, bad[test.index]))
    return pd.DataFrame(scores).mean().to_dict()


def feature_tests(frame: pd.DataFrame, bad: pd.Series) -> pd.DataFrame:
    """Error in each test month, training on all months before it, for other feature choices."""
    choices = {
        "chosen": {},
        "with quote_signal": {"extra": ("quote_signal",)},
        "without quarter_end": {"without": ("quarter_end",)},
        "without days": {"without": ("days",)},
        "without market_index": {"without": ("market_index",)},
    }
    month = frame["date"].dt.month
    errors = {name: {} for name in choices}
    for number in range(5, 11):
        train, test = frame[month < number], frame[month == number]
        for name, options in choices.items():
            predicted = RateModel(**options).fit(train).predict(test)
            errors[name][number] = score(test["posted_rate"], predicted, bad[test.index])[
                "mape_good"
            ]
    return pd.DataFrame(errors).T


def main() -> None:
    frame = data.read(data.TRAIN_FILE)
    market = data.daily_market_index(frame)
    frame = data.clean(frame, market, frame["weight"].abs().median())
    # Only for reporting scores with and without wrong prices. Each fold finds its own to train on.
    bad = is_bad_price(frame)

    folds = time_backtest(frame, bad)
    table = folds.groupby("model", sort=False).mean(numeric_only=True).round(2)
    print(table.to_string(), "\n")
    print(folds.pivot(index="model", columns="test_months", values="mape_good").round(2), "\n")
    features = feature_tests(frame, bad)
    print(features.assign(average=features.mean(axis=1)).round(2).to_string(), "\n")
    cities = new_city_backtest(frame, bad)
    print("Chosen model on cities it has never seen:", {k: round(v, 2) for k, v in cities.items()})

    with open("backtest_results.json", "w") as file:
        json.dump(
            {
                "bad_prices": int(bad.sum()),
                "average": table.to_dict("index"),
                "folds": folds.round(3).to_dict("records"),
                "feature_tests": features.round(3).to_dict("index"),
                "new_cities": cities,
            },
            file,
            indent=2,
        )


if __name__ == "__main__":
    main()
