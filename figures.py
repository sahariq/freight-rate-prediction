"""Draw the two charts used in the report."""

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight import data
from freight.features import lane_features
from freight.model import (
    TREE_ROUNDS,
    TREE_SETTINGS,
    RateModel,
    is_bad_price,
    log_rate_per_mile,
)

BLUE, RED, INK, MUTED, GRID = "#2a78d6", "#e34948", "#1f2328", "#59636e", "#e3e6ea"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def style(axis: plt.Axes) -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)


def daily_price_level(frame: pd.DataFrame) -> pd.Series:
    """Price level per day once the effect of the load itself is taken out, in percent."""
    target = log_rate_per_mile(frame)
    level = pd.Series(0.0, index=frame.index)
    for _ in range(4):
        labels = lgb.Dataset(lane_features(frame), target - level)
        trees = lgb.train(TREE_SETTINGS, labels, TREE_ROUNDS)
        left_over = target - trees.predict(lane_features(frame))
        level = left_over.groupby(frame["date"]).transform("median")
    daily = level.groupby(frame["date"]).first()
    return 100 * (np.exp(daily - daily.mean()) - 1)


def draw_price_level(frame: pd.DataFrame, market: pd.Series) -> None:
    level = daily_price_level(frame)
    figure, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, height_ratios=[3, 2])
    for month in (3, 6, 9):
        start = pd.Timestamp(2025, month, 1)
        for axis in axes:
            axis.axvspan(start, start + pd.offsets.MonthEnd(0), color=GRID, alpha=0.6, linewidth=0)
    axes[0].plot(level.index, level, color=BLUE, linewidth=2)
    axes[0].set_title("Price level compared with the average day (%)", loc="left", color=INK)
    axes[1].plot(market.index, market, color=BLUE, linewidth=2)
    axes[1].set_title("Market index, daily median", loc="left", color=INK)
    for axis in axes:
        style(axis)
        axis.set_xlim(level.index[0], level.index[-1])
    axes[1].set_xticks(pd.date_range("2025-01-01", "2025-10-01", freq="MS"), MONTHS[:10], ha="left")
    figure.tight_layout()
    figure.savefig("figures/price_level.png", dpi=200)
    plt.close(figure)


def draw_quote_signal(labelled: pd.DataFrame, validation: pd.DataFrame) -> None:
    """Link between quote_signal and price. November and December use the predicted price."""
    both = pd.concat(
        [
            labelled.assign(rate=labelled["posted_rate"] / labelled["distance"]),
            validation.assign(rate=validation["predicted_rate"] / validation["distance"]),
        ]
    )
    links = [
        month["rate"].corr(month["quote_signal"])
        for _, month in both.groupby(both["date"].dt.month)
    ]
    figure, axis = plt.subplots(figsize=(8, 3))
    axis.bar(MONTHS, links, width=0.55, color=[BLUE if link > 0 else RED for link in links])
    for position, link in enumerate(links):
        offset = 0.05 if link > 0 else -0.05
        place = "bottom" if link > 0 else "top"
        label = f"{link + 0:.2f}".replace("-0.00", "0.00")
        axis.text(position, link + offset, label, ha="center", va=place, color=INK, fontsize=9)
    axis.axhline(0, color=MUTED, linewidth=0.8)
    axis.set_ylim(-1.25, 1.25)
    axis.set_yticks([-1, 0, 1])
    axis.set_title("Correlation of quote_signal with dollars per mile", loc="left", color=INK)
    style(axis)
    figure.tight_layout()
    figure.savefig("figures/quote_signal.png", dpi=200)
    plt.close(figure)


def main() -> None:
    labelled, validation = data.read(data.TRAIN_FILE), data.read(data.VALIDATION_FILE)
    market = data.daily_market_index(labelled, validation)
    typical_weight = labelled["weight"].abs().median()
    labelled = data.clean(labelled, market, typical_weight)
    validation = data.clean(validation, market, typical_weight)
    validation["predicted_rate"] = RateModel().fit(labelled).predict(validation)
    good = labelled[~is_bad_price(labelled)]
    draw_price_level(good, market[: good["date"].max()])
    draw_quote_signal(good, validation)


if __name__ == "__main__":
    main()
