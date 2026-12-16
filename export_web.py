"""Train the model and save it as web/model.json, so the web page can price loads in the browser.

The file holds the fitted model, the daily market index for November and December and one
position per city. No load from Spotter's files is copied into it.
"""

import json

import numpy as np
import pandas as pd

from freight import data
from freight.features import COORDINATES
from freight.model import RateModel


def straight_miles(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    lat1, lon1 = np.radians(start).T
    lat2, lon2 = np.radians(end).T
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


def tree_arrays(node: dict, out: dict) -> int:
    """Flatten one LightGBM tree into arrays. Returns the index of this node."""
    index = len(out["feature"])
    for key in out:
        out[key].append(0)
    if "leaf_value" in node:
        out["feature"][index] = -1
        out["value"][index] = node["leaf_value"]
        return index
    if node["decision_type"] != "<=":
        raise ValueError(f"Unexpected split {node['decision_type']}")
    out["feature"][index] = node["split_feature"]
    out["value"][index] = node["threshold"]
    out["missing_left"][index] = 1 if node["default_left"] else 0
    out["left"][index] = tree_arrays(node["left_child"], out)
    out["right"][index] = tree_arrays(node["right_child"], out)
    return index


def main() -> None:
    labelled = data.read(data.TRAIN_FILE)
    validation = data.read(data.VALIDATION_FILE)
    market = data.daily_market_index(labelled, validation)
    typical_weight = float(labelled["weight"].abs().median())
    model = RateModel().fit(data.clean(labelled, market, typical_weight))

    scaler, huber = model.linear.steps[0][1], model.linear.steps[1][1]
    dump = model.trees.dump_model()
    trees = []
    for info in dump["tree_info"]:
        arrays = {key: [] for key in ("feature", "value", "left", "right", "missing_left")}
        tree_arrays(info["tree_structure"], arrays)
        trees.append(arrays)

    cities = data.city_coordinates(labelled, validation).round(4)
    both = pd.concat([labelled, validation])
    straight = straight_miles(
        both[["pickup_lat", "pickup_lon"]].to_numpy(), both[["delivery_lat", "delivery_lon"]].to_numpy()
    )
    road_ratio = float(np.median(both["distance"][straight > 20] / straight[straight > 20]).round(4))
    forecast_days = market[market.index >= "2025-11-01"].round(5)

    out = {
        "typical_weight": typical_weight,
        "linear": {
            "columns": list(scaler.feature_names_in_),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": huber.coef_.tolist(),
            "intercept": float(huber.intercept_),
        },
        "tree_columns": dump["feature_names"],
        "trees": trees,
        "market": {d.strftime("%Y-%m-%d"): v for d, v in forecast_days.items()},
        "cities": {c: [r.lat, r.lon] for c, r in cities.iterrows()},
        "road_ratio": road_ratio,
    }

    # Check: the December chart rows, priced from the exported numbers in Python, must match.
    december = data.read(data.DECEMBER_FILE)
    for side in ("pickup", "delivery"):
        december[f"{side}_lat"] = december[side].map(cities["lat"])
        december[f"{side}_lon"] = december[side].map(cities["lon"])
    expected = model.predict(data.clean(december, market, typical_weight))
    out["check"] = {
        "rows": december.drop(columns=["predicted_rate", *COORDINATES]).assign(
            date=december["date"].dt.strftime("%Y-%m-%d")
        ).to_dict("records"),
        "expected": np.round(expected, 2).tolist(),
    }

    with open("web/model.json", "w") as file:
        json.dump(out, file, separators=(",", ":"))
    print(f"Saved {len(trees)} trees and {len(out['cities'])} cities.")


if __name__ == "__main__":
    main()
