"""Train on all labelled loads, then fill both prediction files."""

import pandas as pd

from freight import data
from freight.model import RateModel


def main() -> None:
    labelled = data.read(data.TRAIN_FILE)
    validation = data.read(data.VALIDATION_FILE)
    market = data.daily_market_index(labelled, validation)
    typical_weight = labelled["weight"].abs().median()

    model = RateModel().fit(data.clean(labelled, market, typical_weight))

    validation["predicted_rate"] = model.predict(data.clean(validation, market, typical_weight))
    template = pd.read_csv(data.TEMPLATE_FILE)[["load_id"]]
    result = template.merge(
        validation[["load_id", "predicted_rate"]], on="load_id", validate="one_to_one"
    )
    if len(result) != len(template):
        raise ValueError("Some loads in the template have no prediction")
    result.round({"predicted_rate": 2}).to_csv("validation_predictions.csv", index=False)

    # The chart rows have no coordinates and no market index. The coordinates come from the same
    # cities elsewhere in the data, the index from the loads in validation.csv on that day.
    december = data.read(data.DECEMBER_FILE)
    cities = data.city_coordinates(labelled, validation)
    for side in ("pickup", "delivery"):
        december[f"{side}_lat"] = december[side].map(cities["lat"])
        december[f"{side}_lon"] = december[side].map(cities["lon"])
    rates = model.predict(data.clean(december, market, typical_weight))
    chart = pd.read_csv(data.DECEMBER_FILE)
    chart["predicted_rate"] = rates.round(2)
    chart.to_csv(data.DECEMBER_FILE, index=False)

    print(f"Wrote {len(result):,} predictions and {len(chart)} December days.")


if __name__ == "__main__":
    main()
