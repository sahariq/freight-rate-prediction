# Freight rate prediction

Predicts the posted rate of 12,000 truck loads in November and December 2025, after learning from 48,000 loads between January and October.

On months the model has not seen, the average error is about **1.5%** on normally priced loads. A plain price per mile for each truck type is off by 8.3%. The full write-up is in [report.pdf](report.pdf).

**Try it live:** https://freight-rate-prediction-omega.vercel.app prices any load for November or December in the browser, with no setup. `export_web.py` saves the trained model for that page (`web/`).

## Run it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

1. Put `train_test.csv`, `validation.csv` and `validation_predictions_template.csv` from the assessment in `data/`. They are not in this repository. `december_chart_inputs.csv` is here, already filled in.
2. Run:

```bash
uv sync
uv run python predict.py
uv run python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`predict.py` trains the model, writes `validation_predictions.csv` and fills in the December file. `score.py` is Spotter's own checker and draws `scorer_results/candidate_december.png`.

Without uv: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, then run the same commands without `uv run`.

Other commands:

```bash
uv run python backtest.py   # every score in the report, about 2 minutes
uv run python figures.py    # the report charts
uv run pytest               # tests, no data files needed
uv run ruff check .         # lint
```

## How it works

1. **Clean** (`freight/data.py`). Negative weights become positive, and missing weights and market values are filled. No load is dropped from the predictions.
2. **Ignore wrong prices while training** (`freight/model.py`). 677 training loads cost far more or less than similar loads, so the model does not learn from them.
3. **Linear model for trends.** It handles the market index, the slow rise over the year, the weekday and the climb at the end of each quarter. Trees cannot predict beyond the dates they were trained on, and all the loads to predict are later than the training data.
4. **Trees for lane detail.** LightGBM corrects what the linear model misses about distance, weight, equipment and location.

The model predicts the log of dollars per mile, then multiplies by the distance.

## Why quote_signal is not used

It looks like the best column in the file, but its link to the price keeps changing. It copies the price per mile in five months, mirrors it in four, and means nothing in August. In November and December it has no link to the model's predicted prices, so it looks like August again. In August, using it raised the error from 1.33% to 1.61%.

## Files

| Path | What it is |
|---|---|
| `freight/` | Cleaning, features and model |
| `predict.py` | Writes both prediction files |
| `backtest.py`, `backtest_results.json` | Validation and its scores |
| `figures.py`, `figures/` | Report charts |
| `validation_predictions.csv` | The 12,000 predictions |
| `report.pdf` | Validation approach, split and December chart |
| `score.py` | Spotter's checker, unchanged |
