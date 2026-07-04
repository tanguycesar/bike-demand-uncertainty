# Bike-Sharing Demand Forecasting with Conformal Prediction Intervals

[![CI](https://github.com/tanguycesar/bike-demand-uncertainty/actions/workflows/ci.yml/badge.svg)](https://github.com/tanguycesar/bike-demand-uncertainty/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Forecasting hourly bike-share demand is easy to do *approximately* and hard to do *reliably*: an
operator deciding how many bikes to rebalance at 8am needs more than a point estimate — it needs to
know how wrong that estimate can be. This project builds a leakage-free forecasting pipeline on the
[UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (17,379
hourly records, Washington D.C., 2011–2012) and wraps the best model with **conformal prediction
intervals** that carry a distribution-free coverage guarantee.

The interesting part: on time series, the textbook guarantee **breaks** — and this project measures
that failure and fixes it with **Adaptive Conformal Inference** (Gibbs & Candès, 2021).

![Forecast with adaptive conformal intervals](reports/figures/predictions_week.png)

## Results

Chronological split — train: Jan 2011 → Jun 2012 (13,003 h) · calibration: Jul → Sep 2012 (2,208 h)
· test: **Oct → Dec 2012** (2,168 h, never seen by any model).

**Point forecasting** (test set):

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|
| Baseline — mean per (hour, working day) | 88.5 | 129.2 | 0.59 |
| Ridge regression | 113.5 | 151.1 | 0.44 |
| Random Forest | 54.1 | 80.1 | 0.84 |
| **Gradient Boosting (HistGB)** | **46.5** | **70.4** | **0.88** |

**Uncertainty quantification** (target coverage 90%):

| Interval method | Coverage | Mean width (rentals/h) |
|---|---|---|
| Split conformal | 86.6% ❌ | 180 |
| Conformalized Quantile Regression (CQR) | 82.7% ❌ | 186 |
| **Adaptive Conformal Inference (ACI-CQR)** | **90.0% ✅** | 226 |

![Coverage and width comparison](reports/figures/interval_comparison.png)

## Why the static guarantee fails here — and how ACI repairs it

Conformal prediction promises `P(y ∈ interval) ≥ 1 − α` under a single assumption:
**exchangeability** between calibration and test points. This dataset violates it twice — demand is
strongly seasonal, and the bike-share system itself grew ~65% between 2011 and 2012. Calibrating on
summer and testing on autumn/winter means the calibration residuals underestimate the test
residuals, and both static methods undercover (86.6% and 82.7% instead of 90%).

**Adaptive Conformal Inference** treats coverage as a control problem. Each hour, after the
forecast is issued, the true demand is observed (as it would be in production) and the miscoverage
level is nudged:

```
α_{t+1} = α_t + γ · (α − err_t)      err_t = 1 if y_t missed the interval, else 0
```

Too many misses → intervals widen; too few → they shrink. Long-run coverage converges to the target
**regardless of distribution shift**, at the cost of moderately wider intervals (226 vs 186). On the
test period it lands exactly on 90.0%.

The intervals are also *adaptive in the input*: built on quantile regressors (CQR), they widen
during volatile commute peaks and tighten during predictable night hours:

![Interval width by hour](reports/figures/width_by_hour.png)

## Methodology notes

- **Leakage control.** The raw data contains `casual` and `registered`, which sum exactly to the
  target — dropped at load time. The split is strictly chronological: a random split would place
  hours from the same day in both train and test and inflate every metric.
- **Exogenous features only** (calendar + weather + cyclical sin/cos encodings of hour, month,
  weekday), so the model can forecast any future hour without access to past demand. Lag features
  would tighten the intervals further; that extension is deliberately left out to keep the
  deployment story simple.
- **Honest baseline.** A two-line per-(hour, working-day) mean already reaches R² = 0.59; models
  are judged by how much they beat it, not by their absolute score.
- **Interpretability.** Permutation importance on the test set confirms the EDA: hour of day
  dominates (raw and cyclical encodings), followed by working day and temperature. Note that `yr`
  scores zero *by construction* — it is constant over the test period, so shuffling it changes
  nothing; its effect is real but only measurable on data spanning both years.

![Permutation importance](reports/figures/feature_importance.png)

## Repository structure

```
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb   # EDA: every modeling decision justified
├── src/bike_demand/
│   ├── data.py          # download + load, leaky columns dropped here
│   ├── features.py      # cyclical encodings, chronological 3-way split
│   ├── conformal.py     # split conformal, CQR, ACI (from scratch, ~100 lines)
│   ├── pipeline.py      # end-to-end: models -> intervals -> figures -> metrics
│   └── plots.py
├── tests/               # pytest: coverage guarantees, encodings, split disjointness
├── reports/             # metrics.json + all figures (generated by the pipeline)
└── .github/workflows/   # CI: ruff + pytest on every push
```

The conformal module is implemented **from scratch** (no MAPIE) on purpose: the three methods fit
in ~100 readable lines, and the finite-sample quantile correction `⌈(n+1)(1−α)⌉/n` — the detail
that makes the guarantee exact — is visible rather than hidden behind a library call.

## Reproducing

```bash
git clone https://github.com/tanguycesar/bike-demand-uncertainty.git
cd bike-demand-uncertainty
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m bike_demand.pipeline   # trains everything, writes reports/ (~2 min on a laptop)
pytest                           # 10 tests, including coverage-guarantee checks
```

The dataset (1 MB) ships with the repo; `data.py` re-downloads it from UCI if absent. Everything is
seeded — you should reproduce the tables above exactly.

## Limitations & next steps

- ACI's guarantee is on *long-run* coverage; short windows can locally over/under-cover. Tracking
  rolling coverage (or using DtACI / conformal PID variants) would strengthen this.
- Lag and rolling-window features would improve point accuracy at the cost of a more complex
  deployment (requires live demand data).
- Two years of data limit the study of year-scale drift; the growth trend is only observed once.

## References

- Romano, Patterson & Candès (2019). *Conformalized Quantile Regression*. NeurIPS.
- Gibbs & Candès (2021). *Adaptive Conformal Inference Under Distribution Shift*. NeurIPS.
- Angelopoulos & Bates (2023). *Conformal Prediction: A Gentle Introduction*. FnTML.
- Fanaee-T & Gama (2013). *Event labeling combining ensemble detectors and background knowledge*.
  Progress in AI. (Dataset.)
