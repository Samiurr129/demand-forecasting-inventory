# Supply Chain Demand Forecasting and Inventory Optimisation

**Samiur Rahman**, Doctoral Researcher, University of Gloucestershire.
Research interests: supply chain, machine learning, explainable AI, hydrogen freight and Net Zero.

A demand forecasting and inventory project on real retail data. Seven forecasting
models are compared on a held-out peak-season test period, and the best forecast is
turned into reorder decisions whose cost and service consequences are simulated
against fixed and trailing-average policies. An interactive Streamlit demo lets
you change the service level, lead time and costs and watch the trade-offs move.

## Demo

The interactive app is `streamlit_app.py`. It shows KPI cards (model MAE, safety
stock, reorder point, simulated cost, fill rate), an actual vs forecast chart with
a future horizon and interval, simulated stock levels, and the service level vs
cost trade-off. Sidebar controls cover model choice, forecast horizon, service
level, lead time, and holding, stockout and ordering costs.

![Actual demand vs one-step-ahead forecasts on the test period](figures/03_forecast_vs_actual.png)

![Simulated stock on hand under three reorder policies](figures/06_inventory_levels.png)

![Service level vs simulated cost and fill rate](figures/07_service_level_tradeoff.png)

Animated version of the service level interaction, generated from the same
simulation code as the app (`scripts/make_demo_gif.py`):

![Animated service level trade-off](assets/demo-service-level.gif)

### How to run the demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the local address Streamlit prints (usually http://localhost:8501).
The app is deploy-ready for Streamlit Community Cloud: `streamlit_app.py` sits at
the repository root, dependencies are in `requirements.txt`, and the theme is in
`.streamlit/config.toml`. It has not been deployed.

## Problem and business relevance

Retail and wholesale supply chains lose money in two opposite ways: stockouts lose
sales, and excess stock ties up cash and warehouse space. Reorder points set from
historical averages fail exactly when demand shifts, for example in the run-up to
Christmas. This project asks three practical questions:

1. How accurately can daily demand be forecast in a peak period that looks
   nothing like the training average?
2. How much safety stock does a given service level actually require?
3. Does a forecast-driven reorder point beat simpler adaptive rules, or is most
   of the gain just from adapting at all?

## Data

Source: UCI Machine Learning Repository, **Online Retail** dataset (Chen, 2015),
https://archive.ics.uci.edu/dataset/352/online+retail. Transactions from a UK
online retailer selling giftware, mostly to wholesalers, from 1 December 2010 to
9 December 2011.

Cleaning, applied in `src/data.py`:

- Cancelled invoices (invoice numbers starting with C), non-positive quantities
  and non-positive prices are removed.
- Two exceptional single lines above 10,000 units (74,215 and 80,995 units) are
  excluded, because one bulk line would otherwise dominate an entire day.
- Transactions are aggregated to daily units. The processed series is saved in
  `data/processed/daily_demand.csv` (374 days, 5,433,166 units in total) so the
  project runs offline. Delete that file and rerun to download and rebuild it
  from UCI.
- Saturdays have zero demand throughout (53 Saturdays, 69 zero days in total,
  including holidays). They are kept as genuine zero-demand days, so models must
  learn the weekly trading pattern rather than have it cleaned away.

Demand is strongly weekly: Thursday averages 22,400 units, Sunday 8,887 units and
Saturday zero. The test period is the pre-Christmas peak, 15 October to
9 December 2011 (56 days), where mean demand was 23,605 units per day against a
training mean of 12,929 units per day, a rise of about 83%. That shift is the
point of the exercise, and also its main limitation.

## Approach

- **Split:** time-based only. Train on the first 318 days, test on the last
  56 days. No shuffling, no random split.
- **Evaluation:** rolling one-step-ahead forecasts. The forecast for day t may
  use actual demand up to day t-1, never day t itself. Lag and rolling features
  are shifted so they cannot leak the target.
- **Models:** naive (lag 1), seasonal naive (lag 7), 7-day and 28-day moving
  averages, additive Holt-Winters with weekly seasonality implemented from
  scratch (parameters chosen by grid search on training errors only: alpha 0.3,
  beta 0.01, gamma 0.3), ridge regression on lag and calendar features
  implemented from scratch with the closed-form solution, and gradient boosting
  (scikit-learn `HistGradientBoostingRegressor`). Trend, month and annual
  features are excluded from gradient boosting because trees cannot extrapolate
  beyond training values, and peak-season values sit outside that range.
- **Metrics:** MAE, RMSE, sMAPE, MAPE on non-zero days only (MAPE is undefined
  when actual demand is zero), and bias.
- **Inventory:** reorder point equals mean lead-time demand plus safety stock,
  where safety stock is z x sigma x square root of lead time. Three policies are
  simulated over the test period with identical costs and starting stock: a
  fixed reorder point calibrated on the training period, a trailing 28-day
  average reorder point updated daily, and a forecast-driven reorder point using
  genuine multi-step lead-time forecasts made only from data available on each
  day. Safety stock for the forecast policy uses forecast error variability
  (sigma = 8,852 units), estimated out of sample on the last 56 training days,
  not on the test period.
- **Simulation assumptions (illustrative, not observed company costs):** 7-day
  fixed lead time, 95% target cycle service level, order quantity of about one
  week of training-mean demand (90,500 units), holding cost £0.005 per unit per
  day, stockout cost £1.00 per lost unit, fixed order cost £750, unmet demand
  lost rather than backordered, and one aggregate stock pool for all products.

## Key findings

Forecast accuracy on the 56-day test period, from running `python main.py`:

| Model | MAE (units/day) | RMSE | sMAPE (%) | MAPE % (non-zero days) | Bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holt-Winters | 5,518 | 7,122 | 41.6 | 25.3 | 232 |
| Seasonal naive (lag 7) | 5,788 | 7,919 | 22.0 | 25.9 | 1,081 |
| Ridge (lag features) | 6,334 | 8,130 | 49.8 | 23.2 | 2,761 |
| Gradient boosting | 7,103 | 9,186 | 54.6 | 31.5 | 5,492 |
| Moving average (7d) | 10,196 | 12,677 | 56.4 | 34.0 | 652 |
| Moving average (28d) | 10,349 | 12,739 | 57.0 | 34.8 | 1,037 |
| Naive (lag 1) | 12,726 | 15,652 | 82.7 | 45.0 | -92 |

- Holt-Winters wins on MAE, about 5% better than seasonal naive and 57% better
  than the naive forecast, because it adapts its level while respecting the
  weekly pattern including zero Saturdays.
- Seasonal naive has the best sMAPE (22.0%). Metric choice changes the ranking,
  which is why several metrics are reported rather than one.
- Gradient boosting under-forecasts badly in the peak (bias 5,492 units per
  day). Tree models cannot extrapolate a rising level they have never seen.
  This is a useful, honest failure, not a tuning problem.
- Moving averages smooth away the weekly pattern and perform poorly.

Inventory simulation over the same 56 days, under the stated cost assumptions:

| Policy | Total cost (£) | Fill rate (%) | Lost units | Average stock (units) | Orders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed reorder point | 169,184 | 88.9 | 146,955 | 47,244 | 12 |
| Trailing 28-day average | 36,836 | 99.8 | 2,492 | 82,477 | 15 |
| Forecast-driven | 36,452 | 99.9 | 1,039 | 86,294 | 15 |

- The fixed reorder point (131,329 units, safety stock 40,829 units) was
  calibrated on pre-peak demand and stockouts followed: 146,955 lost units and
  an 88.9% fill rate in the simulation.
- The forecast-driven policy cuts simulated cost to £36,452 with a 99.9% fill
  rate, but the trailing-average policy, which also adapts, reaches £36,836 and
  99.8%. The forecast model itself adds only about £384 (about 1%) over the
  simple adaptive rule in this simulation, at higher average stock. Most of the
  gain comes from adapting the reorder point to rising demand, not from model
  sophistication. Any claim of a 79% saving against the fixed policy would be a
  peak-season stress-test result, not an expected year-round saving.
- Safety stock from forecast error variability (38,524 units) is only slightly
  below safety stock from raw demand variability (40,829 units), because daily
  demand in this dataset is genuinely volatile. Better forecasts help mainly
  through the mean, not by shrinking the buffer.
- In the service level sweep, forecast-policy simulated cost is lowest near a
  95% target (£36,452) and rises at 99.5% (£41,873) as holding cost outweighs
  avoided stockouts under these cost assumptions. The fixed policy keeps
  improving up to 99.5% because it starts from the wrong mean.

All savings figures are simulation results under the stated assumptions. They
are not observed savings from a real operation.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py                          # forecasts, simulation, charts, results
python -m unittest discover -s tests -v # smoke tests
streamlit run streamlit_app.py          # interactive demo
```

`main.py` writes seven charts to `figures/`, model scores, test forecasts,
policy comparison and the service level sweep to `results/`, and prints the
headline numbers. Random seeds are set (42) where randomness is used.

## Project structure

```text
streamlit_app.py        Interactive demo (Streamlit Community Cloud ready)
main.py                 Entry point: models, simulation, charts, results
src/data.py             UCI download, cleaning, daily aggregation
src/models.py           Baselines, Holt-Winters, ridge, gradient boosting
src/inventory.py        Safety stock, reorder point, policy simulation
src/pipeline.py         Shared pipeline used by main.py and the app
scripts/make_demo_gif.py  Animated service level visual
data/processed/         Daily demand series derived from UCI Online Retail
figures/                Charts (PNG)
assets/                 Demo animation
results/                Scores, forecasts, policy and sweep tables (CSV, JSON)
tests/test_smoke.py     Unit and smoke tests
STUDY-GUIDE.md          Study notes, worked maths and interview questions
```

## Limitations

- One aggregate stock pool stands in for thousands of SKUs. Real decisions are
  per product, with different lead times, margins and shelf lives.
- The test period is a single pre-Christmas peak from one retailer in 2011.
  Results, especially the fixed-policy failure, should not be generalised to
  normal trading periods without further backtests across other seasons.
- Accuracy is one-step-ahead. Lead-time demand forecasts are recursive
  multi-step forecasts, which are less accurate than the headline MAE suggests.
- Daily demand is treated as independent across days and lead time as fixed.
  The safety stock formula depends on both assumptions.
- Costs are illustrative planning assumptions chosen to expose the trade-off,
  not estimates from the retailer's accounts. Different costs move the optimal
  service level, which the demo lets you test.
- No price, promotion, weather or marketing features are available in the
  source data, and returns are excluded rather than netted against demand.
- The approximate forecast interval in the demo uses a square-root-of-horizon
  rule from test RMSE. It is a planning interval, not a calibrated
  probabilistic forecast.

## What was learned

- A well-specified classical method (Holt-Winters) can beat machine learning
  when the test period shifts outside the training range. Checking bias, not
  just MAE, exposed the gradient boosting failure.
- Leakage hides in inventory simulation as easily as in forecasting: summing
  one-step forecasts across a lead time quietly uses future actuals. Genuine
  multi-step forecasts made day by day are the honest version.
- A fair adaptive baseline (trailing average) changes the business story.
  Without it, the forecast model would have taken credit for gains that simple
  adaptation delivers.
- Zero-demand Saturdays and two extreme bulk lines matter more to daily
  forecasting than model choice. Cleaning decisions need to be documented,
  not buried.

## Licence

MIT. See `LICENSE`. Dataset: UCI Machine Learning Repository, Online Retail
(Chen, 2015). Please cite the dataset source if you reuse the data.
