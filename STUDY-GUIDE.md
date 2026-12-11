# Study Guide: Demand Forecasting and Inventory Optimisation

## Shortest summary to memorise

Real UCI Online Retail data, daily units, 374 days. Train 318 days, test the
last 56 days (pre-Christmas peak, demand up about 83% on the training mean).
Seven models, rolling one-step-ahead forecasts. Holt-Winters wins on MAE
(5,518 units/day), seasonal naive wins on sMAPE, gradient boosting fails by
under-forecasting the peak because trees cannot extrapolate. Inventory:
reorder point = mean lead-time demand + safety stock, safety stock =
z x sigma x sqrt(lead time). In simulation the fixed reorder point stockouts
(fill rate 88.9%), the forecast-driven policy reaches 99.9% at £36,452, but a
trailing 28-day average reaches 99.8% at £36,836. Lesson: adapting the reorder
point matters most; the model adds about 1% over simple adaptation here.

## Concepts step by step, in plain words

1. **Demand series.** Add up units sold each day. Saturdays are zero because
   there is no trading. Keep the zeros: the pattern is information.
2. **Time-based split.** Train on the past, test on the future. Never shuffle
   time series data, because shuffling lets the model peek at the future.
3. **One-step-ahead forecast.** Forecast tomorrow using data up to today, then
   move one day forward and repeat. Honest, and how daily planning works.
4. **Baseline first.** Seasonal naive says tomorrow equals the same day last
   week. Any fancy model must beat that to justify itself.
5. **Holt-Winters.** Three parts: level (where demand is), trend (where it is
   heading), seasonal pattern (day-of-week shape). Each day, nudge each part
   towards what actually happened. Alpha, beta and gamma control the nudges.
6. **Lag features.** Give a regression model yesterday, last week, the 7-day
   and 28-day averages, and calendar facts. Shift everything so no feature
   sees the day being forecast. That shift is the anti-leakage step.
7. **Ridge regression.** Ordinary regression plus a penalty on large
   coefficients, which stops the model overfitting noisy lags.
8. **Gradient boosting.** Many small decision trees, each fixing the errors of
   the ones before. Powerful inside the training range, unable to predict a
   level higher than anything it has seen.
9. **Metrics.** MAE is the average miss in units. RMSE punishes big misses
   harder. MAPE is percentage error but breaks when actual demand is zero.
   sMAPE is a symmetric percentage that survives zeros. Bias shows systematic
   over or under-forecasting.
10. **Safety stock.** Extra stock held purely because demand is uncertain.
    Bigger uncertainty, longer lead time or higher service target all mean
    more safety stock.
11. **Reorder point.** The stock level that triggers a new order: enough to
    cover average demand during the lead time, plus safety stock.
12. **Fill rate.** Percentage of demand met from stock. Different from cycle
    service level, which is the probability of no stockout in a cycle.
13. **Simulation.** Replay the test period day by day under each policy:
    deliveries arrive, demand is met or lost, orders are placed. Same costs,
    same starting stock, so the comparison is fair.
14. **Fair baseline for policies.** A trailing-average reorder point also
    adapts. Without it, you credit the forecast model for gains that simple
    adaptation would have delivered anyway.

## Maths by hand first

### Safety stock and reorder point

Formula: safety stock = z x sigma_daily x sqrt(lead time in days).
Reorder point = mean_daily_demand x lead time + safety stock.

Worked example, small numbers. Mean daily demand 50 units, standard deviation
100 units, lead time 4 days, service level 95% so z = 1.645.

- sqrt(4) = 2.
- Safety stock = 1.645 x 100 x 2 = 329 units.
- Mean lead-time demand = 50 x 4 = 200 units.
- Reorder point = 200 + 329 = 529 units.

Say it in words: order when stock falls to 529, because you expect to sell 200
while waiting and want 329 spare for a bad week. This exact example is a unit
test in `tests/test_smoke.py`.

Project numbers, same method. Training mean 12,929 units/day, training
standard deviation 9,382 units, lead time 7 days, z for 95% = 1.645.

- sqrt(7) = 2.646.
- Safety stock (fixed policy) = 1.645 x 9,382 x 2.646 = about 40,829 units.
- Mean lead-time demand = 12,929 x 7 = 90,500 units.
- Reorder point = 90,500 + 40,829 = 131,329 units.
- Forecast policy replaces sigma with forecast error sigma 8,852:
  safety stock = 1.645 x 8,852 x 2.646 = about 38,524 units.

Why sqrt(lead time)? Variances of independent days add, so the standard
deviation of a sum grows with the square root of the number of days, not
linearly. Seven days of uncertainty is 2.65 times one day, not 7 times.

z values worth memorising: 90% = 1.28, 95% = 1.645, 97.5% = 1.96,
99% = 2.33, 99.5% = 2.58.

### MAPE and MAE by hand

Actual demand over 3 days: 100, 0, 200. Forecasts: 110, 5, 180.

- Absolute errors: 10, 5, 20. MAE = (10 + 5 + 20) / 3 = 11.7 units.
- MAPE needs actual in the denominator. Day 2 actual is 0, so MAPE is
  undefined there. On the two non-zero days: 10/100 = 10%, 20/200 = 10%,
  MAPE = 10%. Always state that zero days were excluded, and how many.
- sMAPE day 2: 2 x |0 - 5| / (|0| + |5|) = 200%. That is why sMAPE looks
  harsh for models that forecast small positive values on zero Saturdays.

### Bias check

Bias = mean(actual - forecast). Gradient boosting bias was +5,492 units/day:
on average it forecast about 5,492 units too few every day of the peak. A
model can have a decent MAE and still be dangerous for inventory if bias is
large, because reorder points inherit the bias.

## Shortest-form syntax

```python
y.shift(7)                      # seasonal naive feature, lag 7
y.shift(1).rolling(7).mean()    # trailing mean, no leakage
train, test = y.iloc[:-56], y.iloc[-56:]   # time-based split
mae = np.mean(np.abs(actual - forecast))
rmse = np.sqrt(np.mean((actual - forecast) ** 2))
from statistics import NormalDist
z = NormalDist().inv_cdf(0.95)  # 1.645
safety_stock = z * sigma * np.sqrt(lead_time)
reorder_point = mean_daily * lead_time + safety_stock
```

Streamlit essentials used in the app:

```python
st.sidebar.slider("Lead time (days)", 1, 21, 7)
st.metric("Fill rate", f"{fill_rate:.1f}%")
st.plotly_chart(fig, width="stretch")
@st.cache_resource              # fit models once, not on every click
```

## Likely interview questions, with model answers from this project

**Why a time-based split and not cross-validation with shuffling?**
Shuffling leaks future demand patterns into training and flatters every model.
I trained on 318 days and tested on the final 56, which is how the forecast
would be used in practice.

**Why did Holt-Winters beat gradient boosting?**
The test period was the pre-Christmas peak, mean demand about 83% above the
training mean. Holt-Winters adapts its level daily and models the weekly
pattern, including zero Saturdays. Gradient boosting cannot predict levels
outside its training range, so it under-forecast with a bias of about
5,492 units per day. MAE was 5,518 against 7,103.

**How did you prevent leakage?**
Lag and rolling features are shifted by at least one day. Holt-Winters
parameters were grid-searched on training data only. Safety stock sigma was
estimated on the last 56 training days, not the test period. Lead-time demand
forecasts in the simulation are genuine multi-step forecasts using only data
available on each day, not sums of one-step forecasts that peek inside the
lead time.

**Explain safety stock to a non-technical manager.**
It is spare stock for uncertainty. If demand were perfectly predictable you
would need none. The more variable demand is, the longer you wait for
deliveries, and the higher the service you promise, the more spare stock you
hold, and holding it costs money every day.

**Your simulation shows a 79% cost saving. Do you believe it?**
Not as a general claim. It compares against a fixed reorder point calibrated
before an 83% demand surge, in a single peak season, under illustrative
costs. Against a trailing-average policy that also adapts, the forecast model
saves about 1%. The honest headline is that adaptation matters most.

**What would you do next with more time or data?**
Backtest across several seasons, move from one aggregate pool to per-SKU
policies with ABC classification, add price and promotion features, model lead
time variability, and use probabilistic forecasts so safety stock comes from
the forecast distribution rather than a normal approximation.

**How does this connect to your doctoral research?**
It is the operational end of supply chain analytics: forecasting and inventory
decisions under uncertainty and seasonal stress. The same discipline, honest
baselines, leakage control and stated assumptions, applies to my work on
hydrogen freight and Net Zero supply chains, where demand and infrastructure
uncertainty are even larger.

## Practise checklist

- [ ] Recompute safety stock and reorder point by hand for 90%, 95% and 99%.
- [ ] Explain why sqrt(lead time) appears, without looking.
- [ ] Run `python main.py` and match every README number to the output.
- [ ] Change the service level and lead time in the app. Predict the direction
      of cost and fill rate before you move each slider.
- [ ] Find the leakage protection in `src/models.py` (`make_features`) and in
      `src/pipeline.py` (`lead_time_forecast_sums`). Explain both aloud.
- [ ] Refit with a different test window, for example the last 28 days, and
      note how the model ranking changes.
- [ ] Explain the gradient boosting failure and the trailing-average baseline
      in two sentences each, as you would in an interview.
- [ ] Run the tests: `python -m unittest discover -s tests -v`.
