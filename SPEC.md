# loadcast — Specification

Status: v0.1 (skeleton implemented, results pending). This document defines *what* the
repository does and *why*. It is the reference for every design decision; the code
should not contradict it.

---

## 1. Goal and non-goals

**Goal.** Provide a minimal, readable and fully reproducible benchmark of day-ahead
electricity load forecasting models on public European data, answering three
questions:

1. How do gradient-boosted trees (XGBoost), a recurrent network (LSTM) and an
   attention-based network (Transformer) compare on the *same* information set?
2. Do any of them beat the official forecast published by the transmission system
   operator (TSO)? Is the difference statistically significant?
3. Which exogenous variables matter, and how much?

**Design principles.**

- *One token.* A user needs only an ENTSO-E API key. Weather comes from a
  key-less API.
- *One command.* `make all` reproduces every number and figure in `results/`.
- *Readable over clever.* Each model is a single file of a few hundred lines,
  with no forecasting framework in between. The networks are written in plain
  PyTorch so that every architectural choice is explicit.
- *Honest evaluation.* No look-ahead, no tuning on the test set, and
  significance tests instead of bare leaderboards.

**Non-goals.** Real-time operation or serving, sub-national forecasts, long-term
(multi-year) projections (see [DemandCast](https://github.com/open-energy-transition/demandcast)
for those), and squeezing out the last 0.1% of MAPE by heavy hyper-parameter search.

---

## 2. Forecasting problem

| Item | Definition |
|---|---|
| Target | Hourly *actual total load* (MW) reported to ENTSO-E (article 6.1.a), averaged to hourly resolution |
| Forecast day | UTC day *D*, hours 00:00–23:00 UTC (24 values) |
| Issue time | 09:00 UTC on *D-1*, i.e. before the day-ahead market gate closure (12:00 CET) |
| Lead times | 15h (first hour of *D*) to 38h (last hour of *D*) |
| Output | Quantiles 0.1, 0.5, 0.9 for the ML models; a point forecast for the baselines |
| Scope | One model per country (ES, DE, FR by default; any ENTSO-E area can be added in `config.yaml`) |

**Information set at the issue time.**

| Information | Available? | How it is used |
|---|---|---|
| Load up to 08:00–09:00 UTC on *D-1* | yes | Sequence models: 168h history window ending at the issue time. Tabular models: lags ≥ 48h only, which are known for all 24 target hours. |
| Calendar for *D* (hour, weekday, holidays, bridges) | yes | Known future covariate |
| Weather for *D* | as a forecast | **Approximated by the realised weather** (§5, assumption A1) |
| TSO forecast for *D* | yes (published on *D-1*) | Benchmark only, never an input |

The guard `features.check_information_set` refuses configurations where the longest
lead time exceeds the minimum lag. `tests/test_models.py::test_no_leakage`
multiplies every load value after the issue time by 10 and asserts that no model's
forecast changes.

**Why UTC days?** It removes daylight-saving ambiguities (23h/25h local days). The
calendar features are computed in local time, because demand follows local clocks.

---

## 3. Data sources

| Source | Variables | Access | Module |
|---|---|---|---|
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) via [`entsoe-py`](https://github.com/EnergieID/entsoe-py) | Actual total load, TSO day-ahead total load forecast | API key (free) | `data/entsoe.py` |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 / ERA5-Land reanalysis) | 2m temperature, relative humidity, 10m wind speed, shortwave radiation | No key | `data/weather.py` |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | The same four variables as forecast 48h ahead (`previous_day2`), from 2024-01-20 | No key | `data/weather.py` |
| [`holidays`](https://github.com/vacanza/holidays) | National public holidays | Python package | `features.py` |

**Processing.**

- **Time convention: every hourly row describes the interval that starts at its
  timestamp**, `[hh:00, hh+1:00)` in UTC.
- ENTSO-E data come at 15/30/60-minute resolution in local time. Duplicated
  timestamps and zero or negative values (how the platform often encodes missing
  data, also removed by DemandCast) are dropped. The rest is converted to UTC and
  averaged to hourly resolution.
- Isolated one-hour gaps in the load are linearly interpolated, as in DemandCast.
  Longer gaps stay missing.
- Open-Meteo reports radiation as the mean over the *preceding* hour, so it is
  shifted by −1h. Temperature, humidity and wind are instantaneous values at the
  start of the hour.
- Weather is a **population-weighted average over the 7 largest metropolitan areas**
  of each country (coordinates and weights in `config.yaml`). This is a transparent
  proxy for the temperature "felt" by electricity consumers, the role played by
  population-weighted gridded data in DemandCast.
- Each download is cached per (source, country, year) as parquet under `data/raw/`.
  Re-running is free and interrupted downloads resume.
- `data/processed/{country}.parquet` is a complete hourly UTC index. Gaps stay as
  NaN, and each model drops the rows or windows it cannot use. Missing shares are
  logged by `loadcast build`.

**Why entsoe-py directly.** It is the de-facto client, well maintained, and returns
pandas objects. A wrapper of about 40 lines with caching is all that is needed.

---

## 4. Features (exogenous variables)

| Group | Variable | Rationale |
|---|---|---|
| Calendar (local time) | hour, day of week, month | Daily and weekly activity cycles |
| | day-of-year sin/cos | Smooth annual cycle (daylight, seasonal activity) |
| | `is_weekend`, `is_holiday` | Non-working days have a different load profile |
| | `is_bridge` | Working day between two days off (often taken off). **New compared with DemandCast.** |
| Weather | temperature | Main driver of heating and cooling demand |
| | HDD = max(0, 15.5 − T), CDD = max(0, T − 22) | Make the U-shaped temperature response piecewise-linear for linear and tree models |
| | 24h exponential moving average of T | Thermal inertia of buildings |
| | relative humidity, wind speed | Apparent temperature (heat index, wind chill) |
| | shortwave radiation | **Behind-the-meter PV**: rooftop solar lowers measured load on sunny hours. Increasingly important in ES, DE and NL. **New.** |
| Load lags (tabular models) | t−48h, t−72h, t−168h, t−336h, mean of [t−71h, t−48h] | Persistence and weekly seasonality, respecting §2 |
| Load history (sequence models) | 168 hours ending at the issue time | Lets the network learn its own lag structure |

**Deliberately excluded.** GDP and per-capita annual consumption (used by
DemandCast) are close to constant within a country-year and add nothing at a
day-ahead horizon.

**Candidates for future experiments** (§8): electricity price (endogenous, so it
needs care), school holidays, daylight duration, a COVID stringency index for
2020–21, and installed PV capacity × radiation.

---

## 5. Assumptions

| ID | Assumption | Consequence |
|---|---|---|
| A1 | **Perfect weather forecast.** Realised (reanalysis) weather stands in for the weather forecast available on *D-1*. | Standard in the literature ("ex-post" evaluation), but it **flatters our models relative to the TSO**, which used a real forecast. Comparisons with the TSO are therefore an *upper bound* on our skill. `loadcast backtest --weather forecast` removes A1 for the test days from 2024-01-20 on (§7). |
| A2 | The TSO forecast is the one published on ENTSO-E for *D*, issued on *D-1*. | Its exact issue time varies by TSO, but it is always before *D*. |
| A3 | Seven cities with fixed population weights represent national weather. | Coarse. It can be replaced by gridded population weighting without changing the interface. |
| A4 | National holidays only. | Regional holidays (e.g. German Länder, Spanish autonomous communities) are ignored. They partly enter the error. |
| A5 | One model per country, retrained once per test year. | The models do not adapt within the test year, which is conservative. |

---

## 6. Models

All models implement `Forecaster.fit(features, train_days, valid_days)` and
`Forecaster.predict(features, days)` (`models/base.py`). Full write-ups with
equations are in `docs/models/`.

| Model | Type | Inputs | Output | Why it is here |
|---|---|---|---|---|
| `seasonal_naive` | Baseline | load at t−168h | point | Floor: any model must beat it |
| `tso` | Baseline | published TSO forecast | point | The professional benchmark |
| `vanilla_mlr` | Econometric | trend, month, weekday×hour, cubic temperature × month/hour | point | Hong's GEFCom2012 benchmark. Shows how far domain-driven linear modelling goes without lags |
| `xgboost` | Gradient-boosted trees | calendar + weather + lags | quantiles | Strong tabular baseline |
| `lstm` | Seq2seq LSTM | 168h history + known future covariates | quantiles | Classic deep-learning approach for load |
| `transformer` | Custom Transformer | same as LSTM | quantiles | Attention model designed for this problem (§6.1) |

**Fairness.** The LSTM and the Transformer share windows, normalisation, loss,
optimiser, early stopping and seed (`models/neural.py`). Only the network differs.

### 6.1 Transformer design (`models/transformer.py`)

The Transformer is built from PyTorch primitives rather than taken from a
forecasting library. Each component targets a property of load data:

| Component | Origin | Motivation for load |
|---|---|---|
| Variable selection networks with gated residual units | TFT (Lim et al., 2021) | Per-input, per-time-step importance weights. They give interpretability (which variables drive the forecast) and suppress noisy inputs. |
| Daily patching (patch = 24h) | PatchTST (Nie et al., 2023) | A token is one day, so attention compares days rather than hours. The 168h history becomes 7 tokens, which cuts the attention cost 576× and reduces overfitting. |
| Direct multi-horizon decoder | — | 24 queries, one per target hour, built from that hour's known covariates plus a learned horizon embedding. Errors do not compound, unlike autoregressive decoding. |
| Instance normalisation of load (RevIN-style) | Kim et al. (2022) | The network forecasts the *shape* relative to the last week. It is robust to level shifts (COVID 2020, energy crisis 2022). |
| Quantile head + pinball loss | — | Probabilistic forecasts, evaluated by calibration |
| Pre-LayerNorm blocks | Xiong et al. (2020) | More stable training without warm-up |

**Ablations** (planned, each a one-line config change):
`patch_len: 1` (hourly tokens) vs `24`; VSN vs a plain linear embedding; with and
without instance normalisation; lookback of 168h vs 336h.

---

## 7. Evaluation protocol

- **Expanding-window backtest.** For each test year *Y* ∈ {2022, 2023, 2024}: train
  train on all data before *Y*, keep the last 90 days of that period for early stopping,
  and forecast every day of *Y* (the baselines are always included, so the DM test has a
  reference). Hyper-parameters are fixed in `config.yaml` and are never chosen using test data.
  They can be overridden per command (`--param section.name=value`; a run's card records what
  it used), and `loadcast tune` scores a small explicit grid on the validation days only.
- **Point metrics** (on the median): MAE, RMSE, MAPE.
- **Probabilistic metrics**: mean pinball loss over the quantiles, and the empirical
  coverage of the 10–90% interval (nominal 80%).
- **Conformal calibration** (`forecast.conformal`). Quantile models trained with the
  pinball loss are overconfident out of sample. After fitting, each outer quantile
  q_τ is shifted by the τ-quantile of the residuals y − q_τ on the validation days
  (conformalised quantile regression, one tail at a time). The median is not changed.
  The validation days also drive early stopping, so the correction can still be
  slightly too narrow. Models that will forecast with weather forecasts (`make train`,
  `--weather forecast`) are calibrated with archived weather forecasts on the
  validation days, because residuals under the realised weather are smaller and
  would make the live intervals too narrow; they fall back to the realised weather
  when fewer than 30 validation days have archived forecasts (before 2024-01-20). The
  48h-ahead archive is a little worse than the live forecast, so these intervals err
  on the wide side, and the card's `test` coverage, scored under A1, overstates it.
- **Without A1** (`--weather forecast`). The models are trained as usual, but the test
  days use archived weather forecasts issued 48h before each hour instead of the
  realised weather. 48h exceeds our longest lead time (38h), so these forecasts were
  available at the issue time and are slightly worse than the real ones: the result
  is a *lower bound* on our skill, the A1 backtest an upper bound. Archived forecasts
  start on 2024-01-20, so only the 2024 test year is covered, and its validation days
  (late 2023) are calibrated on the realised weather; predictions go to
  `results/predictions/{country}_forecast_weather.parquet`.
- **Significance**: a Diebold–Mariano test of every model against the TSO forecast.
  Hourly errors within a day are strongly correlated, so the test uses the daily
  mean absolute-error differential with the Harvey–Leybourne–Newbold correction
  (Ziel & Weron, 2018).
- **Breakdowns**: error by hour of day, by test year (2022 = energy crisis), and on
  holidays vs regular days.
- **Outputs**: `results/predictions/{country}.parquet` (all forecasts; a backtest
  filtered by model replaces only the (model, test year) pairs it re-ran),
  `results/metrics_{country}.csv`, `results/RESULTS.md` and `results/figures/`.
- **Where it runs.** Locally, never on GitHub Actions (GitHub never trains). The
  folds (country × test year) are independent and run in parallel processes.
  `loadcast backtest --run ID` also stores the scores in the cards of training run
  `ID`, and publishing the run again uploads them to the dashboard.
- **Three levels of evidence.** The backtest scores a *recipe* (code and settings),
  since a fair score needs models that have not seen the test years. A training run's
  *held-out test* (§10b) scores the exact saved models on days they never saw. The
  live track scores them on the future, with real weather forecasts.

---

## 8. Roadmap

| Phase | Content | Status |
|---|---|---|
| 0 | Repository skeleton, data pipeline, 6 models, backtest, report, CI, tests (incl. leakage) | done |
| 0b | Live track: daily forecasts with real weather forecasts, versioned training runs chosen in `live.yaml`, `data` branch, dashboard on GitHub Pages (§10b) | done |
| 1 | First full run on ES/DE/FR 2018–2024. Publish `results/RESULTS.md` and summarise it in the README | next |
| 2 | Transformer ablations (§6.1) and a feature-group ablation (calendar / weather / lags / PV) | |
| 3 | Remove assumption A1 with archived weather forecasts (Open-Meteo Previous Runs API), giving a like-for-like comparison with the TSO | done for 2024 (`--weather forecast`) |
| 4 | Optional: zero-shot foundation model (Chronos / TimesFM) as a 7th competitor; conformal calibration of the intervals | conformal done |

---

## 9. Repository layout

```
config.yaml              single source of truth for an experiment
src/loadcast/
  data/                  entsoe.py, weather.py, dataset.py (download + build)
  features.py            calendar, weather and lag features, information-set guard
  windows.py             tensors for the sequence models, instance normalisation
  models/                base, baselines, xgb, neural (shared training), lstm, transformer
  backtest.py            expanding-window folds
  tune.py                small hyper-parameter grid, validation days only
  metrics.py             MAE/RMSE/MAPE, pinball, coverage, Diebold–Mariano
  report.py              tables and figures
  live.py, dashboard.py  training runs, daily forecast, static dashboard
  cli.py                 loadcast {download,build,backtest,tune,report,train,publish,fetch,forecast,dashboard}
live.yaml                which training runs forecast every day
docs/models/             one page per model: equations, assumptions, limitations
tests/                   synthetic data; features, metrics, models, leakage
```

## 10b. Operations (live track)

| Item | Definition |
|---|---|
| Training runs | Trained **by hand**, never on a schedule (`make train`): all data up to yesterday except the last `training.test_days` (30), which are held out; the 90 days before them are used for early stopping. The card scores the saved models and the TSO on the held-out days (`test`: §7 metrics and Diebold–Mariano), so every run comes with an honest score. The published models are the scored ones, not refitted, so they are `test_days` older than the data. Every run also trains the baselines (`seasonal_naive`, `tso`), whatever the model selection. Each run has an id (`YYYYMMDD-HHMM` UTC by default), is pickled under `models/{run}/{country}/` with a model card (`card.json`: periods, hyper-parameters, validation MAE/MAPE, learning curves of the iteratively trained models, conformal shifts and the weather they were calibrated on, commit) and is published with `loadcast publish --run {run}` as the release `models-{run}` (the models plus `{run}-cards.json`, so every published run is described on the dashboard). Releases are never overwritten |
| Live runs | `live.yaml` lists the (run, models) pairs that forecast every day. The same model may appear under several runs, so a new run is compared live with the old one before the old one is removed |
| Daily run | 09:20 UTC. Downloads the releases of the live runs, fetches the last 21 days of ENTSO-E load and the Open-Meteo **forecast** (not reanalysis), masks every load value at or after the 09:00 issue time, and forecasts the next UTC day with every live pair. It runs again when `live.yaml` or the dashboard change on `main`; it then only adds pairs that have not forecast that day yet (their `issued_at` records the later weather forecast they used) |
| Backfill | A day the daily job missed can be forecast later by hand (`loadcast backfill --day D`, after `loadcast fetch`): load at or after the issue time is masked as usual, and since the weather forecast of that morning is gone, every hour uses the forecast issued 48h before it (Open-Meteo Previous Runs API, as in the backtest without A1), which was available at the issue time. Only missing pairs are added; their `issued_at`, later than the issue time, marks them as backfilled |
| Publication delay | Load hours within the 48h before issue that ENTSO-E has not published yet are filled with the value 168h earlier, and the run logs how many |
| Record | `data` branch: `forecasts/{cc}/{day}.csv` (one row per hour, model and run; rows are only ever added), `actuals/{cc}/{day}.csv` (load and TSO forecast from tomorrow, TSO only, and today, the hours published so far, back to 7 days ago; rewritten daily because ENTSO-E completes and revises data), `runs/{day}.json` (status per country, duration, commit), `cards/{run}/{cc}.json` (card of every run that has forecast) |
| Dashboard | Four tabs: *Live results* (forecasts vs actuals, leaderboard), *Training* (each published run: validation scores, learning curves, hyper-parameters, comparison of runs), *Backtest* (`results/`), *Daily jobs* |
| Scoring | The dashboard joins forecasts with actuals in the browser, so the visitor picks the runs, the window (7 days, 30 days, all) and any past day. Metrics: MAE, RMSE, MAPE, bias, pinball and 80% coverage. The TSO forecast is read from the actuals files, which are refreshed after publication, and is scored on the days some model forecast |
| Failure handling | A failing country does not stop the others, and within a country a failing model does not stop the others: their forecasts are saved and the country is recorded as `partial` with the models that failed (e.g. a sequence model whose 168h history has a gap older than 48h). The run is recorded even if every country fails, and the dashboard shows it |
| Storage | GitHub only for now (small CSVs, release assets). Migration to Cloudflare R2 is tracked in [#1](https://github.com/franrolotti/loadcast/issues/1) |

## 10. References

- Hong, T. (2010). *Short term electric load forecasting*. PhD thesis, NCSU. Vanilla benchmark.
- Hong, T., Pinson, P., Fan, S. (2014). Global Energy Forecasting Competition 2012. *IJF* 30(2).
- Lim, B., Arık, S., Loeff, N., Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *IJF* 37(4).
- Nie, Y., Nguyen, N., Sinthong, P., Kalagnanam, J. (2023). A time series is worth 64 words (PatchTST). *ICLR*.
- Kim, T. et al. (2022). Reversible instance normalization for accurate time-series forecasting against distribution shift. *ICLR*.
- Xiong, R. et al. (2020). On layer normalization in the Transformer architecture. *ICML*.
- Ziel, F., Weron, R. (2018). Day-ahead electricity price forecasting with high-dimensional structures. *Energy Economics* 70.
- Romano, Y., Patterson, E., Candès, E. (2019). Conformalized quantile regression. *NeurIPS*.
- Diebold, F., Mariano, R. (1995). Comparing predictive accuracy. *JBES* 13(3).
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
- Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. *Neural Computation* 9(8).
