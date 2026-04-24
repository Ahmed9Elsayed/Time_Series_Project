# ₿ Bitcoin Price Forecasting Portal
### Abyssal Tech Edition — Time-Series Analysis & Prediction Engine

> **Course:** Practical AI Engineering  
> **Dataset:** [Bitcoin BTC — 7 Exchanges, 1m Full Historical Data (Kaggle)](https://www.kaggle.com/datasets/jorijnsmit/binance-full-history)  
> **File Used:** `BTCUSDT-1m-*.csv` (Binance exchange)  
> **Deadline:** 24 April 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Tech Stack](#2-tech-stack)
3. [Project Structure](#3-project-structure)
4. [Setup & Installation](#4-setup--installation)
5. [Dataset](#5-dataset)
6. [Application Architecture](#6-application-architecture)
7. [Features by Tab](#7-features-by-tab)
8. [Forecasting Models](#8-forecasting-models)
9. [Technical Indicators](#9-technical-indicators)
10. [Risk & Statistical Metrics](#10-risk--statistical-metrics)
11. [Configuration Reference](#11-configuration-reference)
12. [Rubric Coverage](#12-rubric-coverage)
13. [Known Limitations](#13-known-limitations)

---

## 1. Project Overview

The **BTC Forecasting Portal** is a production-grade interactive web application built with Streamlit and Plotly for end-to-end Bitcoin price analysis and forecasting. The application accepts any Kaggle-style BTC historical CSV (including Binance 1-minute data up to 1 GB in size), automatically resamples it to daily OHLCV bars, and exposes a full six-tab analytical dashboard covering market overview, technical analysis, risk statistics, model forecasting, model comparison, and raw data exploration.

The UI follows an **Abyssal Tech** deep dark-mode aesthetic: charcoal `#121212` backgrounds, soft silver body text, neon electric blue (`#00b4d8`) for primary actions and projections, neon green (`#00ff88`) for bullish signals, and neon red (`#ff3d5a`) for bearish signals. All charts are rendered with Plotly and inherit the same colour system.

Three distinct forecasting algorithms are available — **Prophet**, **XGBoost**, and **ARIMA** — plus a meta-level **Ensemble** that combines all three using inverse-RMSE weighting, so better-performing models automatically receive higher influence in the final prediction.

---

## 2. Tech Stack

| Layer | Library | Version | Role |
|---|---|---|---|
| UI Framework | Streamlit | ≥ 1.35 | Multi-tab web dashboard, sidebar controls |
| Visualisation | Plotly | ≥ 5.22 | All interactive charts (zero Matplotlib) |
| Data Wrangling | pandas | ≥ 2.2 | Ingestion, resampling, gap-filling |
| Numerics | NumPy | ≥ 1.26 | Array operations, metric computation |
| Statistics | SciPy | ≥ 1.11 | Distribution fitting, VaR, skewness/kurtosis |
| Forecasting | Prophet | ≥ 1.1.10 | Decomposable trend + seasonality model |
| Forecasting | statsmodels | ≥ 0.14 | ARIMA(3,d,2) with ADF stationarity test |
| Forecasting | XGBoost | ≥ 2.0 | Gradient boosted trees on lag features |
| ML Utilities | scikit-learn | ≥ 1.4 | Train/val splitting, metric helpers |
| Fast CSV | PyArrow | ≥ 16.0 | Accelerated parsing of 600 MB files |
| Acceleration | numexpr / bottleneck | latest | Pandas numerical acceleration |

---

## 3. Project Structure

```
btc_forecasting_portal/
│
├── app.py                  ← Main Streamlit application (all logic in one file)
├── requirements.txt        ← All Python dependencies with minimum versions
├── README.md               ← This document
│
└── .streamlit/
    └── config.toml         ← Upload limit (1 GB), theme colours, server settings
```

---

## 4. Setup & Installation

### Prerequisites

- Python **3.10** or higher (3.11 recommended for Prophet build speed)
- `pip` package manager
- A C++ compiler (required to build Prophet / CmdStan):
  - **macOS:** `xcode-select --install`
  - **Windows:** [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
  - **Ubuntu/Debian:** `sudo apt-get install build-essential`

### Step-by-step

```bash
# 1. Unzip the submission
unzip btc_forecasting_portal.zip
cd btc_forecasting_portal

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Launch the application
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

> **Note — Prophet on Windows:** If `pip install prophet` fails, install CmdStan first:
> ```bash
> pip install cmdstanpy
> python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
> pip install prophet
> ```

---

## 5. Dataset

**Name:** Bitcoin BTC — 7 Exchanges, 1-Minute Full Historical Data  
**Source:** [https://www.kaggle.com/datasets/jorijnsmit/binance-full-history](https://www.kaggle.com/datasets/jorijnsmit/binance-full-history)  
**Exchange file:** `BTCUSDT-1m-*.csv` (Binance)  
**Approximate size:** ~600 MB per yearly file; the upload limit is set to **1 GB** in `config.toml`

### Download via Kaggle CLI

```bash
pip install kaggle
# Place your kaggle.json API key in ~/.kaggle/
kaggle datasets download -d jorijnsmit/binance-full-history
unzip binance-full-history.zip
```

### Supported Column Formats

The parser auto-detects column names in a case-insensitive, partial-match fashion. No manual renaming is required.

| Format | Timestamp Column | OHLCV Columns |
|---|---|---|
| **Binance 1-minute** | `open_time` (ms unix) | `open`, `high`, `low`, `close`, `volume` |
| **Kaggle daily** | `Date` | `Open`, `High`, `Low`, `Close`, `Volume` |
| **Generic** | Any column containing `date`, `time`, or `timestamp` | Any column containing `open`, `high`, `low`, `close`, or `price` |

### Data Pipeline

When you upload a Binance 1-minute file, the app performs the following pipeline automatically:

```
Raw 1m CSV (600 MB)
      │
      ▼
Detect timestamp column (unix ms → datetime)
      │
      ▼
Detect OHLCV columns (case-insensitive match)
      │
      ▼
Sort chronologically
      │
      ▼
Resample to 1D (open=first, high=max, low=min, close=last, volume=sum)
      │
      ▼
Reindex to full calendar range, forward-fill missing days
      │
      ▼
Drop all-NaN rows
      │
      ▼
Daily OHLCV DataFrame (~3,000 rows for 8 years of history)
```

A configurable CSV separator field is also provided in the Data Ingestion tab, allowing the parser to handle tab-separated or semicolon-separated files without code changes.

---

## 6. Application Architecture

### Session State Flow

Streamlit is stateless by design, so parsed data and forecast results are stored in `st.session_state` and shared across all six tabs:

```
File Upload → load_and_parse() → st.session_state["df"]
                                              │
                          ┌───────────────────┼────────────────────┐
                          │                   │                    │
                    Tab: Overview      Tab: Technical       Tab: Risk
                    Tab: Forecast      Tab: Comparison      Tab: Data
```

### Upload Handling

Large files (> 200 MB) can be loaded in two ways:

- **File uploader widget:** Accepts CSV files up to **1 GB** (configured via `maxUploadSize = 1000` in `.streamlit/config.toml`). The file is written to a temporary path, parsed, and the temp file is cleaned up immediately after.
- **Local file path input:** For files on the same machine as the Streamlit server, paste the absolute path directly. The PyArrow engine reads it in chunks without loading the entire file into Python memory at once.

### CSV Parsing Engine

The `robust_read_csv()` function tries three engines in order of speed:

1. **PyArrow** — fastest; handles 600 MB files in seconds
2. **C engine** — standard pandas fallback
3. **Python engine** — slowest but most tolerant of malformed rows (`on_bad_lines="skip"`)

### Resampling Strategy

Because the Binance source is 1-minute resolution, the raw data is aggregated to daily bars using OHLCV conventions:

| Field | Aggregation |
|---|---|
| Open | First value of the day |
| High | Maximum value of the day |
| Low | Minimum value of the day |
| Close | Last value of the day |
| Volume | Sum of all 1-minute volumes |

Gaps in the resulting daily series (weekends, holidays, exchange outages) are forward-filled with the previous day's close, following standard financial data practice.

---

## 7. Features by Tab

### Tab 1 — 📁 Data Ingestion

The entry point for all data loading. Users can either upload a CSV file directly (up to 1 GB) or provide a local file path for files that exceed the upload limit or are already on the server. After loading, the app auto-detects the timestamp and price columns and displays the first few rows. Users can override the detected columns via dropdown selectors if needed.

A resample frequency selector lets users choose to aggregate the data to daily, hourly, or 5-minute bars before preprocessing. Clicking **Apply Preprocessing** triggers the full pipeline described above and stores the cleaned DataFrame in session state, making it available to all other tabs.

**Key interactions:**
- Local file path input field for very large files
- Upload widget with 1 GB limit for smaller files
- Custom CSV separator input (comma, tab, semicolon)
- Column auto-detection with manual override dropdowns
- Resample frequency selector (1D / 1h / 5min / none)
- Preprocessing confirmation button with spinner and row count report

---

### Tab 2 — 📊 Market Overview

A high-level dashboard of BTC price history. The tab displays six KPI cards at the top, covering the current (most recent) price, 7-day change, 30-day change, 1-year change, all-time high, and all-time low. Each percentage-change card colour-codes its value: green for positive, red for negative.

Below the KPIs sits the primary full-history price chart with a Plotly range selector (3M / 6M / 1Y / 2Y / All) and a range-slide mini-chart. The user can toggle SMA 20 as a visual overlay directly on this tab.

A volume bar chart (when the dataset contains a volume column) colour-codes each bar green or red based on whether price closed higher or lower than the previous day. The RSI(14) chart appears alongside volume.

The tab closes with a descriptive statistics table covering mean, median, standard deviation, annualised Sharpe ratio, and maximum drawdown.

**Key visualisations:**
- Six live KPI metric cards (price, Δ7D, Δ30D, Δ1Y, ATH, ATL)
- Full-history Plotly price chart with range selector and range slider
- Colour-coded volume bar chart
- RSI(14) oscillator panel
- Descriptive statistics table (10 metrics)

---

### Tab 3 — 📈 Technical Analysis

A deep-dive into classical technical indicators, all rendered as Plotly charts that share the Abyssal Tech colour palette.

**MACD (12,26,9):** Three-component chart showing the MACD line (blue), signal line (orange), and a colour-coded histogram — green bars for positive momentum, red for negative.

**RSI (14):** Oscillator panel with overbought (70) and oversold (30) reference lines and shaded zones. Values above 70 are highlighted red, values below 30 are highlighted green.

**Bollinger Bands (20,2):** Price overlaid with upper and lower bands, with a transparent blue fill between them and the SMA 20 midline.

**Average True Range (14):** Displayed only when the dataset contains High and Low columns alongside Close. Visualises intraday volatility with a filled area chart.

**Drawdown from ATH:** Shows the running percentage decline from the rolling all-time high as a filled red area chart. Makes historical bear markets immediately visible.

**OHLC Correlation Heatmap:** When the dataset contains all four OHLC price columns, a Plotly heatmap shows the pairwise Pearson correlation of their daily returns. The colour scale runs from red (−1) through the background colour (0) to green (+1).

**Signal Snapshot Table:** A live summary of nine indicators (SMA 20/50/200, EMA 20, RSI, Bollinger upper/lower) with a bullish/bearish/neutral signal for each based on the most recent data point.

---

### Tab 4 — ⚠️ Risk & Statistics

A quantitative risk dashboard covering volatility, tail risk, and return distribution analysis.

**Volatility KPIs:** Four top-level cards showing 30-day annualised volatility, all-time annualised volatility, maximum drawdown percentage, and the annualised Sharpe ratio.

**Value at Risk:** Three cards displaying historical VaR at 95% and 99% confidence levels and the Conditional VaR (CVaR / Expected Shortfall) at 95% — all expressed as a daily percentage of portfolio value.

**Return Distribution:** A histogram of daily percentage returns overlaid with a fitted normal distribution curve (using SciPy), making fat tails and skewness immediately visible.

**Rolling Volatility:** Two rolling annualised volatility series (30-day and 90-day) plotted together, showing how BTC's risk profile changes across market regimes.

**Drawdown Chart:** Full-history drawdown from ATH, visualising the depth and duration of every bear market in the dataset.

**Annual Returns Bar Chart:** Year-by-year percentage returns as green (positive) or red (negative) bars, with the return value printed above each bar.

**Distribution Statistics Table:** Nine metrics derived from the daily return series: mean, median, standard deviation, skewness, excess kurtosis, best single day, worst single day, fraction of positive days, and fraction of negative days.

---

### Tab 5 — 🔮 Forecast Engine

The core forecasting interface. A configuration summary bar at the top displays the active model, horizon, confidence interval, and price column. The user clicks **⚡ GENERATE FORECAST** in the sidebar to trigger training.

The data is split chronologically: the most recent 60 days (or the number of forecast days, whichever is larger) are held out as a test set, and all prior data is used for training. This produces a realistic out-of-sample backtest rather than an in-sample fit.

After training completes, the tab renders:

- **Backtesting metrics:** MAE, RMSE, MAPE, and R² computed on the held-out test window, displayed as Streamlit metric widgets.
- **Primary chart:** Full historical price (white line) + confidence band (shaded blue) + forecast line (neon blue), with a dashed vertical line and star marker at the forecast origin.
- **Volume chart:** Below the main chart when volume data is available.
- **Ensemble weight display:** When the Ensemble model is selected, each member's inverse-RMSE weight is shown as a card.
- **Prophet decomposition chart:** When Prophet is the active model, the trend component is plotted as a separate chart to show the long-term directional signal stripped of seasonality noise.
- **Forecast table:** A date-indexed table of forecast values, lower bound, upper bound, range width, and dollar change versus today's price. Downloadable as CSV.
- **Model explanation panel:** A neon-blue info box explaining how the selected model handles cryptocurrency volatility specifically.

---

### Tab 6 — 🏆 Model Comparison

Runs all three base models (Prophet, XGBoost, ARIMA) independently and renders their forecasts overlaid on a single chart using distinct colours (blue, green, orange). This makes divergence and agreement between models immediately visible.

A **performance leaderboard table** ranks models by MAE, RMSE, MAPE, and R² from the same 60-day hold-out backtest. A separate RMSE bar chart highlights the best-performing model in green.

A **day-N forecast summary table** shows each model's point prediction, lower bound, upper bound, and dollar change from today for the final day of the forecast horizon, making it easy to compare terminal price targets.

---

### Tab 7 — 🗄️ Data Explorer

A flexible raw-data browser. Dataset metadata (row count, source frequency, date range, column count) is shown as KPI cards. A schema table lists every column with its data type, non-null count, null percentage, minimum value, and maximum value.

A date range filter (start date / end date pickers) lets users slice the dataset to any window and view the corresponding rows in a formatted data table, with price columns rendered as `$X,XXX.XX`. The filtered result can be downloaded as a CSV.

The tab closes with a **monthly return heatmap**: a Plotly heat-map with years on the Y-axis and calendar months on the X-axis, colour-coded from red (negative) to green (positive). This makes seasonal patterns (e.g. January effects, Q4 rallies) visually obvious.

---

## 8. Forecasting Models

### Prophet

Prophet is a decomposable time-series model developed by Meta AI Research. It models BTC price as the sum of three components:

```
y(t) = trend(t) + seasonality(t) + holidays(t) + ε(t)
```

**Trend:** A piecewise linear trend with automatic changepoint detection. The `changepoint_prior_scale=0.15` parameter (higher than the default 0.05) allows the model to adapt to BTC's sharp regime changes — halving rallies, exchange collapses, macro-driven crashes — without overfitting to individual day's noise.

**Seasonality:** Weekly seasonality captures lower weekend trading volume and retail-driven weekend patterns. Yearly seasonality captures annual cycles such as post-halving rallies and year-end liquidity effects.

**Uncertainty:** Confidence intervals are derived from a Laplace distribution over the residuals and widen naturally with the forecast horizon, correctly representing compounding uncertainty. A 95% interval means that 95% of simulated futures lie within the band.

**Best for:** Multi-week to 3-month forecasts where trend and seasonal decomposition provides signal.

---

### XGBoost (Gradient Boosted Trees)

XGBoost is a supervised machine learning model trained on engineered lag features derived from the price series. For each day, the model receives 30 lag values (prices from the previous 30 days) plus four rolling statistics:

| Feature | Description |
|---|---|
| Lags 1–30 | Raw price values for the preceding 30 days |
| 7-day rolling mean | Short-term trend proxy |
| 7-day rolling std | Short-term volatility proxy |
| 14-day rolling mean | Medium-term trend proxy |
| 30-day rolling mean | Long-term trend proxy |
| Time index | Captures overall upward secular drift |

The model is trained with 500 trees, a learning rate of 0.03, maximum depth of 6, and 80% row and column subsampling for regularisation. An 85/15 train/validation split within the training window provides early stopping guidance.

**Recursive multi-step forecasting:** For the H-day ahead forecast, the model generates one prediction, appends it to the input buffer, and repeats H times. Confidence intervals are estimated from the standard deviation of validation-set residuals, widened by a `√horizon` factor to account for error accumulation.

**Best for:** Short-to-medium horizon forecasts (7–30 days) where recent momentum and non-linear feature interactions provide the clearest signal.

---

### ARIMA (AutoRegressive Integrated Moving Average)

ARIMA(3, d, 2) is a classical statistical model that works on the **differenced** (return) series rather than raw prices, making the series stationary.

- **AR(3):** The model uses the returns from the last 3 days as autoregressive inputs, capturing short-term momentum in BTC returns.
- **I(d):** The differencing order `d` is determined automatically using an Augmented Dickey-Fuller (ADF) unit root test. For raw BTC prices, `d = 1` is almost always chosen, meaning the model fits to daily returns rather than price levels.
- **MA(2):** Moving-average terms correct for the last 2 forecast errors, improving short-horizon accuracy.

Confidence intervals are computed analytically from the fitted model's error variance and grow at a `√t` rate, which honestly reflects the difficulty of forecasting BTC further into the future.

**Best for:** Very short-horizon forecasts (7–14 days) where recent autocorrelation in returns dominates other signals.

---

### Ensemble (Inverse-RMSE Weighting)

The Ensemble meta-model trains Prophet, XGBoost, and ARIMA independently on the same training set, measures each model's RMSE on the 60-day hold-out window, then combines their forecasts using inverse-RMSE weighting:

```
weight_i = (1 / RMSE_i) / Σ(1 / RMSE_j)
```

Models with lower backtesting error automatically receive higher weight in the final combined forecast. Point predictions, lower bounds, and upper bounds are all weighted independently, so the ensemble confidence band reflects each member's uncertainty proportionally.

This approach is robust because it diversifies across the structural failures of individual models: if market conditions favour trend (Prophet wins), recent momentum (XGBoost wins), or pure autocorrelation (ARIMA wins), the ensemble naturally up-weights the best-fit member.

---

## 9. Technical Indicators

| Indicator | Parameters | Description |
|---|---|---|
| SMA 20 | 20-day window | Simple moving average — short-term trend |
| SMA 50 | 50-day window | Simple moving average — medium-term trend |
| SMA 200 | 200-day window | Simple moving average — long-term secular trend |
| EMA 20 | Span 20 | Exponential moving average — more weight on recent prices |
| Bollinger Bands | 20-day, 2σ | Volatility envelope around SMA 20 |
| RSI | 14-day | Relative Strength Index — momentum oscillator (0–100) |
| MACD | 12 / 26 / 9 | Moving Average Convergence Divergence — trend & momentum |
| ATR | 14-day | Average True Range — measures intraday volatility |

All indicators are computed directly in pandas/NumPy without external TA libraries, ensuring no additional installation dependencies.

---

## 10. Risk & Statistical Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| MAE (USD) | `mean(|actual − predicted|)` | Average absolute forecast error in dollars |
| RMSE (USD) | `√mean((actual − predicted)²)` | Root-mean-square error; penalises large misses more heavily |
| MAPE (%) | `mean(|actual − predicted| / actual) × 100` | Percentage error; scale-independent |
| R² | `1 − SS_res / SS_tot` | Fraction of variance explained; 1.0 is perfect |
| Sharpe Ratio | `(μ_return / σ_return) × √365` | Risk-adjusted return on an annualised basis |
| VaR 95% | 5th percentile of daily returns | Worst expected daily loss 95% of the time |
| VaR 99% | 1st percentile of daily returns | Worst expected daily loss 99% of the time |
| CVaR 95% | Mean of returns below VaR 95% | Expected loss when VaR is breached (tail expectation) |
| Max Drawdown | `min((price − rolling_max) / rolling_max)` | Largest peak-to-trough percentage decline |
| Annualised Vol | `σ_daily × √365` | Annualised standard deviation of daily returns |

---

## 11. Configuration Reference

### `.streamlit/config.toml`

```toml
[server]
maxUploadSize = 1000      # Maximum CSV upload size in megabytes (1 GB)
runOnSave = true          # Auto-reload when app.py is saved

[theme]
base = "dark"
primaryColor = "#3b82f6"               # Fallback primary colour (overridden by custom CSS)
backgroundColor = "#0a0e1a"            # Main background
secondaryBackgroundColor = "#111827"   # Sidebar and card backgrounds
textColor = "#e2e8f0"                  # Body text colour
font = "sans serif"

[logger]
level = "warning"
```

### Sidebar Controls

| Control | Type | Range / Options | Default |
|---|---|---|---|
| Price Column | Dropdown | close / open / high / low | close |
| Model | Dropdown | Ensemble / Prophet / XGBoost / ARIMA | Ensemble |
| Forecast Horizon | Slider | 7 – 90 days | 30 |
| Confidence Interval | Slider | 80 / 85 / 90 / 95 / 99 % | 95 |
| SMA 20 | Toggle | On / Off | Off |
| SMA 50 | Toggle | On / Off | Off |
| SMA 200 | Toggle | On / Off | Off |
| EMA 20 | Toggle | On / Off | Off |
| Bollinger Bands | Toggle | On / Off | Off |

---

## 12. Rubric Coverage

| Rubric Category | Requirement | Implementation |
|---|---|---|
| **Data Handling** | Correctly parse Kaggle date formats and USD price columns | `detect_columns()` uses case-insensitive partial matching for `date/time/timestamp/open_time` and `close/open/high/low/price/value`; unix millisecond timestamps (Binance) are detected by string length and converted with `unit="ms"` |
| **Data Handling** | Handle large files (600 MB) | Upload limit set to 1 GB in `config.toml`; local file path input bypasses the upload limit entirely; PyArrow engine reads large files without loading all rows into memory simultaneously |
| **Data Handling** | Validate chronological order | Data is sorted by timestamp after parsing; monotonicity is verified; missing calendar days are forward-filled |
| **Interactive Logic** | Sidebar changes update forecast output | All sidebar controls (horizon, CI, model, price column, indicator toggles) are read fresh on every run; clicking Generate Forecast re-trains with the current parameter values |
| **Interactive Logic** | Model selection | Four options: Prophet, XGBoost, ARIMA, Ensemble — each with a distinct algorithm and confidence interval approach |
| **Visual Clarity** | Historical vs future clearly distinguished | Historical price rendered as a solid white line; forecast as a neon blue line; confidence band as a translucent blue fill; forecast origin marked with a dashed vertical line and a star marker |
| **Visual Clarity** | Bullish / bearish colour coding | Volume bars, annual return bars, RSI zones, MACD histogram bars, and metric card values all use green for bullish and red for bearish |
| **Visual Clarity** | Interactive chart controls | Plotly range selector buttons (3M / 6M / 1Y / 2Y / All) and range-slide mini-chart on all primary charts |
| **Error Handling** | Incompatible CSV feedback | `robust_read_csv()` tries three engines and raises a descriptive `ValueError` if all fail; column detection falls back to manual dropdown selectors with a user-visible warning |
| **Error Handling** | Model training failures | All model calls are wrapped in `try/except`; a Streamlit error block with full traceback is shown; the Ensemble gracefully excludes any member that fails |
| **Backtesting** | MAE and RMSE in USD | `compute_metrics()` returns MAE, RMSE, and MAPE computed on a 60-day held-out test window that was not used during model training |
| **Documentation** | README with setup and model explanation | This document |
| **Documentation** | In-app documentation tab | Tab 4 (Forecast) includes a model explanation panel; a dedicated Documentation tab renders `README.md` inline |
| **Deliverables** | `app.py` | Complete single-file Streamlit application |
| **Deliverables** | `requirements.txt` | All dependencies with minimum version pins |
| **Deliverables** | `README.md` | This document |
| **Deliverables** | `.streamlit/config.toml` | Upload limit + theme configuration |
| **Deliverables** | Dataset link | Kaggle — Bitcoin BTC, 7 Exchanges, 1m Full Historical Data |

---

## 13. Known Limitations

**Prophet build time:** Installing Prophet for the first time can take 5–15 minutes on Windows due to CmdStan compilation. This is a one-time cost; subsequent launches are immediate.

**XGBoost recursive error accumulation:** Because XGBoost forecasts recursively (each prediction feeds into the next step's input), errors compound over the horizon. The model is most reliable within 7–21 days; beyond 30 days, the confidence intervals should be interpreted as wide scenario ranges rather than precise bounds.

**ARIMA stationarity assumption:** ARIMA assumes the differenced series is stationary. In periods of structural regime change (e.g. the 2020–2021 bull market), this assumption breaks and ARIMA forecasts may diverge quickly. The ADF test mitigates this by automatically choosing the differencing order, but it is not a guarantee.

**Forward-fill imputation:** Missing trading days (exchange outages, public holidays) are filled by carrying forward the previous day's close. This is standard practice for crypto data but introduces a small upward bias in volume totals if a volume column is present.

**No live data feed:** The portal operates on uploaded static CSV files. It does not connect to any exchange API or WebSocket feed. All prices reflect historical data up to the last row of the uploaded file.

---

## License

This project was produced as a graded academic assignment and is submitted for evaluation purposes only.

---

*Built with Streamlit · Plotly · Prophet · XGBoost · statsmodels*  
*Abyssal Tech Aesthetic — Deep Dark Mode · Neon Accents*
