"""
Bitcoin Price Forecasting Portal
=================================
Production‑grade Streamlit app for BTC time‑series analysis
and forecasting using Prophet, ARIMA, and XGBoost.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats
import warnings
import tempfile
import os
import sys

warnings.filterwarnings("ignore")

# ── page config ──
st.set_page_config(
    page_title="BTC Forecasting Portal",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── custom CSS (unchanged) ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Outfit:wght@300;400;600;700&display=swap');

:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: #161d2e;
    --accent-orange: #f7931a;
    --accent-blue: #3b82f6;
    --accent-green: #10b981;
    --accent-red: #ef4444;
    --text-primary: #e2e8f0;
    --text-muted: #64748b;
    --border: #1e2d45;
}

html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1526 50%, #0a1020 100%); }

.portal-header {
    text-align: center; padding: 2rem 0 1.5rem; border-bottom: 1px solid var(--border); margin-bottom: 2rem;
}
.portal-title {
    font-family: 'Space Mono', monospace; font-size: 2.8rem; font-weight: 700; color: var(--accent-orange);
    text-shadow: 0 0 40px rgba(247,147,26,0.3);
}

.metric-card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    padding: 1.2rem 1.5rem; border-left: 3px solid var(--accent-orange);
}
.metric-label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 2px; color: var(--text-muted); }
.metric-value { font-family: 'Space Mono', monospace; font-size: 1.6rem; font-weight: 700; color: var(--text-primary); }

.stButton > button {
    background: linear-gradient(135deg, #f7931a, #e07b10) !important; color: #000 !important;
    font-weight: 700 !important; font-family: 'Space Mono', monospace !important; border: none !important;
}
.stTabs [data-baseweb="tab-list"] { background-color: var(--bg-secondary); border-radius: 8px; padding: 0.5rem; }
.stTabs [data-baseweb="tab"] { color: var(--text-muted); font-family: 'Space Mono', monospace; }
.stTabs [aria-selected="true"] { color: var(--accent-blue) !important; border-bottom-color: var(--accent-blue) !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ══════════════════════════════════════════════════

def robust_read_csv(file_path: str) -> pd.DataFrame:
    """
    Try reading a CSV with multiple fallback engines and parameters
    to handle Kaggle‑style datasets.
    """
    # Try PyArrow first for speed, then fallback to pandas C engine
    engines = ["pyarrow", "python", "c"]
    for eng in engines:
        try:
            df = pd.read_csv(file_path, engine=eng, on_bad_lines="skip")
            return df
        except Exception:
            continue
    raise ValueError("Could not read CSV with any engine.")


def detect_columns(df: pd.DataFrame) -> tuple:
    """
    Attempt to find datetime and target columns automatically.
    Returns (ts_col, price_col) or raises if not found.
    """
    # -- Find datetime column --
    ts_candidates = [c for c in df.columns if any(kw in c.lower() 
                    for kw in ["date", "time", "timestamp", "open_time"])]
    if not ts_candidates:
        # Try parsing any column as datetime
        for c in df.columns:
            try:
                s = pd.to_datetime(df[c], errors="raise")
                return c, None  # return early; price will be chosen later
            except:
                pass
        raise ValueError("No datetime column found.")
    ts_col = ts_candidates[0]

    # -- Find price column --
    price_candidates = [c for c in df.columns if any(kw in c.lower() 
                        for kw in ["close", "open", "high", "low", "price", "value"])]
    if price_candidates:
        # Prefer 'close' over others
        for pref in ["close", "price", "value", "open", "high", "low"]:
            matches = [c for c in price_candidates if pref in c.lower()]
            if matches:
                return ts_col, matches[0]
    return ts_col, None


def preprocess_data(raw_df: pd.DataFrame, ts_col: str, price_col: str,
                    resample: str = "1D", fill_method: str = "ffill") -> pd.DataFrame:
    """
    Convert types, resample, fill missing, and return clean daily series.
    """
    df = raw_df.copy()
    # Convert datetime
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=[ts_col])
    if df.empty:
        raise ValueError("No valid datetime values after conversion.")

    # Convert price to numeric
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    # Set index and resample
    df = df.set_index(ts_col)
    df = df[[price_col]].sort_index()

    # Simple resample aggregation: last price of period
    df = df.resample(resample).last()

    # Create full date range and fill gaps
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=resample)
    df = df.reindex(full_idx)
    if fill_method == "ffill":
        df[price_col] = df[price_col].ffill()
    elif fill_method == "interpolate":
        df[price_col] = df[price_col].interpolate()
    # drop any remaining NaNs at the start
    df = df.dropna(subset=[price_col])

    df.index.name = ts_col
    df = df.reset_index()
    return df


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    # Avoid division by zero in MAPE
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((actual - predicted) / np.where(actual != 0, actual, np.nan))) * 100
        mape = 0.0 if np.isnan(mape) else mape
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


# ══════════════════════════════════════════════════
#  FORECASTING ENGINES
# ══════════════════════════════════════════════════

def run_prophet(train_df: pd.DataFrame, ts_col: str, price_col: str,
                forecast_horizon: int, ci_level: int) -> tuple:
    from prophet import Prophet
    prophet_df = train_df[[ts_col, price_col]].rename(columns={ts_col: "ds", price_col: "y"})
    model = Prophet(interval_width=ci_level / 100, changepoint_prior_scale=0.15)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=forecast_horizon, freq="D")
    forecast = model.predict(future)

    # Backtest on the last 30 days of the training set
    tail = prophet_df.tail(30)
    tail_forecast = model.predict(tail[["ds"]])
    metrics = compute_metrics(tail["y"].values, tail_forecast["yhat"].values)
    return forecast, metrics


def run_arima(train_df: pd.DataFrame, ts_col: str, price_col: str,
              forecast_horizon: int, ci_level: int) -> tuple:
    from statsmodels.tsa.arima.model import ARIMA
    series = train_df[price_col].values.astype(float)
    try:
        fit = ARIMA(series, order=(2, 1, 2)).fit(method_kwargs={"warn_convergence": False})
    except:
        fit = ARIMA(series, order=(1, 1, 1)).fit(method_kwargs={"warn_convergence": False})

    alpha = 1 - ci_level / 100
    fc_result = fit.get_forecast(steps=forecast_horizon)
    fc_mean = fc_result.predicted_mean
    ci = fc_result.conf_int(alpha=alpha)

    last_date = pd.to_datetime(train_df[ts_col].iloc[-1])
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_horizon, freq="D")

    forecast_df = pd.DataFrame({
        "ds": future_dates,
        "yhat": fc_mean,
        "yhat_lower": ci[:, 0],
        "yhat_upper": ci[:, 1]
    })

    # Backtest: use last 30 fitted values, align lengths safely
    n = min(30, len(series), len(fit.fittedvalues))
    if n > 0:
        metrics = compute_metrics(series[-n:], fit.fittedvalues[-n:])
    else:
        metrics = compute_metrics(np.array([0]), np.array([0]))  # dummy
    return forecast_df, metrics


def run_xgboost(train_df: pd.DataFrame, ts_col: str, price_col: str,
                forecast_horizon: int, ci_level: int) -> tuple:
    import xgboost as xgb
    df_xgb = train_df[[ts_col, price_col]].copy()
    df_xgb["ordinal"] = pd.to_datetime(df_xgb[ts_col]).map(pd.Timestamp.toordinal)
    df_xgb["dayofweek"] = pd.to_datetime(df_xgb[ts_col]).dt.dayofweek
    df_xgb["month"] = pd.to_datetime(df_xgb[ts_col]).dt.month

    X = df_xgb[["ordinal", "dayofweek", "month"]]
    y = df_xgb[price_col]

    model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5,
                             objective="reg:squarederror", verbosity=0)
    model.fit(X, y)

    last_date = pd.to_datetime(train_df[ts_col].iloc[-1])
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_horizon, freq="D")
    X_future = pd.DataFrame({
        "ordinal": future_dates.map(pd.Timestamp.toordinal),
        "dayofweek": future_dates.dayofweek,
        "month": future_dates.month
    })
    preds = model.predict(X_future)

    # Uncertainty estimation from training residuals
    train_preds = model.predict(X)
    residuals = y - train_preds
    std_resid = np.std(residuals)
    z_score = stats.norm.ppf(1 - (1 - ci_level / 100) / 2)
    # Expanding uncertainty (simple heuristic)
    margin = z_score * std_resid * np.sqrt(np.arange(1, forecast_horizon + 1) / 5)

    forecast_df = pd.DataFrame({
        "ds": future_dates,
        "yhat": preds,
        "yhat_lower": preds - margin,
        "yhat_upper": preds + margin
    })

    # Backtest on last 30 training points
    n = min(30, len(y))
    metrics = compute_metrics(y.values[-n:], train_preds[-n:])
    return forecast_df, metrics


# ══════════════════════════════════════════════════
#  VISUALIZATION
# ══════════════════════════════════════════════════

def build_forecast_chart(full_df: pd.DataFrame, ts_col: str, price_col: str,
                         forecast_df: pd.DataFrame, model_name: str,
                         show_sma: bool = False, forecast_start=None) -> go.Figure:
    fig = go.Figure()
    dates = pd.to_datetime(full_df[ts_col])
    prices = full_df[price_col]

    fig.add_trace(go.Scatter(x=dates, y=prices, name="Historical",
                             line=dict(color="#f7931a", width=2)))

    if show_sma:
        sma = prices.rolling(20).mean()
        fig.add_trace(go.Scatter(x=dates, y=sma, name="SMA 20",
                                 line=dict(color="#10b981", dash="dot")))

    if not forecast_df.empty:
        fc_future = forecast_df[pd.to_datetime(forecast_df["ds"]) > dates.iloc[-1]]
        if not fc_future.empty:
            fc_dates = pd.to_datetime(fc_future["ds"])
            fig.add_trace(go.Scatter(
                x=pd.concat([fc_dates, fc_dates[::-1]]),
                y=pd.concat([fc_future["yhat_upper"], fc_future["yhat_lower"][::-1]]),
                fill="toself", fillcolor="rgba(59,130,246,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="Uncertainty Zone"
            ))
            fig.add_trace(go.Scatter(
                x=fc_dates, y=fc_future["yhat"],
                name=f"{model_name} Forecast",
                line=dict(color="#3b82f6", width=2.5)
            ))
        if forecast_start:
            fig.add_vline(x=pd.to_datetime(forecast_start),
                          line_width=1.5, line_dash="dash", line_color="#94a3b8")

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1526",
        margin=dict(l=40, r=20, t=40, b=40), height=500, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


# ══════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════

def main():
    st.markdown('<div class="portal-header"><div class="portal-title">₿ BTC Analysis Terminal</div></div>',
                unsafe_allow_html=True)

    tab_data, tab_market, tab_forecast, tab_docs = st.tabs([
        "📁 Data Ingestion", "📊 Market Overview", "🔮 Forecasting Engine", "📝 Documentation"
    ])

    # --- TAB 1: DATA INGESTION ---
    with tab_data:
        st.markdown("### Load Trading or Time‑Series Dataset")
        st.markdown("Supports various CSV formats (e.g., Kaggle BTC, stock data)")

        col1, col2 = st.columns(2)
        with col1:
            file_path = st.text_input("Local file path (use this for files larger than 200mb) (e.g., C:\\data\\BTC-USD.csv)",
                                      placeholder="C:\\path\\to\\file.csv")
        with col2:
            uploaded_file = st.file_uploader("Or upload CSV (less than 200 mb)", type=["csv"])

        # For Kaggle datasets, sometimes the default separator is not comma
        sep = st.text_input("CSV separator (default ,)", value=",")

        file_to_process = None
        source_name = None

        if file_path:
            clean_path = file_path.strip().strip('"').strip("'")
            if os.path.isfile(clean_path):
                file_to_process = clean_path
                source_name = os.path.basename(clean_path)
            else:
                st.error(f"❌ File not found: `{clean_path}`")

        elif uploaded_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(uploaded_file.getbuffer())
                file_to_process = tmp.name
                source_name = uploaded_file.name

        if file_to_process:
            with st.spinner("🔄 Parsing dataset..."):
                try:
                    if uploaded_file:
                        raw_df = robust_read_csv(file_to_process)
                    else:
                        # Try with given separator
                        try:
                            raw_df = pd.read_csv(file_to_process, sep=sep, engine="pyarrow", on_bad_lines="skip")
                        except:
                            raw_df = pd.read_csv(file_to_process, sep=sep)
                    st.success(f"✅ Loaded {len(raw_df)} rows × {len(raw_df.columns)} columns")
                    st.dataframe(raw_df.head(), use_container_width=True)

                    # --- Auto‑detect columns ---
                    try:
                        ts_col, price_col = detect_columns(raw_df)
                    except ValueError as e:
                        st.error(f"❌ {e}")
                        st.info("Please manually select the columns below.")
                        ts_col = st.selectbox("Date/time column", raw_df.columns)
                        price_col = st.selectbox("Price/target column", raw_df.columns)

                    if not price_col:
                        price_col = st.selectbox("Price/target column (manual)", raw_df.columns)

                    st.session_state["raw_df"] = raw_df
                    st.session_state["ts_col"] = ts_col
                    st.session_state["price_col"] = price_col

                    # Resampling options for non‑daily data
                    freq = st.selectbox("Resample frequency (if minute/hourly data)",
                                        ["1D", "1h", "5min", "auto (none)"], index=3)
                    if freq == "auto (none)":
                        # Keep original frequency, just clean
                        resample_freq = None
                    else:
                        resample_freq = freq

                    if st.button("Apply Preprocessing"):
                        with st.spinner("Preprocessing..."):
                            proc_df = preprocess_data(
                                raw_df, ts_col, price_col,
                                resample=resample_freq or "1D",
                                fill_method="ffill"
                            )
                            st.session_state["df"] = proc_df
                            st.session_state["ts_col_final"] = "date" if resample_freq else ts_col
                            st.success(f"Preprocessed -> {len(proc_df)} daily records")
                            st.dataframe(proc_df.head(), use_container_width=True)

                except Exception as e:
                    st.error(f"Error during processing: {e}")
                    st.exception(e)

                finally:
                    if uploaded_file and file_to_process and os.path.exists(file_to_process):
                        os.unlink(file_to_process)

    # --- rest of the app requires a preprocessed df in session_state ---
    if "df" not in st.session_state:
        st.info("👈 Load and preprocess a dataset in the Data Ingestion tab to continue.")
        return

    df = st.session_state["df"]
    ts_col = st.session_state["ts_col_final"]
    price_col = st.session_state["price_col"]

    # Auto‑detect if price_col not set (fallback)
    if not price_col or price_col not in df.columns:
        price_col = [c for c in df.columns if c != ts_col][0]
        st.warning(f"No price column selected; using `{price_col}` as target.")

    # --- TAB 2: MARKET OVERVIEW ---
    with tab_market:
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'''<div class="metric-card">
            <div class="metric-label">Latest Price</div>
            <div class="metric-value">${df[price_col].iloc[-1]:,.2f}</div></div>''', unsafe_allow_html=True)
        c2.markdown(f'''<div class="metric-card">
            <div class="metric-label">All‑Time High</div>
            <div class="metric-value">${df[price_col].max():,.2f}</div></div>''', unsafe_allow_html=True)
        c3.markdown(f'''<div class="metric-card">
            <div class="metric-label">Data Span</div>
            <div class="metric-value">{(pd.to_datetime(df[ts_col].iloc[-1]) - pd.to_datetime(df[ts_col].iloc[0])).days} days</div></div>''',
            unsafe_allow_html=True)

        show_sma = st.toggle("Overlay SMA 20")
        st.plotly_chart(build_forecast_chart(df, ts_col, price_col, pd.DataFrame(), "", show_sma=show_sma),
                        use_container_width=True)

    # --- TAB 3: FORECASTING ENGINE ---
    with tab_forecast:
        st.markdown("### Configure Forecast")
        cfg1, cfg2, cfg3 = st.columns(3)
        model_choice = cfg1.selectbox("Algorithm", ["Prophet", "ARIMA", "XGBoost (ML Regressor)"])
        horizon = cfg2.slider("Horizon (Days)", 7, 90, 30)
        ci_level = cfg3.select_slider("Confidence", [80, 90, 95, 99], 95)

        if st.button("🚀 Execute Forecast Model", use_container_width=True):
            with st.spinner(f"🧠 Training {model_choice}..."):
                # For backtesting, we keep the full df; models will use their own internal tail metrics
                forecast_start = pd.to_datetime(df[ts_col].iloc[-1])

                try:
                    if model_choice == "Prophet":
                        fc_df, metrics = run_prophet(df, ts_col, price_col, horizon, ci_level)
                    elif model_choice == "ARIMA":
                        fc_df, metrics = run_arima(df, ts_col, price_col, horizon, ci_level)
                    else:
                        fc_df, metrics = run_xgboost(df, ts_col, price_col, horizon, ci_level)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("MAE (Backtest)", f"${metrics['MAE']:,.2f}")
                    m2.metric("RMSE (Backtest)", f"${metrics['RMSE']:,.2f}")
                    m3.metric("MAPE", f"{metrics['MAPE']:.2f}%")

                    st.plotly_chart(build_forecast_chart(df, ts_col, price_col, fc_df, model_choice,
                                                         forecast_start=forecast_start),
                                    use_container_width=True)
                except Exception as e:
                    st.error(f"Forecasting failed: {e}")
                    st.exception(e)

    # --- TAB 4: DOCUMENTATION ---
    with tab_docs:
        if os.path.exists("README.md"):
            with open("README.md", "r", encoding="utf-8") as f:
                st.markdown(f.read())
        else:
            st.info("README.md not found. Place a documentation file in the app directory to display it here.")


if __name__ == "__main__":
    main()